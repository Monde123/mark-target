"""Module markers.virtual_cage
=============================
Générateur de cages tétraédriques rigides pour sources squelettiques filaires (BVH, .pk).

Problème mathématique :
Un joint squelettique classique n'est qu'un point 3D unique. Un segment osseux (parent -> enfant)
ne définit donc qu'un seul vecteur directeur (2 DoF), laissant le roulis axial (Twist / Roll)
indéterminé s'il n'y a qu'un seul enfant.

Solution géométrique :
Pour chaque segment osseux, on construit une cage rigide de 4 marqueurs virtuels non coplanaires :
- M0 : origine de l'os (position du joint parent)
- M1 : extrémité de l'os (position du joint enfant principal)
- M2 : marqueur latéral (fixe le plan de flexion / charnière de l'articulation)
- M3 : marqueur orthogonal (fixe strictement le roulis / twist sans ambiguïté)

Ce tétraèdre rigide solidaire fournit un nuage de rang 3 plein.
Lorsque `joint_rotations` est absent (nuage de points pur sans rotations), les articulations
à plusieurs enfants non colinéaires (ex: bassin, thorax, main) résolvent leurs 3 DoF par
Wahba multi-ancres, et les segments linéaires conservent la continuité par transport parallèle.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np

from mark_target.core.geometry import (
    quat_normalize,
    quat_from_two_vectors,
    rotate_vector,
    quaternion_to_matrix,
)
from mark_target.core.kabsch import wahba_origin_rotation


class VirtualBoneCageGenerator:
    """
    Génère des cages tétraédriques rigides à 4 marqueurs pour chaque os d'un squelette filaire.
    """

    def __init__(self, lateral_ratio: float = 0.20, orthogonal_ratio: float = 0.15):
        """
        lateral_ratio : rapport largeur latérale / longueur de l'os (plan de flexion)
        orthogonal_ratio : rapport épaisseur / longueur de l'os (axe de torsion)
        """
        self.lateral_ratio = lateral_ratio
        self.orthogonal_ratio = orthogonal_ratio

    def build_rest_cage_template(
        self,
        p_parent_rest: np.ndarray,
        p_child_rest: np.ndarray,
        q_parent_rest: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Construit le tétraèdre de repos à 4 marqueurs pour un os (forme (4, 3)).
        """
        p0 = np.asarray(p_parent_rest, dtype=np.float64).reshape(3)
        p1 = np.asarray(p_child_rest, dtype=np.float64).reshape(3)

        bone_vec = p1 - p0
        length = float(np.linalg.norm(bone_vec))
        if length < 1e-6:
            eps = 0.05
            return np.array([
                p0,
                p0 + np.array([eps, 0.0, 0.0]),
                p0 + np.array([0.0, eps, 0.0]),
                p0 + np.array([0.0, 0.0, eps]),
            ], dtype=np.float64)

        u_dir = bone_vec / length
        mid_point = p0 + 0.5 * bone_vec

        if q_parent_rest is not None and np.linalg.norm(q_parent_rest) > 1e-6:
            R_rest = quaternion_to_matrix(quat_normalize(q_parent_rest))
            candidate_lat = R_rest[:, 0]
            candidate_orth = R_rest[:, 2]

            v_lat = candidate_lat - np.dot(candidate_lat, u_dir) * u_dir
            norm_lat = float(np.linalg.norm(v_lat))
            if norm_lat > 1e-4:
                u_lat = v_lat / norm_lat
            else:
                v_orth = candidate_orth - np.dot(candidate_orth, u_dir) * u_dir
                norm_orth = float(np.linalg.norm(v_orth))
                if norm_orth > 1e-4:
                    u_lat = np.cross(v_orth / norm_orth, u_dir)
                    u_lat /= np.linalg.norm(u_lat)
                else:
                    fallback = np.array([1.0, 0.0, 0.0]) if abs(u_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    v_lat = np.cross(u_dir, fallback)
                    u_lat = v_lat / np.linalg.norm(v_lat)
        else:
            fallback = np.array([1.0, 0.0, 0.0]) if abs(u_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            v_lat = np.cross(u_dir, fallback)
            u_lat = v_lat / np.linalg.norm(v_lat)

        u_orth = np.cross(u_dir, u_lat)
        u_orth = u_orth / np.linalg.norm(u_orth)

        w_lat = max(length * self.lateral_ratio, length * 1e-3)
        w_orth = max(length * self.orthogonal_ratio, length * 1e-3)

        m0 = p0
        m1 = p1
        m2 = mid_point + w_lat * u_lat
        m3 = mid_point + w_orth * u_orth

        return np.array([m0, m1, m2, m3], dtype=np.float64)

    def generate_bone_cages_sequence(
        self,
        parents: Dict[str, Optional[str]],
        rest_positions: Dict[str, np.ndarray],
        frames_positions: List[Dict[str, np.ndarray]],
        rest_rotations: Optional[Dict[str, np.ndarray]] = None,
        joint_rotations: Optional[List[Dict[str, np.ndarray]]] = None,
    ) -> Tuple[Dict[str, np.ndarray], List[Dict[str, np.ndarray]]]:
        """
        Génère les cages de repos et la séquence temporelle de cages 4 marqueurs par os.
        Lorsque joint_rotations est absent :
        - Utilise Wahba multi-ancres sur les os multi-enfants non colinéaires (3 DoF complets)
        - Utilise un transport parallèle continu sur les os à un enfant (anti-flip 180°).
        """
        children_map: Dict[str, List[str]] = {b: [] for b in parents}
        for bone, parent in parents.items():
            if parent is not None and parent in children_map:
                children_map[parent].append(bone)

        rest_pos_clean = {
            b: np.asarray(p, dtype=np.float64).reshape(3)
            for b, p in rest_positions.items()
            if p is not None
        }

        primary_child: Dict[str, str] = {}
        bone_lengths: List[float] = []
        for bone, kids in children_map.items():
            if kids and bone in rest_pos_clean:
                valid_kids = [k for k in kids if k in rest_pos_clean]
                if valid_kids:
                    best_k = max(
                        valid_kids,
                        key=lambda k: float(np.linalg.norm(rest_pos_clean[k] - rest_pos_clean[bone])),
                    )
                    primary_child[bone] = best_k
                    d_len = float(np.linalg.norm(rest_pos_clean[best_k] - rest_pos_clean[bone]))
                    if d_len > 1e-6:
                        bone_lengths.append(d_len)

        default_leaf_len = float(np.median(bone_lengths) * 0.35) if bone_lengths else 0.10

        rest_cages: Dict[str, np.ndarray] = {}
        offsets_local: Dict[str, np.ndarray] = {}
        offsets_world_rest: Dict[str, np.ndarray] = {}
        prev_dir: Dict[str, np.ndarray] = {}
        prev_lat: Dict[str, np.ndarray] = {}
        cage_dims: Dict[str, Tuple[float, float, float]] = {}

        for bone in parents:
            p_parent_rest = rest_pos_clean.get(bone)
            if p_parent_rest is None:
                continue

            child = primary_child.get(bone)
            if child and child in rest_pos_clean:
                p_child_rest = rest_pos_clean[child]
            else:
                parent_of_bone = parents.get(bone)
                if parent_of_bone and parent_of_bone in rest_pos_clean:
                    p_p = rest_pos_clean[parent_of_bone]
                    dir_vec = p_parent_rest - p_p
                    norm_dir = float(np.linalg.norm(dir_vec))
                    if norm_dir > 1e-6:
                        p_child_rest = p_parent_rest + (dir_vec / norm_dir) * default_leaf_len
                    else:
                        p_child_rest = p_parent_rest + np.array([0.0, default_leaf_len, 0.0])
                else:
                    p_child_rest = p_parent_rest + np.array([0.0, default_leaf_len, 0.0])

            q_rest = rest_rotations.get(bone) if rest_rotations else None
            cage_rest = self.build_rest_cage_template(p_parent_rest, p_child_rest, q_rest)
            rest_cages[bone] = cage_rest

            v_b = cage_rest[1] - cage_rest[0]
            l_b = max(float(np.linalg.norm(v_b)), 1e-8)
            u_d = v_b / l_b
            mid_b = 0.5 * (cage_rest[0] + cage_rest[1])
            v_l = cage_rest[2] - mid_b
            w_l = max(float(np.linalg.norm(v_l)), 1e-8)
            u_l = v_l / w_l
            v_o = cage_rest[3] - mid_b
            w_o = max(float(np.linalg.norm(v_o)), 1e-8)
            prev_dir[bone] = u_d
            prev_lat[bone] = u_l
            cage_dims[bone] = (l_b, w_l, w_o)

            diffs = cage_rest - p_parent_rest
            offsets_world_rest[bone] = diffs

            if q_rest is not None and np.linalg.norm(q_rest) > 1e-6:
                R_rest = quaternion_to_matrix(quat_normalize(q_rest))
                diffs_local = (R_rest.T @ diffs.T).T
            else:
                diffs_local = diffs

            offsets_local[bone] = diffs_local

        n_frames = len(frames_positions)
        frames_cages: List[Dict[str, np.ndarray]] = []

        for t in range(n_frames):
            frame_pos = frames_positions[t]
            frame_cages_t: Dict[str, np.ndarray] = {}
            frame_rots = joint_rotations[t] if (joint_rotations and t < len(joint_rotations)) else None

            for bone, cage_rest in rest_cages.items():
                p_parent_t = frame_pos.get(bone)
                if p_parent_t is None:
                    continue
                p0_t = np.asarray(p_parent_t, dtype=np.float64).reshape(3)

                if frame_rots and bone in frame_rots:
                    q_world_t = quat_normalize(frame_rots[bone])
                    R_world_t = quaternion_to_matrix(q_world_t)
                    cage_t = p0_t + (R_world_t @ offsets_local[bone].T).T
                    frame_cages_t[bone] = cage_t
                    continue

                # Mode positions seules : tester d'abord Wahba multi-enfants si >= 2 enfants valides
                kids = [k for k in children_map.get(bone, []) if k in frame_pos and k in rest_pos_clean]
                wahba_done = False
                if len(kids) >= 2:
                    v_rest_list = []
                    v_curr_list = []
                    for k in kids:
                        vr = rest_pos_clean[k] - rest_pos_clean[bone]
                        vc = np.asarray(frame_pos[k], dtype=np.float64).reshape(3) - p0_t
                        if float(np.linalg.norm(vr)) > 1e-6 and float(np.linalg.norm(vc)) > 1e-6:
                            v_rest_list.append(vr)
                            v_curr_list.append(vc)
                    if len(v_rest_list) >= 2:
                        try:
                            R_w, _, _ = wahba_origin_rotation(
                                np.vstack(v_rest_list),
                                np.vstack(v_curr_list),
                                min_rank_ratio=1e-2,
                            )
                            frame_cages_t[bone] = p0_t + (R_w @ offsets_world_rest[bone].T).T
                            wahba_done = True
                        except ValueError:
                            wahba_done = False

                if wahba_done:
                    continue

                child = primary_child.get(bone)
                if child and child in frame_pos:
                    p_child_t = np.asarray(frame_pos[child], dtype=np.float64).reshape(3)
                    v_curr = p_child_t - p0_t
                    norm_c = float(np.linalg.norm(v_curr))
                    if norm_c > 1e-8:
                        u_curr = v_curr / norm_c
                        q_pt = quat_from_two_vectors(prev_dir[bone], u_curr)
                        u_lat_cand = rotate_vector(q_pt, prev_lat[bone])
                        u_lat_cand = u_lat_cand - np.dot(u_lat_cand, u_curr) * u_curr
                        n_lat = float(np.linalg.norm(u_lat_cand))
                        if n_lat > 1e-8:
                            u_lat_curr = u_lat_cand / n_lat
                        else:
                            u_lat_curr = prev_lat[bone]
                        u_orth_curr = np.cross(u_curr, u_lat_curr)
                        u_orth_curr /= max(float(np.linalg.norm(u_orth_curr)), 1e-8)

                        prev_dir[bone] = u_curr
                        prev_lat[bone] = u_lat_curr

                        _, w_l, w_o = cage_dims[bone]
                        mid_t = 0.5 * (p0_t + p_child_t)
                        frame_cages_t[bone] = np.array(
                            [
                                p0_t,
                                p_child_t,
                                mid_t + w_l * u_lat_curr,
                                mid_t + w_o * u_orth_curr,
                            ],
                            dtype=np.float64,
                        )
                    else:
                        delta_t = p0_t - rest_pos_clean[bone]
                        frame_cages_t[bone] = cage_rest + delta_t
                else:
                    delta_t = p0_t - rest_pos_clean[bone]
                    frame_cages_t[bone] = cage_rest + delta_t

            frames_cages.append(frame_cages_t)

        return rest_cages, frames_cages
