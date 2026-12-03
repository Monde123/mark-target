"""Module mappings.topological_mapper
====================================
Auto-Mapper Topologique et Géométrique Aveugle à la Nomenclature.

Identifie et apparie les os de n'importe quel squelette humanoïde
sans jamais lire les noms de chaînes de caractères (ex: Bone.001, J_0, etc.)
en analysant :
1. La structure du graphe cinématique (arbre parent-enfant, bifurcations, profondeur).
2. La géométrie 3D intrinsèque de la pose de repos (invariante à l'échelle, à l'axe vertical
   Y-up vs Z-up, à l'envergure des bras T-Pose > hauteur, et à la direction du regard).
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Set
import numpy as np


class TopologicalGeometricIdentifier:
    """
    Identificateur universel d'os basé sur la topologie du graphe et la géométrie 3D.
    Totalement indépendant de la nomenclature textuelle et de l'échelle.
    """

    @classmethod
    def _build_children(
        cls,
        bone_names: List[str],
        parents: Dict[str, Optional[str]],
    ) -> Dict[str, List[str]]:
        bone_set = set(bone_names)
        children: Dict[str, List[str]] = {b: [] for b in bone_names}
        for b in bone_names:
            p = parents.get(b)
            if p is not None and p in bone_set:
                children[p].append(b)
        return children

    @classmethod
    def find_root_bone(
        cls,
        bone_names: List[str],
        parents: Dict[str, Optional[str]],
        children: Dict[str, List[str]],
    ) -> str:
        """Trouve l'os racine principal de l'arbre cinématique."""
        bone_set = set(bone_names)
        roots = [b for b in bone_names if parents.get(b) is None or parents.get(b) not in bone_set]
        if not roots:
            return bone_names[0]
        if len(roots) == 1:
            return roots[0]

        def count_descendants(b: str) -> int:
            return 1 + sum(count_descendants(c) for c in children.get(b, []))

        return max(roots, key=count_descendants)

    @classmethod
    def _find_hips_bone(
        cls,
        root: str,
        children: Dict[str, List[str]],
    ) -> str:
        """Descend la chaîne technique racine (ex: Armature) jusqu'au premier nœud bifurquant."""
        curr = root
        while len(children.get(curr, [])) == 1:
            curr = children[curr][0]
        return curr

    @classmethod
    def _best_axis_unit(cls, vec: np.ndarray) -> np.ndarray:
        """Projette sur l'axe cardinal principal (±X, ±Y, ±Z) si proche, sinon normalise."""
        n = float(np.linalg.norm(vec))
        if n < 1e-8:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = vec / n
        dom = int(np.argmax(np.abs(u)))
        if abs(u[dom]) > 0.85:
            out = np.zeros(3, dtype=np.float64)
            out[dom] = 1.0 if u[dom] >= 0.0 else -1.0
            return out
        return u

    @classmethod
    def _infer_forward_from_feet_or_limbs(
        cls,
        u_up: np.ndarray,
        hips_bone: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        leg_roots: List[str],
        arm_roots: List[str],
    ) -> Optional[np.ndarray]:
        """
        Déduit géométriquement la direction avant (+u_fwd) :
        1) Direction pied -> orteils (extrémités des jambes dans le plan horizontal).
        2) Sinon courbure naturelle genoux (+) / coudes (-).
        """
        fwd_votes: List[np.ndarray] = []

        # 1. Extrémités des jambes (cheville -> orteil pointe toujours vers l'avant!)
        for lr in leg_roots:
            chain = cls._get_longest_linear_chain(lr, children)
            if len(chain) >= 3 and chain[-1] in positions and chain[-2] in positions:
                foot_vec = positions[chain[-1]] - positions[chain[-2]]
                foot_horiz = foot_vec - float(np.dot(foot_vec, u_up)) * u_up
                if float(np.linalg.norm(foot_horiz)) > 1e-4:
                    fwd_votes.append(foot_horiz / float(np.linalg.norm(foot_horiz)))

        if fwd_votes:
            mean_fwd = np.mean(fwd_votes, axis=0)
            mean_fwd -= float(np.dot(mean_fwd, u_up)) * u_up
            nf = float(np.linalg.norm(mean_fwd))
            if nf > 1e-4:
                return mean_fwd / nf

        # 2. Courbure des genoux (milieu de jambe décalé vers l'avant par rapport à hanche-cheville)
        for lr in leg_roots:
            chain = cls._get_longest_linear_chain(lr, children)
            if len(chain) >= 3 and chain[0] in positions and chain[1] in positions and chain[2] in positions:
                chord = 0.5 * (positions[chain[0]] + positions[chain[2]])
                bend = positions[chain[1]] - chord
                bend_horiz = bend - float(np.dot(bend, u_up)) * u_up
                if float(np.linalg.norm(bend_horiz)) > 1e-3:
                    fwd_votes.append(bend_horiz / float(np.linalg.norm(bend_horiz)))

        # 3. Courbure des coudes (le coude pointe légèrement vers l'arrière: -u_fwd)
        for ar in arm_roots:
            chain = cls._get_longest_linear_chain(ar, children, stop_on_branch=True)
            if len(chain) >= 3 and chain[0] in positions and chain[1] in positions and chain[2] in positions:
                chord = 0.5 * (positions[chain[0]] + positions[chain[2]])
                bend = chord - positions[chain[1]]  # opposé du coude = vers l'avant
                bend_horiz = bend - float(np.dot(bend, u_up)) * u_up
                if float(np.linalg.norm(bend_horiz)) > 1e-3:
                    fwd_votes.append(bend_horiz / float(np.linalg.norm(bend_horiz)))

        if fwd_votes:
            mean_fwd = np.mean(fwd_votes, axis=0)
            mean_fwd -= float(np.dot(mean_fwd, u_up)) * u_up
            nf = float(np.linalg.norm(mean_fwd))
            if nf > 1e-4:
                return mean_fwd / nf

        return None

    @classmethod
    def detect_rig_axes(
        cls,
        positions: Dict[str, np.ndarray],
        parents: Optional[Dict[str, Optional[str]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Détermine les 3 vecteurs unitaires orthonormés directs du rig :
        - u_up  : axe vertical (des pieds vers la tête)
        - u_lat : axe latéral (vers la gauche anatomique : Left - Right)
        - u_fwd : axe sagittal (vers l'avant du regard)
        Inaugure u_up par topologie + géométrie pour résister aux T-poses très larges
        (envergure > hauteur) et aux rigs Z-up.
        """
        valid_pos = {
            b: np.asarray(p, dtype=np.float64).reshape(3)
            for b, p in positions.items()
            if p is not None and len(np.asarray(p).reshape(-1)) >= 3
        }
        pts = np.array(list(valid_pos.values()), dtype=np.float64)
        if len(pts) < 4:
            return (
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            )

        u_up: Optional[np.ndarray] = None
        u_fwd: Optional[np.ndarray] = None
        u_lat: Optional[np.ndarray] = None

        if parents:
            bone_names = list(parents.keys())
            children = cls._build_children(bone_names, parents)
            root = cls.find_root_bone(bone_names, parents, children)
            hips_bone = cls._find_hips_bone(root, children)
            hips_children = [c for c in children.get(hips_bone, []) if c in valid_pos]

            if hips_bone in valid_pos and len(hips_children) >= 3:
                # La colonne est la branche dont le sous-arbre contient une bifurcation thoracique (ou plus de nœuds)
                def _subtree_max_degree(b: str) -> int:
                    sub = cls._get_subtree_bones(b, children)
                    return max((len(children.get(s, [])) for s in sub), default=0)

                def _subtree_count(b: str) -> int:
                    return len(cls._get_subtree_bones(b, children))

                # Les 2 jambes sont les paires de chaînes symétriques avec pas ou peu de sous-branches
                # tandis que le tronc mène au thorax (>= 3 branches : 2 bras + cou/tête)
                trunk = max(hips_children, key=lambda c: (_subtree_max_degree(c) >= 3, _subtree_count(c)))
                others = [c for c in hips_children if c != trunk]

                # Vérifier si les 2 autres branches vont dans la même direction (jambes)
                # ou en sens opposé (bras gauche/droit d'un squelette haut-du-corps uniquement)
                if len(others) >= 2:
                    v0 = valid_pos[others[0]] - valid_pos[hips_bone]
                    v1 = valid_pos[others[1]] - valid_pos[hips_bone]
                    n0 = float(np.linalg.norm(v0))
                    n1 = float(np.linalg.norm(v1))
                    same_dir = (np.dot(v0 / max(n0, 1e-8), v1 / max(n1, 1e-8)) > -0.2)
                    # En haut-du-corps seul (MID_SHOULDER -> LEFT_SHOULDER, RIGHT_SHOULDER, HEAD),
                    # les deux épaules sont symétriques et opposées, la 3e branche (HEAD) est l'axe vertical
                    head_cand = [c for c in hips_children if _subtree_count(c) <= 2]
                    lat_pair = [c for c in hips_children if c not in head_cand]
                    if len(lat_pair) == 2 and len(head_cand) == 1 and not same_dir:
                        v_up_cand = valid_pos[head_cand[0]] - valid_pos[hips_bone]
                        if float(np.linalg.norm(v_up_cand)) > 1e-6:
                            u_up = cls._best_axis_unit(v_up_cand)
                        lat_raw = valid_pos[lat_pair[0]] - valid_pos[lat_pair[1]]
                        lat_proj = lat_raw - float(np.dot(lat_raw, u_up)) * u_up
                        if float(np.linalg.norm(lat_proj)) > 1e-6:
                            u_lat = cls._best_axis_unit(lat_proj)
                    elif same_dir:
                        legs = others
                        leg_tips = []
                        for leg in legs[:2]:
                            chain = cls._get_longest_linear_chain(leg, children)
                            leg_tips.append(valid_pos[chain[-1]] if chain[-1] in valid_pos else valid_pos[leg])
                        legs_center = np.mean(leg_tips, axis=0)

                        trunk_sub = [valid_pos[b] for b in cls._get_subtree_bones(trunk, children) if b in valid_pos]
                        spine_dir = valid_pos[trunk] - valid_pos[hips_bone]
                        if float(np.linalg.norm(spine_dir)) > 1e-6 and trunk_sub:
                            spine_u = spine_dir / float(np.linalg.norm(spine_dir))
                            top_pt = max(trunk_sub, key=lambda p: float(np.dot(p - valid_pos[hips_bone], spine_u)))
                            up_cand = top_pt - legs_center
                            u_up = cls._best_axis_unit(up_cand)

                        lat_raw = valid_pos[legs[0]] - valid_pos[legs[1]]
                        lat_proj = lat_raw - float(np.dot(lat_raw, u_up)) * u_up
                        if float(np.linalg.norm(lat_proj)) > 1e-6:
                            u_lat = cls._best_axis_unit(lat_proj)

                        u_fwd = cls._infer_forward_from_feet_or_limbs(
                            u_up, hips_bone, children, valid_pos, legs[:2], []
                        )

        if u_up is None:
            # Fallback géométrique sans hiérarchie : vérifier la symétrie autour de l'axe principal
            extents = np.ptp(pts, axis=0)
            # L'axe vertical a généralement le centre de masse décalé et une forte étendue;
            # si 2 axes sont grands (hauteur vs envergure T-pose), la distribution est asymétrique sur Up
            sorted_axes = np.argsort(extents)[::-1]
            cand0, cand1 = int(sorted_axes[0]), int(sorted_axes[1])
            # Tester lequel a le plus de symétrie bilatérale (médiane centrée -> axe latéral)
            c0_pts = pts[:, cand0] - np.median(pts[:, cand0])
            c1_pts = pts[:, cand1] - np.median(pts[:, cand1])
            sym0 = abs(float(np.mean(c0_pts))) / max(extents[cand0], 1e-6)
            sym1 = abs(float(np.mean(c1_pts))) / max(extents[cand1], 1e-6)
            # En T-pose, la largeur (X) est très symétrique (moyenne ≈ médiane), la hauteur (Y) non,
            # ou Y est l'axe 1 en convention glTF/BVH si écarts proches
            if extents[cand0] > 1.25 * extents[cand1]:
                axis_up_idx = cand0
            elif cand1 == 1 and extents[1] > 0.75 * extents[cand0] and sym0 < sym1:
                axis_up_idx = 1
            else:
                axis_up_idx = cand0
            u_up = np.zeros(3, dtype=np.float64)
            u_up[axis_up_idx] = 1.0

        if u_fwd is None:
            # Choisir l'axe avant canonique compatible avec u_up
            # Si Y-up -> +Z; si Z-up -> -Y (convention Blender) ou +X
            if abs(u_up[2]) > 0.8:
                cand_fwd = np.array([0.0, -1.0 if u_up[2] > 0 else 1.0, 0.0], dtype=np.float64)
            else:
                cand_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            cand_fwd -= float(np.dot(cand_fwd, u_up)) * u_up
            if float(np.linalg.norm(cand_fwd)) < 1e-6:
                cand_fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                cand_fwd -= float(np.dot(cand_fwd, u_up)) * u_up
            u_fwd = cand_fwd / max(float(np.linalg.norm(cand_fwd)), 1e-8)

        # Règle de la main droite humanoïde : (+X = Left) = u_up × u_fwd
        u_lat_right_hand = np.cross(u_up, u_fwd)
        n_lat = float(np.linalg.norm(u_lat_right_hand))
        if n_lat > 1e-6:
            u_lat = u_lat_right_hand / n_lat
        elif u_lat is None:
            u_lat = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        # Ré-orthogonalisation stricte de u_fwd = u_lat × u_up
        u_fwd = np.cross(u_lat, u_up)
        u_fwd /= max(float(np.linalg.norm(u_fwd)), 1e-8)
        return u_up, u_lat, u_fwd

    @classmethod
    def map_skeleton_topological(
        cls,
        bone_names: List[str],
        parents: Dict[str, Optional[str]],
        rest_positions: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, str]:
        """
        Analyse la topologie et la géométrie pour mapper les os vers STANDARD_HUMANOID_BONES.
        Totalement invariant à l'échelle (m/cm) et à l'orientation du repère (Y-up/Z-up).
        """
        if not bone_names or not parents:
            return {}

        positions: Dict[str, np.ndarray] = {}
        if rest_positions:
            for b, p in rest_positions.items():
                if p is not None:
                    arr = np.asarray(p, dtype=np.float64).reshape(-1)
                    if len(arr) >= 3 and np.isfinite(arr[:3]).all():
                        positions[b] = arr[:3]

        children = cls._build_children(bone_names, parents)
        root = cls.find_root_bone(bone_names, parents, children)

        if len(positions) < 4:
            return cls._map_pure_topology_fallback(root, children)

        u_up, u_lat, u_fwd = cls.detect_rig_axes(positions, parents=parents)

        pts_all = np.array(list(positions.values()), dtype=np.float64)
        proj_up_all = pts_all @ u_up
        skel_height = max(float(np.max(proj_up_all) - np.min(proj_up_all)), 1e-4)
        lat_thresh = 0.025 * skel_height

        hips_bone = cls._find_hips_bone(root, children)
        mapping: Dict[str, str] = {hips_bone: "Hips"}
        used_standard: Set[str] = {"Hips"}

        hips_pos = positions.get(hips_bone, np.zeros(3, dtype=np.float64))
        hips_children = children.get(hips_bone, [])

        upward_branches: List[str] = []
        downward_branches: List[str] = []

        for c in hips_children:
            c_pos = positions.get(c, hips_pos)
            # Regarder aussi la direction moyenne du sous-arbre pour éviter les faux négatifs sur bassins plats
            sub = [positions[s] for s in cls._get_subtree_bones(c, children) if s in positions]
            sub_mean = np.mean(sub, axis=0) if sub else c_pos
            delta_up = float((c_pos - hips_pos) @ u_up)
            sub_up = float((sub_mean - hips_pos) @ u_up)
            # La colonne a un sous-arbre nettement au-dessus des hanches
            if sub_up > 0.04 * skel_height or (delta_up >= -0.01 * skel_height and sub_up > 0.0):
                upward_branches.append(c)
            else:
                downward_branches.append(c)

        if not downward_branches and len(hips_children) >= 2:
            sorted_by_up = sorted(hips_children, key=lambda c: float(positions.get(c, hips_pos) @ u_up))
            downward_branches = sorted_by_up[:2]
            upward_branches = sorted_by_up[2:]
        elif not upward_branches and hips_children:
            sorted_by_up = sorted(hips_children, key=lambda c: float(positions.get(c, hips_pos) @ u_up))
            upward_branches = [sorted_by_up[-1]]
            downward_branches = sorted_by_up[:-1]

        # 1. MEMBRES INFÉRIEURS (JAMBES)
        def get_subtree_lat(bone: str) -> float:
            desc = cls._get_subtree_bones(bone, children)
            pts = [positions[b] for b in desc if b in positions]
            if not pts:
                return float(positions.get(bone, hips_pos) @ u_lat)
            return float(np.mean([p @ u_lat for p in pts]))

        if len(downward_branches) >= 2:
            downward_sorted = sorted(downward_branches, key=get_subtree_lat)
            right_leg_root = downward_sorted[0]
            left_leg_root = downward_sorted[-1]
            cls._map_leg_chain(left_leg_root, "Left", children, positions, mapping, used_standard)
            cls._map_leg_chain(right_leg_root, "Right", children, positions, mapping, used_standard)
        elif len(downward_branches) == 1:
            side = "Left" if get_subtree_lat(downward_branches[0]) >= float(hips_pos @ u_lat) else "Right"
            cls._map_leg_chain(downward_branches[0], side, children, positions, mapping, used_standard)

        # 2. COLONNE VERTÉBRALE ET HAUT DU CORPS
        if upward_branches:
            # Choisir comme tronc la branche la plus centrale et la plus profonde
            spine_root = max(
                upward_branches,
                key=lambda b: len(cls._get_subtree_bones(b, children)),
            )
            spine_chain: List[str] = [spine_root]
            curr_spine = spine_root

            while True:
                c_list = children.get(curr_spine, [])
                if not c_list:
                    break
                curr_pos = positions.get(curr_spine, hips_pos)
                lateral_children = [
                    c for c in c_list
                    if abs(float((positions.get(c, curr_pos) - curr_pos) @ u_lat)) > lat_thresh
                ]
                if len(lateral_children) >= 2 or len(c_list) >= 3:
                    break
                # Suivre le prochain os de colonne (sous-arbre le plus grand)
                next_b = max(c_list, key=lambda c: len(cls._get_subtree_bones(c, children)))
                curr_spine = next_b
                spine_chain.append(curr_spine)

            if len(spine_chain) == 1:
                mapping[spine_chain[0]] = "Spine"
                used_standard.add("Spine")
                chest_bone = spine_chain[0]
            elif len(spine_chain) == 2:
                mapping[spine_chain[0]] = "Spine"
                mapping[spine_chain[1]] = "Spine2"
                used_standard.update(["Spine", "Spine2"])
                chest_bone = spine_chain[1]
            else:
                mapping[spine_chain[0]] = "Spine"
                mapping[spine_chain[1]] = "Spine1"
                mapping[spine_chain[-1]] = "Spine2"
                used_standard.update(["Spine", "Spine1", "Spine2"])
                chest_bone = spine_chain[-1]

            chest_children = children.get(chest_bone, [])
            chest_pos = positions.get(chest_bone, hips_pos)

            head_neck_candidates: List[str] = []
            arm_candidates: List[str] = []

            for c in chest_children:
                c_pos = positions.get(c, chest_pos)
                lat_disp = abs(float((c_pos - chest_pos) @ u_lat))
                if lat_disp > lat_thresh:
                    arm_candidates.append(c)
                else:
                    head_neck_candidates.append(c)

            if head_neck_candidates:
                neck_root = max(
                    head_neck_candidates,
                    key=lambda b: max(
                        (float((positions[s] - chest_pos) @ u_up) for s in cls._get_subtree_bones(b, children) if s in positions),
                        default=0.0,
                    ),
                )
                cls._map_head_neck_chain(neck_root, children, mapping, used_standard)

            if len(arm_candidates) >= 2:
                arm_sorted = sorted(arm_candidates, key=get_subtree_lat)
                right_arm_root = arm_sorted[0]
                left_arm_root = arm_sorted[-1]
                cls._map_arm_chain(left_arm_root, "Left", children, positions, u_up, u_fwd, mapping, used_standard)
                cls._map_arm_chain(right_arm_root, "Right", children, positions, u_up, u_fwd, mapping, used_standard)
            elif len(arm_candidates) == 1:
                side = "Left" if get_subtree_lat(arm_candidates[0]) >= float(chest_pos @ u_lat) else "Right"
                cls._map_arm_chain(arm_candidates[0], side, children, positions, u_up, u_fwd, mapping, used_standard)

        return mapping

    @classmethod
    def _map_leg_chain(
        cls,
        leg_root: str,
        side: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe une chaîne de jambe linéaire : UpLeg -> Leg -> Foot -> ToeBase."""
        chain = cls._get_longest_linear_chain(leg_root, children)
        std_names = [f"{side}UpLeg", f"{side}Leg", f"{side}Foot", f"{side}ToeBase"]
        for bone, std in zip(chain, std_names):
            if std not in used_standard:
                mapping[bone] = std
                used_standard.add(std)

    @classmethod
    def _map_arm_chain(
        cls,
        arm_root: str,
        side: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        u_up: np.ndarray,
        u_fwd: np.ndarray,
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe une chaîne de bras : Shoulder/Arm -> ForeArm -> Hand (+ doigts)."""
        chain = cls._get_longest_linear_chain(arm_root, children, stop_on_branch=True)

        if len(chain) >= 4:
            std_names = [f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm", f"{side}Hand"]
        elif len(chain) == 3:
            # Vérifier si chain[0] est court (clavicule sans main) ou bras complet Arm->ForeArm->Hand
            # Si le dernier os a des enfants (doigts), c'est Hand!
            if children.get(chain[-1]):
                std_names = [f"{side}Arm", f"{side}ForeArm", f"{side}Hand"]
            else:
                std_names = [f"{side}Arm", f"{side}ForeArm", f"{side}Hand"]
        elif len(chain) == 2:
            std_names = [f"{side}Arm", f"{side}ForeArm"]
        else:
            std_names = [f"{side}Arm"]

        for bone, std in zip(chain, std_names):
            if std not in used_standard:
                mapping[bone] = std
                used_standard.add(std)

        hand_bone = next((b for b, s in mapping.items() if s == f"{side}Hand"), None)
        if hand_bone:
            finger_roots = children.get(hand_bone, [])
            cls._map_fingers(hand_bone, finger_roots, side, children, positions, u_up, u_fwd, mapping, used_standard)

    @classmethod
    def _map_head_neck_chain(
        cls,
        head_neck_root: str,
        children: Dict[str, List[str]],
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """Mappe la chaîne cervicale et céphalique : Neck -> Head (en ignorant les feuilles HeadTop_End)."""
        chain = cls._get_longest_linear_chain(head_neck_root, children)
        if len(chain) >= 2:
            if "Neck" not in used_standard:
                mapping[chain[0]] = "Neck"
                used_standard.add("Neck")
            if "Head" not in used_standard:
                mapping[chain[1]] = "Head"
                used_standard.add("Head")
        elif len(chain) == 1:
            if "Head" not in used_standard:
                mapping[chain[0]] = "Head"
                used_standard.add("Head")

    @classmethod
    def _map_fingers(
        cls,
        hand_bone: str,
        finger_roots: List[str],
        side: str,
        children: Dict[str, List[str]],
        positions: Dict[str, np.ndarray],
        u_up: np.ndarray,
        u_fwd: np.ndarray,
        mapping: Dict[str, str],
        used_standard: Set[str],
    ) -> None:
        """
        Mappe les doigts de la main en les triant géométriquement du Pouce (+u_fwd, le plus proximal)
        à l'Auriculaire (-u_fwd), sans dépendre de l'ordre arbitraire du graphe.
        """
        if not finger_roots:
            return
        hand_pos = positions.get(hand_bone)
        if hand_pos is not None:
            # Trier du plus antérieur (+u_fwd, Pouce) au plus postérieur (-u_fwd, Auriculaire)
            ordered_roots = sorted(
                finger_roots,
                key=lambda r: float((positions.get(r, hand_pos) - hand_pos) @ u_fwd),
                reverse=True,
            )
        else:
            ordered_roots = list(finger_roots)

        finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        for i, root in enumerate(ordered_roots[:5]):
            fname = finger_names[i]
            f_chain = cls._get_longest_linear_chain(root, children)
            for digit_idx, b in enumerate(f_chain[:3]):
                std_finger = f"{side}Hand{fname}{digit_idx + 1}"
                if std_finger not in used_standard:
                    mapping[b] = std_finger
                    used_standard.add(std_finger)

    @classmethod
    def _get_longest_linear_chain(
        cls,
        start_bone: str,
        children: Dict[str, List[str]],
        stop_on_branch: bool = False,
    ) -> List[str]:
        """Extrait la chaîne principale descendante la plus longue."""
        chain = [start_bone]
        curr = start_bone
        visited = {start_bone}
        while True:
            c_list = [c for c in children.get(curr, []) if c not in visited]
            if not c_list:
                break
            if stop_on_branch and len(c_list) > 1:
                break

            def get_depth(b: str, seen: Set[str]) -> int:
                ch = [c for c in children.get(b, []) if c not in seen]
                if not ch:
                    return 1
                next_seen = seen | {b}
                return 1 + max(get_depth(c, next_seen) for c in ch)

            curr = max(c_list, key=lambda c: get_depth(c, visited))
            visited.add(curr)
            chain.append(curr)
        return chain

    @classmethod
    def _get_subtree_bones(cls, root: str, children: Dict[str, List[str]]) -> List[str]:
        """Retourne la liste de tous les os du sous-arbre enraciné en root."""
        out: List[str] = []
        stack = [root]
        seen: Set[str] = set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            out.append(node)
            stack.extend(children.get(node, []))
        return out

    @classmethod
    def _map_pure_topology_fallback(
        cls,
        root: str,
        children: Dict[str, List[str]],
    ) -> Dict[str, str]:
        """Repli d'urgence topologique minimal si aucune position 3D n'est fournie."""
        mapping: Dict[str, str] = {root: "Hips"}
        c = children.get(root, [])
        if len(c) >= 3:
            mapping[c[0]] = "Spine"
            mapping[c[1]] = "LeftUpLeg"
            mapping[c[2]] = "RightUpLeg"
        elif len(c) == 1:
            mapping[c[0]] = "Spine"
        return mapping
