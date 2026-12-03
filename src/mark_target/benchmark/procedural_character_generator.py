"""Module mixamo_character_generator
====================================
Générateur procédural autonome (zéro dépendance externe hormis NumPy) d'un
personnage humain 3D stylisé, humanisé et statique (sans animation), compatible
à 100 % avec l'armature standard **Mixamo (65 os)** :

1. **Squelette complet à 65 os Mixamo (`build_full_mixamo_65_skeleton`)** :
   - Hiérarchie exacte : `mixamorig:Hips` -> colonne (`Spine`, `Spine1`, `Spine2`),
     cou/tête (`Neck`, `Head`, `HeadTop_End`), épaules/bras/mains (`Left/RightShoulder`,
     `Arm`, `ForeArm`, `Hand`), les **40 phalanges des 10 doigts** (`Thumb1..4`,
     `Index1..4`, `Middle1..4`, `Ring1..4`, `Pinky1..4`) et les membres inférieurs
     (`Left/RightUpLeg`, `Leg`, `Foot`, `ToeBase`, `Toe_End`).
   - Orientations locales de repos (*Bind Poses* T-pose Mixamo, axe local `+Y` le long de
     chaque os) et matrices `inverseBindMatrices`.

2. **Sculpture humaine stylisée & Épuration (`build_procedural_mixamo_character`)** :
   - Corps continu soudé (bassin, taille, cage thoracique, pectoraux, cou, mâchoire,
     menton, pommettes, cavités orbitaires, nez, lèvres, oreilles et crâne).
   - Yeux détaillés (sclère + iris), sourcils, coiffure stylisée avec mèche frontale,
     haut à manches courtes, pantalon ajusté, baskets avec semelles au sol ($Y = 0$)
     et mains anatomiques prolongées par les 10 doigts à 3 phalanges.
   - Épuration sans perte de volume par **filtre passe-bas de Taubin (1995)** et
     attribution des poids de *skinning* (max 4 influences par sommet).

3. **Export statique `.glb` (glTF 2.0) & `.obj`/`.mtl` sans animation** :
   - Exportateur natif **glTF 2.0 binaire (`.glb`)** contenant le maillage multi-matériaux
     (8 matériaux PBR), les normales lissées, `JOINTS_0`, `WEIGHTS_0`, `skins` et
     `inverseBindMatrices` en T-pose statique (aucune piste d'animation générée).
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


# ==============================================================================
# 1. ALGEBRE DES QUATERNIONS & ROTATIONS SUR SO(3)
# ==============================================================================

def quat_identity() -> np.ndarray:
    """Retourne le quaternion unitaire identité [w, x, y, z]."""
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_normalize(q: Sequence[float], eps: float = 1e-12) -> np.ndarray:
    """Normalise un quaternion [w, x, y, z]."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < eps or not np.isfinite(n):
        return quat_identity()
    return arr / n


def quat_inv(q: Sequence[float]) -> np.ndarray:
    """Conjugué/inverse d'un quaternion unitaire [w, x, y, z]."""
    qn = quat_normalize(q)
    return np.array([qn[0], -qn[1], -qn[2], -qn[3]], dtype=np.float64)


def quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Produit hamiltonien de deux quaternions unitaires [w, x, y, z]."""
    aw, ax, ay, az = quat_normalize(a)
    bw, bx, by, bz = quat_normalize(b)
    return quat_normalize(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _quat_mul_raw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produit hamiltonien sans renormalisation (pour la composante duale DQS)."""
    aw, ax, ay, az = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bw, bx, by, bz = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def rotate_vector(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Applique la rotation du quaternion q [w, x, y, z] au vecteur 3D v."""
    qn = quat_normalize(q)
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    w = qn[0]
    u = qn[1:4]
    t = 2.0 * np.cross(u, vec)
    return vec + w * t + np.cross(u, t)


def quaternion_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Convertit un quaternion unitaire [w, x, y, z] en matrice de rotation 3x3."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_from_axis_angle(axis: Sequence[float], degrees: float) -> np.ndarray:
    """Construit un quaternion [w, x, y, z] depuis un axe et un angle en degrés."""
    u = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        return quat_identity()
    u /= norm
    half = 0.5 * np.radians(float(degrees))
    return quat_normalize([np.cos(half), *(np.sin(half) * u)])


def quat_from_two_vectors(u: Sequence[float], v: Sequence[float]) -> np.ndarray:
    """Quaternion de rotation minimale alignant le vecteur unitaire u sur v."""
    u_arr = np.asarray(u, dtype=np.float64).reshape(3)
    v_arr = np.asarray(v, dtype=np.float64).reshape(3)
    nu = float(np.linalg.norm(u_arr))
    nv = float(np.linalg.norm(v_arr))
    if nu < 1e-12 or nv < 1e-12:
        return quat_identity()
    u_n = u_arr / nu
    v_n = v_arr / nv
    dot = float(np.dot(u_n, v_n))
    if dot >= 1.0 - 1e-10:
        return quat_identity()
    if dot <= -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u_n[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(u_n, ortho)
        axis /= np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    axis = np.cross(u_n, v_n)
    return quat_normalize([1.0 + dot, axis[0], axis[1], axis[2]])


# ==============================================================================
# 2. CONSTRUCTION DU SQUELETTE MIXAMO COMPLET (65 OS)
# ==============================================================================

@dataclass
class MixamoSkeleton65:
    """Armature hiérarchique complète Mixamo à 65 articulations."""

    name: str
    parents: Dict[str, Optional[str]]
    rest_positions: Dict[str, np.ndarray]
    rest_rotations: Dict[str, np.ndarray]
    ordered_bones: List[str]
    local_rest_offsets: Dict[str, np.ndarray]
    local_rest_rotations: Dict[str, np.ndarray]

    def forward_kinematics(
        self,
        root_position: np.ndarray,
        local_anim_rotations: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Calcule les positions et orientations monde de chaque os à partir des rotations locales."""
        world_pos: Dict[str, np.ndarray] = {}
        world_rot: Dict[str, np.ndarray] = {}

        for bone in self.ordered_bones:
            parent = self.parents[bone]
            q_bind = self.rest_rotations[bone]
            q_anim = quat_normalize(local_anim_rotations.get(bone, quat_identity()))

            if parent is None:
                world_pos[bone] = np.asarray(root_position, dtype=np.float64).reshape(3).copy()
                world_rot[bone] = quat_mul(q_bind, q_anim)
            else:
                q_rel = quat_mul(self.local_rest_rotations[bone], q_anim)
                world_rot[bone] = quat_mul(world_rot[parent], q_rel)
                world_pos[bone] = world_pos[parent] + rotate_vector(
                    world_rot[parent], self.local_rest_offsets[bone]
                )
        return world_pos, world_rot

    def compute_inverse_bind_matrices(self) -> np.ndarray:
        """Calcule le tenseur (65, 4, 4) des matrices inverseBindMatrices (row-major)."""
        ibms = np.zeros((len(self.ordered_bones), 4, 4), dtype=np.float64)
        for idx, bone in enumerate(self.ordered_bones):
            M_bind = np.eye(4, dtype=np.float64)
            M_bind[:3, :3] = quaternion_to_matrix(self.rest_rotations[bone])
            M_bind[:3, 3] = self.rest_positions[bone]
            ibms[idx] = np.linalg.inv(M_bind)
        return ibms


def build_full_mixamo_65_skeleton(
    height_m: float = 1.76,
    use_mixamo_prefix: bool = True,
) -> MixamoSkeleton65:
    """
    Génère l'armature complète Mixamo à **65 articulations** en T-pose (Y-up, regard +Z) :
    - Tronc & Tête (7) : Hips, Spine, Spine1, Spine2, Neck, Head, HeadTop_End
    - Bras & Mains gauche/droite (2 x 24 = 48) : Shoulder, Arm, ForeArm, Hand + 5 doigts x 4 joints
    - Jambes & Pieds gauche/droite (2 x 5 = 10) : UpLeg, Leg, Foot, ToeBase, Toe_End
    """
    prefix = "mixamorig:" if use_mixamo_prefix else ""
    b = lambda name: f"{prefix}{name}"
    s = float(height_m) / 1.76

    parents: Dict[str, Optional[str]] = {
        b("Hips"): None,
        b("Spine"): b("Hips"),
        b("Spine1"): b("Spine"),
        b("Spine2"): b("Spine1"),
        b("Neck"): b("Spine2"),
        b("Head"): b("Neck"),
        b("HeadTop_End"): b("Head"),
    }

    rest_positions: Dict[str, np.ndarray] = {
        b("Hips"): np.array([0.0, 0.97 * s, 0.0]),
        b("Spine"): np.array([0.0, 1.09 * s, 0.004 * s]),
        b("Spine1"): np.array([0.0, 1.23 * s, 0.008 * s]),
        b("Spine2"): np.array([0.0, 1.39 * s, 0.004 * s]),
        b("Neck"): np.array([0.0, 1.51 * s, 0.0]),
        b("Head"): np.array([0.0, 1.59 * s, 0.010 * s]),
        b("HeadTop_End"): np.array([0.0, 1.76 * s, 0.010 * s]),
    }

    # Bras, mains et 20 phalanges par côté (gauche = +X, droite = -X)
    finger_specs: List[Tuple[str, float, float, Tuple[float, float, float]]] = [
        ("Thumb", 0.032, 0.048, (0.034, 0.028, 0.024)),
        ("Index", 0.088, 0.034, (0.036, 0.024, 0.020)),
        ("Middle", 0.092, 0.011, (0.040, 0.026, 0.021)),
        ("Ring", 0.089, -0.012, (0.037, 0.024, 0.019)),
        ("Pinky", 0.082, -0.033, (0.030, 0.019, 0.016)),
    ]

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        parents[b(f"{side}Shoulder")] = b("Spine2")
        parents[b(f"{side}Arm")] = b(f"{side}Shoulder")
        parents[b(f"{side}ForeArm")] = b(f"{side}Arm")
        parents[b(f"{side}Hand")] = b(f"{side}ForeArm")

        y_arm = 1.45 * s
        rest_positions[b(f"{side}Shoulder")] = np.array([sign * 0.065 * s, y_arm, 0.0])
        rest_positions[b(f"{side}Arm")] = np.array([sign * 0.185 * s, y_arm, 0.0])
        rest_positions[b(f"{side}ForeArm")] = np.array([sign * 0.455 * s, y_arm, -0.010 * s])
        p_hand = np.array([sign * 0.705 * s, y_arm, 0.0])
        rest_positions[b(f"{side}Hand")] = p_hand

        for f_name, palm_x, palm_z, seg_lens in finger_specs:
            # Direction du doigt : le pouce est orienté à 38° vers l'avant (+Z), les autres le long de +-X
            if f_name == "Thumb":
                f_dir = np.array([sign * np.cos(np.radians(38.0)), -0.12, np.sin(np.radians(38.0))])
            else:
                f_dir = np.array([sign, -0.04, 0.0])
            f_dir /= np.linalg.norm(f_dir)

            p_curr = p_hand + np.array([sign * palm_x * s, -0.006 * s, palm_z * s])
            prev_joint = b(f"{side}Hand")
            for idx_j in range(1, 5):
                j_name = b(f"{side}Hand{f_name}{idx_j}")
                parents[j_name] = prev_joint
                rest_positions[j_name] = p_curr.copy()
                if idx_j <= 3:
                    p_curr = p_curr + f_dir * (seg_lens[idx_j - 1] * s)
                prev_joint = j_name

        # Membres inférieurs (5 os par jambe)
        parents[b(f"{side}UpLeg")] = b("Hips")
        parents[b(f"{side}Leg")] = b(f"{side}UpLeg")
        parents[b(f"{side}Foot")] = b(f"{side}Leg")
        parents[b(f"{side}ToeBase")] = b(f"{side}Foot")
        parents[b(f"{side}Toe_End")] = b(f"{side}ToeBase")

        x_leg = sign * 0.102 * s
        rest_positions[b(f"{side}UpLeg")] = np.array([x_leg, 0.92 * s, 0.0])
        rest_positions[b(f"{side}Leg")] = np.array([x_leg, 0.50 * s, 0.012 * s])
        rest_positions[b(f"{side}Foot")] = np.array([x_leg, 0.085 * s, -0.022 * s])
        rest_positions[b(f"{side}ToeBase")] = np.array([x_leg, 0.020 * s, 0.108 * s])
        rest_positions[b(f"{side}Toe_End")] = np.array([x_leg, 0.015 * s, 0.185 * s])

    # Tri topologique parent -> enfant
    ordered_bones: List[str] = []
    visited = set()

    def _visit(bone: str) -> None:
        if bone in visited:
            return
        p = parents[bone]
        if p is not None:
            _visit(p)
        visited.add(bone)
        ordered_bones.append(bone)

    for bn in parents:
        _visit(bn)

    # Calcul automatique des orientations de repos Mixamo (+Y local aligné avec l'axe de chaque os)
    children_map: Dict[str, List[str]] = {bn: [] for bn in ordered_bones}
    for bn, p in parents.items():
        if p is not None:
            children_map[p].append(bn)

    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rest_rotations: Dict[str, np.ndarray] = {}

    for bn in ordered_bones:
        kids = children_map[bn]
        if bn.endswith("Hand"):
            # La main pointe vers Middle1
            mid_bone = bn.replace("Hand", "HandMiddle1")
            vec = rest_positions[mid_bone] - rest_positions[bn]
            rest_rotations[bn] = quat_from_two_vectors(y_axis, vec)
        elif kids:
            # Aligner +Y local vers l'enfant principal
            best_kid = max(
                kids,
                key=lambda k: float(np.linalg.norm(rest_positions[k] - rest_positions[bn])),
            )
            vec = rest_positions[best_kid] - rest_positions[bn]
            rest_rotations[bn] = quat_from_two_vectors(y_axis, vec)
        else:
            # Extrémité (feuille) : hérite de l'orientation du parent
            p = parents[bn]
            rest_rotations[bn] = rest_rotations[p].copy() if p is not None else quat_identity()

    # Calcul des offsets et rotations relatifs de repos
    local_rest_offsets: Dict[str, np.ndarray] = {}
    local_rest_rotations: Dict[str, np.ndarray] = {}
    for bn in ordered_bones:
        p = parents[bn]
        if p is None:
            local_rest_offsets[bn] = np.zeros(3, dtype=np.float64)
            local_rest_rotations[bn] = rest_rotations[bn].copy()
        else:
            q_p_inv = quat_inv(rest_rotations[p])
            local_rest_offsets[bn] = rotate_vector(
                q_p_inv, rest_positions[bn] - rest_positions[p]
            )
            local_rest_rotations[bn] = quat_mul(q_p_inv, rest_rotations[bn])

    assert len(ordered_bones) == 65, f"Attendu 65 os Mixamo, obtenu {len(ordered_bones)}"
    return MixamoSkeleton65(
        name=f"MixamoArmature65_{int(round(height_m * 100))}cm",
        parents=parents,
        rest_positions=rest_positions,
        rest_rotations=rest_rotations,
        ordered_bones=ordered_bones,
        local_rest_offsets=local_rest_offsets,
        local_rest_rotations=local_rest_rotations,
    )


# ==============================================================================
# 3. PERSONNAGE HUMAIN 3D STYLISÉ (STATIQUE / SANS ANIMATION) & EXPORT GLB / OBJ
# ==============================================================================

@dataclass
class PBRMaterialSpec:
    """Définition d'un matériau PBR glTF 2.0 / Wavefront MTL."""

    name: str
    base_color: Tuple[float, float, float, float]
    metallic: float = 0.0
    roughness: float = 0.65


DEFAULT_CHARACTER_MATERIALS: List[PBRMaterialSpec] = [
    PBRMaterialSpec("Skin_Warm", (0.87, 0.67, 0.55, 1.0), metallic=0.0, roughness=0.56),
    PBRMaterialSpec("Hair_Espresso", (0.14, 0.10, 0.08, 1.0), metallic=0.02, roughness=0.64),
    PBRMaterialSpec("Eyes_Sclera", (0.97, 0.97, 0.98, 1.0), metallic=0.0, roughness=0.14),
    PBRMaterialSpec("Eyes_Iris", (0.15, 0.36, 0.49, 1.0), metallic=0.05, roughness=0.12),
    PBRMaterialSpec("Top_Cobalt", (0.18, 0.39, 0.63, 1.0), metallic=0.0, roughness=0.78),
    PBRMaterialSpec("Pants_Charcoal", (0.16, 0.18, 0.22, 1.0), metallic=0.0, roughness=0.82),
    PBRMaterialSpec("Shoes_White", (0.93, 0.94, 0.96, 1.0), metallic=0.0, roughness=0.44),
    PBRMaterialSpec("Shoes_Sole", (0.12, 0.13, 0.15, 1.0), metallic=0.0, roughness=0.75),
]


def _taubin_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 6,
    lam: float = 0.50,
    mu: float = -0.53,
    pin_boundary: bool = True,
) -> np.ndarray:
    """Lissage passe-bas de Taubin préservant le volume et les bordures d'ourlets."""
    verts = vertices.copy()
    n_v = len(verts)
    if n_v == 0 or len(faces) == 0 or iterations <= 0:
        return verts

    neighbors: List[set] = [set() for _ in range(n_v)]
    edge_counts: Dict[Tuple[int, int], int] = {}
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        neighbors[ia].update((ib, ic))
        neighbors[ib].update((ia, ic))
        neighbors[ic].update((ia, ib))
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    boundary = np.zeros(n_v, dtype=bool)
    if pin_boundary:
        for (u, v), cnt in edge_counts.items():
            if cnt == 1:
                boundary[u] = True
                boundary[v] = True

    for _ in range(iterations):
        for factor in (lam, mu):
            nxt = verts.copy()
            for i in range(n_v):
                if boundary[i]:
                    continue
                nbrs = list(neighbors[i])
                if nbrs:
                    nxt[i] = verts[i] + factor * (np.mean(verts[nbrs], axis=0) - verts[i])
            verts = nxt
    return verts


def _diffuse_weights(
    weights: np.ndarray,
    faces: np.ndarray,
    iterations: int = 3,
    alpha: float = 0.36,
) -> np.ndarray:
    """Adoucit les transitions de poids de skinning sur la topologie et limite à 4 influences."""
    w = weights.copy()
    n_v = len(w)
    if n_v == 0 or len(faces) == 0:
        return w

    neighbors: List[set] = [set() for _ in range(n_v)]
    for a, b, c in faces:
        neighbors[a].update((int(b), int(c)))
        neighbors[b].update((int(a), int(c)))
        neighbors[c].update((int(a), int(b)))

    for _ in range(iterations):
        nxt = w.copy()
        for i in range(n_v):
            nbrs = list(neighbors[i])
            if nbrs:
                nxt[i] = (1.0 - alpha) * w[i] + alpha * np.mean(w[nbrs], axis=0)
        w = np.clip(nxt, 0.0, None)
        s = np.sum(w, axis=1, keepdims=True)
        w = w / np.where(s > 1e-12, s, 1.0)

    # Conserver au plus 4 influences non nulles par sommet (compatibilité glTF 2.0 VEC4)
    for i in range(n_v):
        top4 = np.argsort(w[i])[::-1][:4]
        masked = np.zeros_like(w[i])
        masked[top4] = w[i, top4]
        tot = float(np.sum(masked))
        w[i] = (masked / tot) if tot > 1e-12 else masked

    return w


@dataclass
class ProceduralMixamoCharacter:
    """Personnage humain 3D stylisé statique riggé sur l'armature Mixamo 65 os."""

    name: str
    vertices: np.ndarray          # (V, 3)
    faces: np.ndarray             # (F, 3)
    skinning_weights: np.ndarray  # (V, 65)
    skeleton: MixamoSkeleton65
    face_materials: Optional[np.ndarray] = None  # (F,) index matériau par triangle
    materials: List[PBRMaterialSpec] = field(
        default_factory=lambda: list(DEFAULT_CHARACTER_MATERIALS)
    )

    def compute_vertex_normals(self, vertices: Optional[np.ndarray] = None) -> np.ndarray:
        """Calcule les normales unitaires par sommet pondérées par l'aire des triangles."""
        v = self.vertices if vertices is None else vertices
        normals = np.zeros_like(v)
        v0 = v[self.faces[:, 0]]
        v1 = v[self.faces[:, 1]]
        v2 = v[self.faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for k in range(3):
            np.add.at(normals, self.faces[:, k], fn)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        return normals / np.where(norms > 1e-12, norms, 1.0)

    def deform_dqs(
        self,
        root_position: np.ndarray,
        local_anim_rotations: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Déforme le maillage par Dual Quaternion Skinning (Kavan et al. 2008) si animé."""
        w_pos, w_rot = self.skeleton.forward_kinematics(root_position, local_anim_rotations)
        n_joints = len(self.skeleton.ordered_bones)
        q_real = np.zeros((n_joints, 4), dtype=np.float64)
        q_real[:, 0] = 1.0
        q_dual = np.zeros((n_joints, 4), dtype=np.float64)

        for j_idx, bn in enumerate(self.skeleton.ordered_bones):
            qr = quat_mul(w_rot[bn], quat_inv(self.skeleton.rest_rotations[bn]))
            t_vec = w_pos[bn] - rotate_vector(qr, self.skeleton.rest_positions[bn])
            qd = 0.5 * _quat_mul_raw(np.array([0.0, t_vec[0], t_vec[1], t_vec[2]]), qr)
            q_real[j_idx] = qr
            q_dual[j_idx] = qd

        dom_j = np.argmax(self.skinning_weights, axis=1)
        deformed = np.zeros_like(self.vertices)

        for i in range(len(self.vertices)):
            w_row = self.skinning_weights[i]
            active = np.where(w_row > 1e-8)[0]
            if len(active) == 0:
                deformed[i] = self.vertices[i]
                continue
            q_ref = q_real[dom_j[i]]
            br = np.zeros(4, dtype=np.float64)
            bd = np.zeros(4, dtype=np.float64)
            for j_idx in active:
                wij = float(w_row[j_idx])
                qr, qd = q_real[j_idx], q_dual[j_idx]
                if float(np.dot(qr, q_ref)) < 0.0:
                    qr, qd = -qr, -qd
                br += wij * qr
                bd += wij * qd
            nr = float(np.linalg.norm(br))
            if nr < 1e-12:
                deformed[i] = self.vertices[i]
                continue
            ur = br / nr
            ud = bd / nr
            ud = ud - float(np.dot(ur, ud)) * ur
            t_out = 2.0 * _quat_mul_raw(ud, np.array([ur[0], -ur[1], -ur[2], -ur[3]]))[1:4]
            deformed[i] = rotate_vector(ur, self.vertices[i]) + t_out

        return deformed

    def export_obj(
        self,
        filepath: str,
        deformed_vertices: Optional[np.ndarray] = None,
    ) -> str:
        """Exporte le personnage 3D au format Wavefront OBJ + fichier matériaux MTL associé."""
        verts = self.vertices if deformed_vertices is None else deformed_vertices
        normals = self.compute_vertex_normals(verts)
        mtl_path = os.path.splitext(filepath)[0] + ".mtl"
        mtl_filename = os.path.basename(mtl_path)

        with open(mtl_path, "w", encoding="utf-8") as mf:
            mf.write(f"# Materiaux PBR pour {self.name}\n")
            for mat in self.materials:
                r, g, b, _ = mat.base_color
                mf.write(f"newmtl {mat.name}\n")
                mf.write(f"Kd {r:.4f} {g:.4f} {b:.4f}\n")
                mf.write(f"Ka {r * 0.25:.4f} {g * 0.25:.4f} {b * 0.25:.4f}\n")
                spec = max(0.05, 1.0 - mat.roughness) * 0.35
                mf.write(f"Ks {spec:.4f} {spec:.4f} {spec:.4f}\n")
                mf.write(f"Ns {max(10.0, (1.0 - mat.roughness) * 180.0):.1f}\n\n")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# Personnage 3D Stylise Mixamo Statique (65 os) : {self.name}\n")
            f.write(f"mtllib {mtl_filename}\n")
            f.write(f"o {self.name}\n")
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for vn in normals:
                f.write(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")

            if self.face_materials is not None and len(self.face_materials) == len(self.faces):
                for m_idx, mat in enumerate(self.materials):
                    tri_subset = self.faces[self.face_materials == m_idx]
                    if len(tri_subset) == 0:
                        continue
                    f.write(f"g {mat.name}\n")
                    f.write(f"usemtl {mat.name}\n")
                    for a, b, c in tri_subset:
                        ia, ib, ic = int(a) + 1, int(b) + 1, int(c) + 1
                        f.write(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}\n")
            else:
                for a, b, c in self.faces:
                    ia, ib, ic = int(a) + 1, int(b) + 1, int(c) + 1
                    f.write(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}\n")
        return filepath

    def export_glb(
        self,
        filepath: str,
        include_skin: bool = True,
    ) -> str:
        """
        Exporte le personnage complet au format binaire **glTF 2.0 (`.glb`) sans animation** :
        - Contient le maillage 3D multi-matériaux (`POSITION`, `NORMAL`, et `JOINTS_0`/`WEIGHTS_0`
          si `include_skin=True`)
        - Contient la hiérarchie statique en T-pose des 65 nœuds Mixamo, le `skin` et
          `inverseBindMatrices` (aucun bloc `animations` dans le fichier)
        - Directement lisible dans Blender, Three.js, Unity, Unreal Engine ou Windows 3D Viewer.
        """
        verts_f32 = self.vertices.astype(np.float32)
        norms_f32 = self.compute_vertex_normals().astype(np.float32)

        n_v = len(self.vertices)
        joints_u8 = np.zeros((n_v, 4), dtype=np.uint8)
        weights_f32 = np.zeros((n_v, 4), dtype=np.float32)
        for i in range(n_v):
            top4 = np.argsort(self.skinning_weights[i])[::-1][:4]
            w4 = self.skinning_weights[i, top4].astype(np.float32)
            s_w = float(np.sum(w4))
            if s_w > 1e-8:
                w4 /= s_w
            else:
                w4[0] = 1.0
            joints_u8[i] = top4.astype(np.uint8)
            weights_f32[i] = w4

        # glTF stocke les MAT4 en column-major -> transposition de (65, 4, 4)
        ibm_col_major = (
            self.skeleton.compute_inverse_bind_matrices().transpose(0, 2, 1).astype(np.float32)
        )

        bin_chunks = bytearray()
        buffer_views: List[Dict[str, Any]] = []
        accessors: List[Dict[str, Any]] = []

        def _append_accessor(
            data: np.ndarray,
            component_type: int,
            acc_type: str,
            target: Optional[int] = None,
            include_minmax: bool = False,
        ) -> int:
            raw_bytes = data.tobytes()
            while len(bin_chunks) % 4 != 0:
                bin_chunks.append(0)
            byte_offset = len(bin_chunks)
            bin_chunks.extend(raw_bytes)

            bv_dict: Dict[str, Any] = {
                "buffer": 0,
                "byteOffset": byte_offset,
                "byteLength": len(raw_bytes),
            }
            if target is not None:
                bv_dict["target"] = target
            bv_idx = len(buffer_views)
            buffer_views.append(bv_dict)

            acc_dict: Dict[str, Any] = {
                "bufferView": bv_idx,
                "componentType": component_type,
                "count": int(data.shape[0]),
                "type": acc_type,
            }
            if include_minmax:
                acc_dict["min"] = [float(x) for x in np.min(data, axis=0)]
                acc_dict["max"] = [float(x) for x in np.max(data, axis=0)]
            acc_idx = len(accessors)
            accessors.append(acc_dict)
            return acc_idx

        acc_pos = _append_accessor(verts_f32, 5126, "VEC3", target=34962, include_minmax=True)
        acc_norm = _append_accessor(norms_f32, 5126, "VEC3", target=34962)

        base_attributes: Dict[str, int] = {
            "POSITION": acc_pos,
            "NORMAL": acc_norm,
        }
        if include_skin:
            acc_joints = _append_accessor(joints_u8, 5121, "VEC4", target=34962)
            acc_weights = _append_accessor(weights_f32, 5126, "VEC4", target=34962)
            base_attributes["JOINTS_0"] = acc_joints
            base_attributes["WEIGHTS_0"] = acc_weights

        # Construire une primitive par matériau PBR présent sur le personnage
        primitives: List[Dict[str, Any]] = []
        if self.face_materials is not None and len(self.face_materials) == len(self.faces):
            for m_idx in range(len(self.materials)):
                sub_faces = self.faces[self.face_materials == m_idx]
                if len(sub_faces) == 0:
                    continue
                idx_u32 = sub_faces.reshape(-1).astype(np.uint32)
                acc_sub_idx = _append_accessor(idx_u32, 5125, "SCALAR", target=34963)
                primitives.append(
                    {
                        "attributes": dict(base_attributes),
                        "indices": acc_sub_idx,
                        "material": m_idx,
                    }
                )
        else:
            indices_u32 = self.faces.reshape(-1).astype(np.uint32)
            acc_idx = _append_accessor(indices_u32, 5125, "SCALAR", target=34963)
            primitives.append(
                {
                    "attributes": dict(base_attributes),
                    "indices": acc_idx,
                    "material": 0,
                }
            )

        nodes: List[Dict[str, Any]] = []
        scene_nodes: List[int] = []

        if include_skin:
            acc_ibm = _append_accessor(ibm_col_major, 5126, "MAT4")
            ordered = self.skeleton.ordered_bones
            bone_to_node = {bn: i for i, bn in enumerate(ordered)}
            children_of: Dict[str, List[int]] = {bn: [] for bn in ordered}
            for bn in ordered:
                p = self.skeleton.parents[bn]
                if p is not None:
                    children_of[p].append(bone_to_node[bn])

            for bn in ordered:
                p = self.skeleton.parents[bn]
                t_loc = (
                    self.skeleton.rest_positions[bn]
                    if p is None
                    else self.skeleton.local_rest_offsets[bn]
                )
                q_loc = self.skeleton.local_rest_rotations[bn]
                node_dict: Dict[str, Any] = {
                    "name": bn,
                    "translation": [float(t_loc[0]), float(t_loc[1]), float(t_loc[2])],
                    "rotation": [float(q_loc[1]), float(q_loc[2]), float(q_loc[3]), float(q_loc[0])],
                }
                if children_of[bn]:
                    node_dict["children"] = children_of[bn]
                nodes.append(node_dict)

            armature_node_idx = len(nodes)
            nodes.append({"name": "Armature", "children": [0]})

            mesh_node_idx = len(nodes)
            nodes.append({"name": self.name, "mesh": 0, "skin": 0})
            scene_nodes = [armature_node_idx, mesh_node_idx]
        else:
            nodes.append({"name": self.name, "mesh": 0})
            scene_nodes = [0]

        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)

        gltf_materials = [
            {
                "name": m.name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [float(c) for c in m.base_color],
                    "metallicFactor": float(m.metallic),
                    "roughnessFactor": float(m.roughness),
                },
            }
            for m in self.materials
        ]

        gltf_doc: Dict[str, Any] = {
            "asset": {
                "version": "2.0",
                "generator": "StylizedMixamoStaticCharacterGenerator65 (Python/NumPy)",
            },
            "scene": 0,
            "scenes": [{"name": "Scene", "nodes": scene_nodes}],
            "nodes": nodes,
            "meshes": [
                {
                    "name": f"{self.name}_Mesh",
                    "primitives": primitives,
                }
            ],
            "materials": gltf_materials,
            "buffers": [{"byteLength": len(bin_chunks)}],
            "bufferViews": buffer_views,
            "accessors": accessors,
        }

        if include_skin:
            gltf_doc["skins"] = [
                {
                    "name": "Armature",
                    "inverseBindMatrices": acc_ibm,
                    "skeleton": 0,
                    "joints": list(range(len(self.skeleton.ordered_bones))),
                }
            ]

        json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"))
        while len(json_bytes) % 4 != 0:
            json_bytes.append(0x20)

        total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
        with open(filepath, "wb") as out:
            out.write(struct.pack("<III", 0x46546C67, 2, total_length))
            out.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
            out.write(json_bytes)
            out.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
            out.write(bin_chunks)

        return filepath


class _StylizedMeshBuilder:
    """Constructeur interne de surfaces 3D continues avec normales sortantes garanties."""

    def __init__(self, n_joints: int) -> None:
        self.n_joints = n_joints
        self.verts: List[np.ndarray] = []
        self.weights: List[np.ndarray] = []
        self.faces: List[np.ndarray] = []
        self.face_mats: List[int] = []

    def add_ring_strip(
        self,
        rings_pts: List[np.ndarray],
        rings_weights: List[np.ndarray],
        mat_idx: int,
        cap_start: bool = False,
        cap_end: bool = False,
        taubin_iters: int = 5,
    ) -> None:
        """Construit une surface tubulaire continue à partir d'une séquence d'anneaux fermés."""
        n_rings = len(rings_pts)
        if n_rings < 2:
            return
        n_seg = len(rings_pts[0])
        base_v = len(self.verts)

        local_verts: List[np.ndarray] = []
        local_weights: List[np.ndarray] = []
        local_faces: List[np.ndarray] = []

        for r_idx in range(n_rings):
            for k in range(n_seg):
                local_verts.append(rings_pts[r_idx][k].copy())
                local_weights.append(rings_weights[r_idx][k].copy())

        # Déterminer automatiquement l'orientation CCW sortante sur le premier anneau
        c0 = np.mean(rings_pts[0], axis=0)
        p00 = rings_pts[0][0]
        p01 = rings_pts[0][1]
        p11 = rings_pts[1][1]
        test_n = np.cross(p01 - p00, p11 - p00)
        flip = float(np.dot(test_n, p00 - c0)) < 0.0

        for r_idx in range(n_rings - 1):
            r0 = r_idx * n_seg
            r1 = (r_idx + 1) * n_seg
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                if not flip:
                    local_faces.append(np.array([r0 + k, r0 + kn, r1 + kn], dtype=np.int64))
                    local_faces.append(np.array([r0 + k, r1 + kn, r1 + k], dtype=np.int64))
                else:
                    local_faces.append(np.array([r0 + k, r1 + kn, r0 + kn], dtype=np.int64))
                    local_faces.append(np.array([r0 + k, r1 + k, r1 + kn], dtype=np.int64))

        if cap_start:
            c_idx = len(local_verts)
            c_pt = np.mean(rings_pts[0], axis=0)
            c_w = np.mean(rings_weights[0], axis=0)
            local_verts.append(c_pt)
            local_weights.append(c_w)
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                if not flip:
                    local_faces.append(np.array([c_idx, kn, k], dtype=np.int64))
                else:
                    local_faces.append(np.array([c_idx, k, kn], dtype=np.int64))

        if cap_end:
            c_idx = len(local_verts)
            c_pt = np.mean(rings_pts[-1], axis=0)
            c_w = np.mean(rings_weights[-1], axis=0)
            local_verts.append(c_pt)
            local_weights.append(c_w)
            last_r = (n_rings - 1) * n_seg
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                if not flip:
                    local_faces.append(np.array([c_idx, last_r + k, last_r + kn], dtype=np.int64))
                else:
                    local_faces.append(np.array([c_idx, last_r + kn, last_r + k], dtype=np.int64))

        v_arr = np.array(local_verts, dtype=np.float64)
        f_arr = np.array(local_faces, dtype=np.int64)
        w_arr = np.array(local_weights, dtype=np.float64)

        if taubin_iters > 0:
            v_arr = _taubin_smooth(v_arr, f_arr, iterations=taubin_iters, pin_boundary=True)
        w_arr = _diffuse_weights(w_arr, f_arr, iterations=2)

        self.verts.extend(v_arr)
        self.weights.extend(w_arr)
        for tri in f_arr:
            self.faces.append(tri + base_v)
            self.face_mats.append(mat_idx)

    def add_uv_sphere(
        self,
        center: np.ndarray,
        radii: Tuple[float, float, float],
        bone_idx: int,
        mat_idx: int,
        n_lat: int = 12,
        n_lon: int = 18,
    ) -> None:
        """Ajoute un ellipsoïde fermé (yeux, détails organiques) lié à un os."""
        base_v = len(self.verts)
        rx, ry, rz = radii
        w_row = np.zeros(self.n_joints, dtype=np.float64)
        w_row[bone_idx] = 1.0

        self.verts.append(center + np.array([0.0, ry, 0.0]))
        self.weights.append(w_row.copy())

        for i in range(1, n_lat):
            phi = np.pi * (i / n_lat)
            sp, cp = np.sin(phi), np.cos(phi)
            for j in range(n_lon):
                theta = 2.0 * np.pi * (j / n_lon)
                pt = center + np.array([rx * sp * np.cos(theta), ry * cp, rz * sp * np.sin(theta)])
                self.verts.append(pt)
                self.weights.append(w_row.copy())

        south_idx = len(self.verts)
        self.verts.append(center + np.array([0.0, -ry, 0.0]))
        self.weights.append(w_row.copy())

        for j in range(n_lon):
            jn = (j + 1) % n_lon
            self.faces.append(np.array([base_v, base_v + 1 + jn, base_v + 1 + j], dtype=np.int64))
            self.face_mats.append(mat_idx)

        for i in range(n_lat - 2):
            r0 = base_v + 1 + i * n_lon
            r1 = base_v + 1 + (i + 1) * n_lon
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                self.faces.append(np.array([r0 + j, r0 + jn, r1 + jn], dtype=np.int64))
                self.face_mats.append(mat_idx)
                self.faces.append(np.array([r0 + j, r1 + jn, r1 + j], dtype=np.int64))
                self.face_mats.append(mat_idx)

        last_r = base_v + 1 + (n_lat - 2) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            self.faces.append(np.array([south_idx, last_r + j, last_r + jn], dtype=np.int64))
            self.face_mats.append(mat_idx)


def build_procedural_mixamo_character(
    name: str = "MixamoStylizedHuman65",
    height_m: float = 1.76,
    use_mixamo_prefix: bool = True,
    radial_segments: int = 28,
    taubin_iterations: int = 6,
) -> ProceduralMixamoCharacter:
    """
    Génère à partir de zéro un **personnage humain 3D stylisé et humanisé** en pose de repos
    statique (T-pose) riggé sur l'armature complète **Mixamo à 65 os**, incluant :
    - Torse, bassin, cou et tête continus soudés avec sculpture faciale (mâchoire, menton,
      pommettes, nez, lèvres, arcades sourcilières, oreilles)
    - Yeux détaillés (sclère + iris coloré), sourcils et coiffure stylisée avec mèche
    - Vêtements modernes (haut à manches courtes, pantalon ajusté, baskets avec semelles)
    - Bras continus, paumes anatomiques et 10 doigts articulés à 3 phalanges
    """
    skel = build_full_mixamo_65_skeleton(height_m=height_m, use_mixamo_prefix=use_mixamo_prefix)
    prefix = "mixamorig:" if use_mixamo_prefix else ""
    b = lambda bn: f"{prefix}{bn}"
    s = float(height_m) / 1.76

    bone_to_idx = {bn: i for i, bn in enumerate(skel.ordered_bones)}
    n_joints = len(skel.ordered_bones)
    builder = _StylizedMeshBuilder(n_joints)

    MAT_SKIN = 0
    MAT_HAIR = 1
    MAT_SCLERA = 2
    MAT_IRIS = 3
    MAT_TOP = 4
    MAT_PANTS = 5
    MAT_SHOE = 6
    MAT_SOLE = 7

    n_seg = max(24, int(radial_segments))
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    sin_t = np.sin(angles)  # composante latérale X
    cos_t = np.cos(angles)  # composante antérieure Z

    def _blend_bone_weights(y_val: float, chain_bones: List[str]) -> np.ndarray:
        """Calcule des poids LBS continus le long d'une chaîne verticale d'os."""
        w = np.zeros(n_joints, dtype=np.float64)
        ys = [float(skel.rest_positions[bn][1]) for bn in chain_bones]
        if y_val <= ys[0]:
            w[bone_to_idx[chain_bones[0]]] = 1.0
            return w
        if y_val >= ys[-1]:
            w[bone_to_idx[chain_bones[-1]]] = 1.0
            return w
        for i in range(len(ys) - 1):
            if ys[i] <= y_val <= ys[i + 1]:
                span = max(ys[i + 1] - ys[i], 1e-6)
                t = (y_val - ys[i]) / span
                alpha = t * t * (3.0 - 2.0 * t)
                w[bone_to_idx[chain_bones[i]]] = 1.0 - alpha
                w[bone_to_idx[chain_bones[i + 1]]] = alpha
                return w
        w[bone_to_idx[chain_bones[-1]]] = 1.0
        return w

    # ==========================================================================
    # 1. CORPS CONTINU : BASSIN -> TORSE -> COU -> VISAGE & CRANE SCULPTES
    # ==========================================================================
    spine_chain = [b("Hips"), b("Spine"), b("Spine1"), b("Spine2"), b("Neck"), b("Head"), b("HeadTop_End")]

    torso_head_stations: List[Tuple[float, float, float, float, float]] = [
        (0.89, 0.145, 0.095, 0.115, -0.005),
        (0.94, 0.168, 0.108, 0.128, -0.005),
        (0.99, 0.162, 0.105, 0.118, 0.000),
        (1.05, 0.144, 0.098, 0.102, 0.003),
        (1.11, 0.136, 0.095, 0.096, 0.005),
        (1.18, 0.148, 0.104, 0.104, 0.007),
        (1.26, 0.164, 0.118, 0.112, 0.010),
        (1.34, 0.178, 0.128, 0.118, 0.012),
        (1.41, 0.192, 0.122, 0.115, 0.006),
        (1.46, 0.155, 0.095, 0.095, 0.000),
        (1.495, 0.072, 0.064, 0.066, -0.002),
        (1.530, 0.056, 0.056, 0.058, 0.000),
        (1.562, 0.054, 0.055, 0.058, 0.003),
        (1.575, 0.044, 0.074, 0.062, 0.012),
        (1.590, 0.056, 0.088, 0.074, 0.012),
        (1.606, 0.064, 0.091, 0.082, 0.011),
        (1.622, 0.071, 0.092, 0.088, 0.010),
        (1.638, 0.076, 0.091, 0.093, 0.010),
        (1.655, 0.077, 0.088, 0.096, 0.009),
        (1.672, 0.078, 0.091, 0.098, 0.009),
        (1.695, 0.080, 0.091, 0.098, 0.008),
        (1.722, 0.075, 0.084, 0.092, 0.006),
        (1.745, 0.056, 0.064, 0.070, 0.004),
        (1.760, 0.022, 0.025, 0.028, 0.002),
    ]

    body_rings: List[np.ndarray] = []
    body_weights: List[np.ndarray] = []

    for y_n, rx, rz_f, rz_b, z_sh in torso_head_stations:
        y = y_n * s
        ring = np.zeros((n_seg, 3), dtype=np.float64)
        w_ring = np.zeros((n_seg, n_joints), dtype=np.float64)
        w_base = _blend_bone_weights(y, spine_chain)

        for k in range(n_seg):
            st = sin_t[k]
            ct = cos_t[k]
            rz = rz_f if ct >= 0.0 else rz_b
            x = rx * s * st
            z = z_sh * s + rz * s * ct

            # Sculpture faciale paramétrique sur la zone tête (1.57 <= y_n <= 1.715)
            if 1.570 <= y_n <= 1.715 and ct > -0.35:
                nose_profile = np.exp(-((y_n - 1.634) / 0.018) ** 2) * np.exp(-((st) / 0.16) ** 2)
                nose_bridge = np.exp(-((y_n - 1.652) / 0.022) ** 2) * np.exp(-((st) / 0.13) ** 2)
                if ct > 0.4:
                    z += (0.017 * nose_profile + 0.009 * nose_bridge) * s

                eye_dy = (y_n - 1.655) / 0.013
                eye_dx_l = (st - 0.40) / 0.17
                eye_dx_r = (st + 0.40) / 0.17
                if ct > 0.35:
                    orbit_recess = np.exp(-(eye_dy ** 2 + eye_dx_l ** 2)) + np.exp(
                        -(eye_dy ** 2 + eye_dx_r ** 2)
                    )
                    z -= 0.009 * orbit_recess * s

                cheek_dy = (y_n - 1.634) / 0.016
                cheek_l = np.exp(-(cheek_dy ** 2 + ((st - 0.56) / 0.22) ** 2))
                cheek_r = np.exp(-(cheek_dy ** 2 + ((st + 0.56) / 0.22) ** 2))
                if ct > 0.1:
                    x += 0.004 * (cheek_l - cheek_r) * s
                    z += 0.004 * (cheek_l + cheek_r) * s

                if ct > 0.45:
                    lip_u = np.exp(-((y_n - 1.608) / 0.0055) ** 2) * np.exp(-((st) / 0.24) ** 2)
                    lip_l = np.exp(-((y_n - 1.597) / 0.0055) ** 2) * np.exp(-((st) / 0.21) ** 2)
                    z += 0.0055 * (lip_u + lip_l) * s

            # Oreilles latérales stylisées
            if 1.622 <= y_n <= 1.670 and abs(st) > 0.92 and abs(ct) < 0.32:
                ear_env = np.exp(-((y_n - 1.646) / 0.016) ** 2) * np.exp(-((ct + 0.05) / 0.16) ** 2)
                x += np.sign(st) * 0.011 * ear_env * s

            # Galbe des pectoraux sur le torse
            if 1.29 <= y_n <= 1.40 and ct > 0.35:
                pec = np.exp(-((y_n - 1.345) / 0.038) ** 2) * (
                    np.exp(-((st - 0.45) / 0.32) ** 2) + np.exp(-((st + 0.45) / 0.32) ** 2)
                )
                z += 0.012 * pec * s

            ring[k] = np.array([x, y, z])
            w_ring[k] = w_base

        body_rings.append(ring)
        body_weights.append(w_ring)

    builder.add_ring_strip(
        body_rings,
        body_weights,
        mat_idx=MAT_SKIN,
        cap_start=True,
        cap_end=True,
        taubin_iters=taubin_iterations,
    )

    # ==========================================================================
    # 2. YEUX (SCLERE + IRIS), SOURCILS ET COIFFURE STYLISÉE
    # ==========================================================================
    head_idx = bone_to_idx[b("Head")]
    for sign in (1.0, -1.0):
        eye_center = np.array([sign * 0.0305 * s, 1.655 * s, 0.081 * s])
        builder.add_uv_sphere(
            center=eye_center,
            radii=(0.0125 * s, 0.0115 * s, 0.0120 * s),
            bone_idx=head_idx,
            mat_idx=MAT_SCLERA,
            n_lat=10,
            n_lon=16,
        )
        iris_center = eye_center + np.array([sign * 0.0005 * s, 0.0, 0.0072 * s])
        builder.add_uv_sphere(
            center=iris_center,
            radii=(0.0068 * s, 0.0072 * s, 0.0058 * s),
            bone_idx=head_idx,
            mat_idx=MAT_IRIS,
            n_lat=8,
            n_lon=14,
        )

        brow_rings: List[np.ndarray] = []
        brow_weights: List[np.ndarray] = []
        n_bseg = 8
        b_ang = np.linspace(0.0, 2.0 * np.pi, n_bseg, endpoint=False)
        w_brow = np.tile(np.eye(n_joints)[head_idx], (n_bseg, 1))
        for t_b in np.linspace(0.0, 1.0, 5):
            bx = sign * (0.015 + 0.032 * t_b) * s
            by = (1.671 + 0.0045 * np.sin(np.pi * t_b) - 0.002 * t_b) * s
            bz = (0.094 - 0.013 * (t_b ** 1.6)) * s
            r_b = (0.0032 * (0.65 + 0.35 * np.sin(np.pi * t_b))) * s
            r_pt = np.array(
                [[bx, by + r_b * np.sin(a), bz + r_b * np.cos(a)] for a in b_ang],
                dtype=np.float64,
            )
            brow_rings.append(r_pt)
            brow_weights.append(w_brow.copy())
        builder.add_ring_strip(brow_rings, brow_weights, mat_idx=MAT_HAIR, cap_start=True, cap_end=True, taubin_iters=2)

    hair_stations: List[Tuple[float, float, float, float, float, float]] = [
        (1.605, 0.072, -0.025, 0.095, 0.002, 0.0),
        (1.635, 0.081, -0.015, 0.103, 0.003, 0.0),
        (1.665, 0.085, 0.012, 0.107, 0.004, 0.0),
        (1.688, 0.087, 0.096, 0.108, 0.006, 0.014),
        (1.712, 0.088, 0.099, 0.107, 0.007, 0.010),
        (1.738, 0.080, 0.090, 0.097, 0.006, 0.004),
        (1.762, 0.056, 0.062, 0.068, 0.004, 0.0),
        (1.776, 0.020, 0.022, 0.025, 0.002, 0.0),
    ]
    hair_rings: List[np.ndarray] = []
    hair_weights: List[np.ndarray] = []
    w_hair_ring = np.tile(np.eye(n_joints)[head_idx], (n_seg, 1))

    for y_n, rx, rz_f, rz_b, z_sh, bang in hair_stations:
        ring = np.zeros((n_seg, 3), dtype=np.float64)
        for k in range(n_seg):
            st = sin_t[k]
            ct = cos_t[k]
            rz = rz_f if ct >= 0.0 else rz_b
            if abs(ct) < 0.25 and rz_f < 0.02:
                blend_t = (ct + 0.25) / 0.50
                rz = (1.0 - blend_t) * rz_b + blend_t * rz_f

            ridge = 1.0 + 0.028 * np.cos(7.0 * angles[k] + 0.6)
            y_drop = bang * max(0.0, ct) * (0.7 + 0.3 * np.sin(angles[k] + 0.4))
            x = rx * ridge * s * st
            y = (y_n - y_drop) * s
            z = z_sh * s + rz * ridge * s * ct
            ring[k] = np.array([x, y, z])
        hair_rings.append(ring)
        hair_weights.append(w_hair_ring.copy())

    builder.add_ring_strip(
        hair_rings,
        hair_weights,
        mat_idx=MAT_HAIR,
        cap_start=True,
        cap_end=True,
        taubin_iters=4,
    )

    # ==========================================================================
    # 3. VETEMENTS STYLISES : HAUT A MANCHES COURTES (T-SHIRT / VESTE)
    # ==========================================================================
    top_stations: List[Tuple[float, float, float, float, float]] = [
        (0.965, 0.172, 0.114, 0.130, -0.003),
        (1.030, 0.156, 0.108, 0.114, 0.002),
        (1.110, 0.146, 0.104, 0.105, 0.005),
        (1.190, 0.158, 0.114, 0.113, 0.008),
        (1.275, 0.174, 0.128, 0.121, 0.011),
        (1.355, 0.190, 0.138, 0.127, 0.012),
        (1.425, 0.204, 0.130, 0.123, 0.006),
        (1.472, 0.150, 0.095, 0.098, 0.000),
        (1.498, 0.086, 0.076, 0.078, -0.002),
    ]
    top_rings: List[np.ndarray] = []
    top_weights: List[np.ndarray] = []
    for y_n, rx, rz_f, rz_b, z_sh in top_stations:
        y = y_n * s
        ring = np.zeros((n_seg, 3), dtype=np.float64)
        w_base = _blend_bone_weights(y, spine_chain)
        for k in range(n_seg):
            st, ct = sin_t[k], cos_t[k]
            rz = rz_f if ct >= 0.0 else rz_b
            neck_dip = 0.018 * max(0.0, ct) if y_n > 1.48 else 0.0
            ring[k] = np.array([rx * s * st, (y_n - neck_dip) * s, z_sh * s + rz * s * ct])
        top_rings.append(ring)
        top_weights.append(np.tile(w_base, (n_seg, 1)))

    builder.add_ring_strip(top_rings, top_weights, mat_idx=MAT_TOP, cap_start=False, cap_end=False, taubin_iters=4)

    # ==========================================================================
    # 4. MEMBRES SUPERIEURS CONTINUS, MANCHES COURTES, PAUMES & 10 DOIGTS
    # ==========================================================================
    finger_radii = {
        "Thumb": (0.0108, 0.0078),
        "Index": (0.0088, 0.0062),
        "Middle": (0.0094, 0.0065),
        "Ring": (0.0086, 0.0060),
        "Pinky": (0.0076, 0.0052),
    }

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        p_sh = skel.rest_positions[b(f"{side}Shoulder")]
        p_arm = skel.rest_positions[b(f"{side}Arm")]
        p_fore = skel.rest_positions[b(f"{side}ForeArm")]
        p_hand = skel.rest_positions[b(f"{side}Hand")]
        p_mid1 = skel.rest_positions[b(f"{side}HandMiddle1")]

        arm_stations: List[Tuple[np.ndarray, float, float, Dict[str, float]]] = [
            (p_sh + np.array([sign * 0.03 * s, 0.0, 0.0]), 0.068, 0.072, {b("Spine2"): 0.45, b(f"{side}Shoulder"): 0.55}),
            (p_arm, 0.062, 0.064, {b(f"{side}Shoulder"): 0.30, b(f"{side}Arm"): 0.70}),
            (0.65 * p_arm + 0.35 * p_fore, 0.056, 0.058, {b(f"{side}Arm"): 1.0}),
            (0.30 * p_arm + 0.70 * p_fore, 0.049, 0.050, {b(f"{side}Arm"): 0.85, b(f"{side}ForeArm"): 0.15}),
            (p_fore, 0.044, 0.045, {b(f"{side}Arm"): 0.45, b(f"{side}ForeArm"): 0.55}),
            (0.60 * p_fore + 0.40 * p_hand, 0.041, 0.042, {b(f"{side}ForeArm"): 1.0}),
            (0.22 * p_fore + 0.78 * p_hand, 0.031, 0.034, {b(f"{side}ForeArm"): 0.85, b(f"{side}Hand"): 0.15}),
            (p_hand, 0.022, 0.033, {b(f"{side}ForeArm"): 0.30, b(f"{side}Hand"): 0.70}),
        ]
        n_arm_seg = 18
        arm_ang = np.linspace(0.0, 2.0 * np.pi, n_arm_seg, endpoint=False)
        arm_rings: List[np.ndarray] = []
        arm_w_list: List[np.ndarray] = []
        for center_pt, ry_a, rz_a, w_map in arm_stations:
            w_row = np.zeros(n_joints, dtype=np.float64)
            for bn, val in w_map.items():
                w_row[bone_to_idx[bn]] = val
            ring = np.array(
                [
                    [center_pt[0], center_pt[1] + ry_a * s * np.sin(a), center_pt[2] + rz_a * s * np.cos(a)]
                    for a in arm_ang
                ],
                dtype=np.float64,
            )
            arm_rings.append(ring)
            arm_w_list.append(np.tile(w_row, (n_arm_seg, 1)))

        builder.add_ring_strip(arm_rings, arm_w_list, mat_idx=MAT_SKIN, cap_start=True, cap_end=True, taubin_iters=4)

        sleeve_stations: List[Tuple[np.ndarray, float, float, Dict[str, float]]] = [
            (p_sh + np.array([sign * 0.02 * s, 0.005 * s, 0.0]), 0.076, 0.080, {b("Spine2"): 0.50, b(f"{side}Shoulder"): 0.50}),
            (p_arm, 0.072, 0.074, {b(f"{side}Shoulder"): 0.30, b(f"{side}Arm"): 0.70}),
            (0.55 * p_arm + 0.45 * p_fore, 0.065, 0.066, {b(f"{side}Arm"): 1.0}),
        ]
        sl_rings: List[np.ndarray] = []
        sl_weights: List[np.ndarray] = []
        for center_pt, ry_s, rz_s, w_map in sleeve_stations:
            w_row = np.zeros(n_joints, dtype=np.float64)
            for bn, val in w_map.items():
                w_row[bone_to_idx[bn]] = val
            ring = np.array(
                [
                    [center_pt[0], center_pt[1] + ry_s * s * np.sin(a), center_pt[2] + rz_s * s * np.cos(a)]
                    for a in arm_ang
                ],
                dtype=np.float64,
            )
            sl_rings.append(ring)
            sl_weights.append(np.tile(w_row, (n_arm_seg, 1)))
        builder.add_ring_strip(sl_rings, sl_weights, mat_idx=MAT_TOP, cap_start=False, cap_end=False, taubin_iters=3)

        hand_idx = bone_to_idx[b(f"{side}Hand")]
        w_hand_ring = np.tile(np.eye(n_joints)[hand_idx], (n_arm_seg, 1))
        palm_stations = [
            (p_hand, 0.019, 0.034, 0.002),
            (0.55 * p_hand + 0.45 * p_mid1, 0.017, 0.043, 0.004),
            (p_mid1, 0.013, 0.044, 0.002),
        ]
        palm_rings: List[np.ndarray] = []
        palm_weights: List[np.ndarray] = []
        for c_pt, ry_p, rz_p, z_off in palm_stations:
            ring = np.array(
                [
                    [c_pt[0], c_pt[1] + ry_p * s * np.sin(a), c_pt[2] + z_off * s + rz_p * s * np.cos(a)]
                    for a in arm_ang
                ],
                dtype=np.float64,
            )
            palm_rings.append(ring)
            palm_weights.append(w_hand_ring.copy())
        builder.add_ring_strip(palm_rings, palm_weights, mat_idx=MAT_SKIN, cap_start=True, cap_end=True, taubin_iters=3)

        n_fseg = 10
        f_ang = np.linspace(0.0, 2.0 * np.pi, n_fseg, endpoint=False)
        for f_name, (r_base, r_tip) in finger_radii.items():
            j1 = b(f"{side}Hand{f_name}1")
            j2 = b(f"{side}Hand{f_name}2")
            j3 = b(f"{side}Hand{f_name}3")
            j4 = b(f"{side}Hand{f_name}4")

            pts_f = [
                skel.rest_positions[j1],
                0.5 * (skel.rest_positions[j1] + skel.rest_positions[j2]),
                skel.rest_positions[j2],
                0.5 * (skel.rest_positions[j2] + skel.rest_positions[j3]),
                skel.rest_positions[j3],
                0.5 * (skel.rest_positions[j3] + skel.rest_positions[j4]),
                skel.rest_positions[j4],
            ]
            w_defs = [
                {b(f"{side}Hand"): 0.35, j1: 0.65},
                {j1: 1.0},
                {j1: 0.50, j2: 0.50},
                {j2: 1.0},
                {j2: 0.50, j3: 0.50},
                {j3: 1.0},
                {j3: 1.0},
            ]
            f_dir = pts_f[-1] - pts_f[0]
            f_dir /= max(float(np.linalg.norm(f_dir)), 1e-8)
            u_lat_f = np.cross(np.array([0.0, 1.0, 0.0]), f_dir)
            u_lat_f /= max(float(np.linalg.norm(u_lat_f)), 1e-8)
            u_up_f = np.cross(f_dir, u_lat_f)

            f_rings: List[np.ndarray] = []
            f_weights: List[np.ndarray] = []
            for st_idx, (pt_c, w_map) in enumerate(zip(pts_f, w_defs)):
                t_f = st_idx / (len(pts_f) - 1)
                rad = ((1.0 - t_f) * r_base + t_f * r_tip) * s
                if st_idx == len(pts_f) - 1:
                    rad *= 0.65
                w_row = np.zeros(n_joints, dtype=np.float64)
                for bn, val in w_map.items():
                    w_row[bone_to_idx[bn]] = val
                ring = np.array(
                    [
                        pt_c + rad * (np.cos(a) * u_lat_f + 0.92 * np.sin(a) * u_up_f)
                        for a in f_ang
                    ],
                    dtype=np.float64,
                )
                f_rings.append(ring)
                f_weights.append(np.tile(w_row, (n_fseg, 1)))

            builder.add_ring_strip(f_rings, f_weights, mat_idx=MAT_SKIN, cap_start=True, cap_end=True, taubin_iters=2)

    # ==========================================================================
    # 5. PANTALON CONTINU & BASKETS STYLISÉES (AVEC SEMELLES AU SOL Y = 0)
    # ==========================================================================
    n_lseg = 20
    l_ang = np.linspace(0.0, 2.0 * np.pi, n_lseg, endpoint=False)

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        p_up = skel.rest_positions[b(f"{side}UpLeg")]
        p_leg = skel.rest_positions[b(f"{side}Leg")]
        p_foot = skel.rest_positions[b(f"{side}Foot")]

        leg_stations: List[Tuple[np.ndarray, float, float, float, Dict[str, float]]] = [
            (p_up + np.array([-sign * 0.015 * s, 0.055 * s, 0.0]), 0.098, 0.112, 0.118, {b("Hips"): 0.60, b(f"{side}UpLeg"): 0.40}),
            (p_up, 0.092, 0.098, 0.105, {b("Hips"): 0.25, b(f"{side}UpLeg"): 0.75}),
            (0.65 * p_up + 0.35 * p_leg, 0.082, 0.086, 0.088, {b(f"{side}UpLeg"): 1.0}),
            (0.30 * p_up + 0.70 * p_leg, 0.068, 0.072, 0.072, {b(f"{side}UpLeg"): 0.85, b(f"{side}Leg"): 0.15}),
            (p_leg, 0.061, 0.065, 0.063, {b(f"{side}UpLeg"): 0.45, b(f"{side}Leg"): 0.55}),
            (0.68 * p_leg + 0.32 * p_foot, 0.063, 0.064, 0.068, {b(f"{side}Leg"): 1.0}),
            (0.28 * p_leg + 0.72 * p_foot, 0.051, 0.052, 0.052, {b(f"{side}Leg"): 0.90, b(f"{side}Foot"): 0.10}),
            (p_foot + np.array([0.0, 0.025 * s, 0.005 * s]), 0.048, 0.052, 0.050, {b(f"{side}Leg"): 0.55, b(f"{side}Foot"): 0.45}),
        ]
        pant_rings: List[np.ndarray] = []
        pant_weights: List[np.ndarray] = []
        for c_pt, rx_l, rz_lf, rz_lb, w_map in leg_stations:
            w_row = np.zeros(n_joints, dtype=np.float64)
            for bn, val in w_map.items():
                w_row[bone_to_idx[bn]] = val
            ring = np.zeros((n_lseg, 3), dtype=np.float64)
            for k in range(n_lseg):
                sl, cl = np.sin(l_ang[k]), np.cos(l_ang[k])
                rz = rz_lf if cl >= 0.0 else rz_lb
                ring[k] = np.array([c_pt[0] + rx_l * s * sl, c_pt[1], c_pt[2] + rz * s * cl])
            pant_rings.append(ring)
            pant_weights.append(np.tile(w_row, (n_lseg, 1)))

        builder.add_ring_strip(pant_rings, pant_weights, mat_idx=MAT_PANTS, cap_start=True, cap_end=False, taubin_iters=4)

        x_f = p_foot[0]
        shoe_slices: List[Tuple[float, float, float, float, Dict[str, float]]] = [
            (-0.062 * s, 0.036 * s, 0.018 * s, 0.092 * s, {b(f"{side}Foot"): 1.0}),
            (-0.022 * s, 0.043 * s, 0.018 * s, 0.098 * s, {b(f"{side}Foot"): 0.90, b(f"{side}Leg"): 0.10}),
            (0.035 * s, 0.046 * s, 0.018 * s, 0.072 * s, {b(f"{side}Foot"): 0.85, b(f"{side}ToeBase"): 0.15}),
            (0.108 * s, 0.049 * s, 0.018 * s, 0.052 * s, {b(f"{side}Foot"): 0.30, b(f"{side}ToeBase"): 0.70}),
            (0.165 * s, 0.043 * s, 0.019 * s, 0.040 * s, {b(f"{side}ToeBase"): 1.0}),
            (0.195 * s, 0.025 * s, 0.021 * s, 0.032 * s, {b(f"{side}ToeBase"): 1.0}),
        ]
        shoe_rings: List[np.ndarray] = []
        shoe_weights: List[np.ndarray] = []
        sole_rings: List[np.ndarray] = []

        for z_p, hw, y_bot, y_top, w_map in shoe_slices:
            w_row = np.zeros(n_joints, dtype=np.float64)
            for bn, val in w_map.items():
                w_row[bone_to_idx[bn]] = val
            w_tile = np.tile(w_row, (n_lseg, 1))

            yc = 0.5 * (y_bot + y_top)
            hy = 0.5 * (y_top - y_bot)
            ring_u = np.zeros((n_lseg, 3), dtype=np.float64)
            ring_s = np.zeros((n_lseg, 3), dtype=np.float64)

            yc_s = 0.5 * y_bot
            hy_s = 0.5 * y_bot
            for k in range(n_lseg):
                sl, cl = np.sin(l_ang[k]), np.cos(l_ang[k])
                y_u = yc + hy * cl if cl >= 0.0 else yc + hy * (0.85 * cl)
                ring_u[k] = np.array([x_f + hw * sl, y_u, z_p])
                ring_s[k] = np.array([x_f + (hw * 1.04) * sl, yc_s + hy_s * cl, z_p])

            shoe_rings.append(ring_u)
            shoe_weights.append(w_tile)
            sole_rings.append(ring_s)

        builder.add_ring_strip(shoe_rings, shoe_weights, mat_idx=MAT_SHOE, cap_start=True, cap_end=True, taubin_iters=3)
        builder.add_ring_strip(sole_rings, shoe_weights, mat_idx=MAT_SOLE, cap_start=True, cap_end=True, taubin_iters=2)

    verts_arr = np.array(builder.verts, dtype=np.float64)
    faces_arr = np.array(builder.faces, dtype=np.int64)
    weights_arr = np.array(builder.weights, dtype=np.float64)
    face_mats_arr = np.array(builder.face_mats, dtype=np.int64)

    return ProceduralMixamoCharacter(
        name=name,
        vertices=verts_arr,
        faces=faces_arr,
        skinning_weights=weights_arr,
        skeleton=skel,
        face_materials=face_mats_arr,
        materials=list(DEFAULT_CHARACTER_MATERIALS),
    )


if __name__ == "__main__":
    os.makedirs("generated_mixamo", exist_ok=True)

    # 1. Générer le personnage humain 3D stylisé statique (sans animation, en T-pose)
    character = build_procedural_mixamo_character(
        name="MixamoStylizedHuman65_Static",
        height_m=1.76,
        use_mixamo_prefix=True,
    )

    # 2. Exporter en glTF 2.0 binaire (.glb) multi-matériaux SANS piste d'animation
    #    (armature 65 os + bind poses + poids de skinning conservés pour rig/animation future)
    glb_out = character.export_glb(
        "generated_mixamo/MixamoStylizedHuman65_Static.glb",
        include_skin=True,
    )

    print("=== Personnage 3D Stylisé Mixamo (65 os) — Sortie GLB Exclusive ===")
    print(f"Nom du modèle     : {character.name}")
    print(f"Nombre d'os       : {len(character.skeleton.ordered_bones)} (standard Mixamo complet)")
    print(f"Maillage généré   : {len(character.vertices)} sommets | {len(character.faces)} triangles")
    print(f"Matériaux PBR     : {[m.name for m in character.materials]}")
    print(f"Animations        : Aucune (pose de repos statique T-pose)")
    print(f"Export glTF (.glb): {glb_out} ({os.path.getsize(glb_out) / 1024.0:.1f} Ko)")