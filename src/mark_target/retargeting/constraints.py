"""Module retargeting.constraints
================================
Projection biomécanique sur cône elliptique et bornes Swing-Twist en forme fermée.

Principe algébrique :
Pour chaque articulation résolue, on exprime la rotation relative anatomique Δq dans un
repère anatomique canonique local [e_bone, e_flex, e_norm], indépendant des axes arbitraires
du rig (Mixamo/UE5/Rigify/BVH) :
1. Décomposition exacte Swing-Twist : Δq = q_swing * q_twist autour de l'axe de l'os e_bone.
2. Projection du Swing sur un cône elliptique convexe (ou intervalle unilatéral pour charnières
   comme le coude et le genou afin d'interdire toute hyperextension).
3. Clamping scalaire du Twist dans [twist_min, twist_max].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

from mark_target.core.geometry import (
    quat_identity,
    quat_normalize,
    quat_mul,
    quat_inv,
    quat_from_axis_angle,
    quat_to_axis_angle,
    swing_twist_decompose,
    matrix_to_quaternion,
    orthonormal_frame_from_vectors,
)


@dataclass(frozen=True)
class JointConeLimit:
    """Limites biomécaniques d'une articulation exprimées dans son repère anatomique local."""

    swing_flex_min_deg: float = -180.0
    swing_flex_max_deg: float = 180.0
    swing_lat_deg: float = 180.0
    twist_min_deg: float = -180.0
    twist_max_deg: float = 180.0


# Préréglages anatomiques conservateurs (respectant les amplitudes humaines sans brider les danses)
DEFAULT_HUMANOID_LIMITS: Dict[str, JointConeLimit] = {
    "Spine": JointConeLimit(-45.0, 65.0, 45.0, -45.0, 45.0),
    "Spine1": JointConeLimit(-45.0, 65.0, 45.0, -45.0, 45.0),
    "Spine2": JointConeLimit(-45.0, 65.0, 45.0, -45.0, 45.0),
    "Neck": JointConeLimit(-60.0, 65.0, 55.0, -75.0, 75.0),
    "Head": JointConeLimit(-65.0, 65.0, 55.0, -85.0, 85.0),
    "LeftShoulder": JointConeLimit(-45.0, 45.0, 45.0, -35.0, 35.0),
    "RightShoulder": JointConeLimit(-45.0, 45.0, 45.0, -35.0, 35.0),
    "LeftArm": JointConeLimit(-165.0, 165.0, 165.0, -110.0, 110.0),
    "RightArm": JointConeLimit(-165.0, 165.0, 165.0, -110.0, 110.0),
    # Coude : flexion anatomique dans un cône asymétrique, sans hyperextension inverse sévère
    "LeftForeArm": JointConeLimit(-15.0, 160.0, 35.0, -110.0, 110.0),
    "RightForeArm": JointConeLimit(-15.0, 160.0, 35.0, -110.0, 110.0),
    "LeftHand": JointConeLimit(-95.0, 95.0, 70.0, -70.0, 70.0),
    "RightHand": JointConeLimit(-95.0, 95.0, 70.0, -70.0, 70.0),
    "LeftUpLeg": JointConeLimit(-140.0, 140.0, 110.0, -75.0, 75.0),
    "RightUpLeg": JointConeLimit(-140.0, 140.0, 110.0, -75.0, 75.0),
    # Genou : charnière protégeant contre le retournement vers l'avant
    "LeftLeg": JointConeLimit(-12.0, 160.0, 25.0, -35.0, 35.0),
    "RightLeg": JointConeLimit(-12.0, 160.0, 25.0, -35.0, 35.0),
    "LeftFoot": JointConeLimit(-75.0, 80.0, 45.0, -45.0, 45.0),
    "RightFoot": JointConeLimit(-75.0, 80.0, 45.0, -45.0, 45.0),
}


def clamp_quaternion_swing_twist(
    q_delta: np.ndarray,
    bone_axis: np.ndarray,
    flex_axis: np.ndarray,
    limit: JointConeLimit,
) -> np.ndarray:
    """
    Projette une rotation relative q_delta sur le cône biomécanique défini par `limit`.
    - `bone_axis` : axe longitudinal de l'os (vecteur twist).
    - `flex_axis` : axe principal de flexion anatomique (ex: direction avant pour genou/coude).
    """
    frame = orthonormal_frame_from_vectors(bone_axis, flex_axis)
    e_bone = frame[:, 0]
    e_flex = frame[:, 1]
    e_orth = frame[:, 2]

    q_swing, q_twist = swing_twist_decompose(q_delta, e_bone)

    # 1. Clamping du Twist (angle signé autour de e_bone)
    t_axis, t_angle = quat_to_axis_angle(q_twist)
    signed_twist = t_angle if float(np.dot(t_axis, e_bone)) >= 0.0 else -t_angle
    twist_min = np.radians(limit.twist_min_deg)
    twist_max = np.radians(limit.twist_max_deg)
    clamped_twist = float(np.clip(signed_twist, twist_min, twist_max))
    q_twist_clamped = quat_from_axis_angle(e_bone, clamped_twist)

    # 2. Projection du Swing sur le cône elliptique asymétrique dans le plan (e_flex, e_orth)
    s_axis, s_angle = quat_to_axis_angle(q_swing)
    if s_angle < 1e-8:
        return quat_normalize(quat_mul(q_swing, q_twist_clamped))

    # Composantes du vecteur rotation (en radians) projetées sur les axes orthogonaux à l'os
    rot_vec = s_axis * s_angle
    comp_flex = float(np.dot(rot_vec, e_flex))
    comp_orth = float(np.dot(rot_vec, e_orth))

    max_flex = np.radians(limit.swing_flex_max_deg if comp_flex >= 0.0 else abs(limit.swing_flex_min_deg))
    max_orth = np.radians(limit.swing_lat_deg)

    max_flex = max(max_flex, 1e-6)
    max_orth = max(max_orth, 1e-6)

    ellipse_norm = float(np.hypot(comp_flex / max_flex, comp_orth / max_orth))
    if ellipse_norm > 1.0:
        comp_flex /= ellipse_norm
        comp_orth /= ellipse_norm
        clamped_rot_vec = comp_flex * e_flex + comp_orth * e_orth
        clamped_angle = float(np.linalg.norm(clamped_rot_vec))
        q_swing_clamped = quat_from_axis_angle(clamped_rot_vec, clamped_angle)
    else:
        q_swing_clamped = q_swing

    return quat_normalize(quat_mul(q_swing_clamped, q_twist_clamped))


def build_anatomical_flex_axes(
    std_bone: str,
    u_up: np.ndarray,
    u_lat: np.ndarray,
    u_fwd: np.ndarray,
    rest_bone_axis: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Retourne (bone_axis, flex_axis) canoniques pour l'articulation standard `std_bone`
    dans le repère du monde cible défini par (u_up, u_lat, u_fwd).
    Convention : une rotation d'angle POSITIF autour de `flex_axis` correspond à la
    flexion anatomique naturelle (coude vers l'avant +u_fwd, genou vers l'arrière -u_fwd).
    """
    if "Leg" in std_bone and "UpLeg" not in std_bone:
        bone_ax = rest_bone_axis if rest_bone_axis is not None else -u_up
        flex_ax = np.cross(bone_ax, -u_fwd)
        n = float(np.linalg.norm(flex_ax))
        return bone_ax, (flex_ax / n if n > 1e-8 else u_lat)
    if "ForeArm" in std_bone:
        sign = 1.0 if std_bone.startswith("Left") else -1.0
        bone_ax = rest_bone_axis if rest_bone_axis is not None else sign * u_lat
        flex_ax = np.cross(bone_ax, u_fwd)
        n = float(np.linalg.norm(flex_ax))
        return bone_ax, (flex_ax / n if n > 1e-8 else -sign * u_up)
    if "Foot" in std_bone:
        bone_ax = rest_bone_axis if rest_bone_axis is not None else u_fwd
        return bone_ax, u_lat
    if "Arm" in std_bone:
        sign = 1.0 if std_bone.startswith("Left") else -1.0
        bone_ax = rest_bone_axis if rest_bone_axis is not None else sign * u_lat
        return bone_ax, u_fwd
    bone_ax = rest_bone_axis if rest_bone_axis is not None else u_up
    return bone_ax, u_lat


def apply_anatomical_constraints(
    delta_world_rotations: Dict[str, np.ndarray],
    parents: Dict[str, Optional[str]],
    bone_to_standard: Dict[str, str],
    rest_bone_axes: Dict[str, np.ndarray],
    rig_axes: Tuple[np.ndarray, np.ndarray, np.ndarray],
    limits: Optional[Dict[str, JointConeLimit]] = None,
) -> Dict[str, np.ndarray]:
    """
    Applique en passe hiérarchique top-down les limites biomécaniques aux deltas locaux
    relatifs à chaque parent, sans altérer l'orientation de la racine.
    """
    active_limits = limits if limits is not None else DEFAULT_HUMANOID_LIMITS
    u_up, u_lat, u_fwd = rig_axes

    # Tri topologique parent -> enfant
    children: Dict[str, list] = {b: [] for b in parents}
    roots = []
    for b, p in parents.items():
        if p is not None and p in children:
            children[p].append(b)
        else:
            roots.append(b)

    order = []
    queue = list(roots)
    seen = set()
    while queue:
        b = queue.pop(0)
        if b in seen:
            continue
        seen.add(b)
        order.append(b)
        queue.extend(children.get(b, []))
    for b in parents:
        if b not in seen:
            order.append(b)

    constrained: Dict[str, np.ndarray] = {}
    for b in order:
        q_w = quat_normalize(delta_world_rotations.get(b, quat_identity()))
        parent = parents.get(b)
        if parent is None or parent not in constrained:
            constrained[b] = q_w
            continue

        q_p_orig = quat_normalize(delta_world_rotations.get(parent, quat_identity()))
        q_p_new = constrained[parent]
        q_rel = quat_normalize(quat_mul(quat_inv(q_p_orig), q_w))

        std_name = bone_to_standard.get(b)
        limit = active_limits.get(std_name) if std_name else None
        if limit is not None:
            bone_ax = rest_bone_axes.get(b)
            if bone_ax is not None and float(np.linalg.norm(bone_ax)) > 1e-6:
                bone_ax_norm = bone_ax / float(np.linalg.norm(bone_ax))
                _, flex_ax = build_anatomical_flex_axes(
                    std_name, u_up, u_lat, u_fwd, rest_bone_axis=bone_ax_norm
                )
                q_rel = clamp_quaternion_swing_twist(q_rel, bone_ax_norm, flex_ax, limit)

        constrained[b] = quat_normalize(quat_mul(q_p_new, q_rel))

    return constrained
