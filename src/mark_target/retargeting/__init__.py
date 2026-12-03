"""
Module retargeting
==========================
Export du moteur de résolution, de l'état temporel, des contraintes et de la cinématique.
"""
from mark_target.retargeting.solver import MarkerRetargetSolver
from mark_target.retargeting.temporal_state import (
    TemporalRetargetState,
    align_quaternion_hemisphere,
    quaternion_log_map,
    quaternion_exp_map,
)
from mark_target.retargeting.kinematics import (
    topological_bone_order,
    world_deltas_to_local_bind_pose,
    forward_kinematics_from_local,
    global_to_local_hierarchy,
    local_to_global_hierarchy,
    apply_euler_correction_to_root,
)
from mark_target.retargeting.smoothing import (
    quat_slerp,
    quat_squad,
    compute_squad_control_point,
    de_casteljau_bezier_3d,
    smooth_quaternion_trajectory,
    smooth_translation_trajectory,
)
from mark_target.retargeting.constraints import (
    JointConeLimit,
    DEFAULT_HUMANOID_LIMITS,
    clamp_quaternion_swing_twist,
    apply_anatomical_constraints,
)
from mark_target.retargeting.foot_lock import (
    FootLockStats,
    solve_two_bone_ik_analytic,
    apply_foot_plant_lock,
)
from mark_target.retargeting.pipeline import (
    Retargeter,
    RetargetConfig,
    RetargetReport,
    infer_asset_format,
)

__all__ = [
    "MarkerRetargetSolver",
    "TemporalRetargetState",
    "align_quaternion_hemisphere",
    "quaternion_log_map",
    "quaternion_exp_map",
    "topological_bone_order",
    "world_deltas_to_local_bind_pose",
    "forward_kinematics_from_local",
    "global_to_local_hierarchy",
    "local_to_global_hierarchy",
    "apply_euler_correction_to_root",
    "quat_slerp",
    "quat_squad",
    "compute_squad_control_point",
    "de_casteljau_bezier_3d",
    "smooth_quaternion_trajectory",
    "smooth_translation_trajectory",
    "JointConeLimit",
    "DEFAULT_HUMANOID_LIMITS",
    "clamp_quaternion_swing_twist",
    "apply_anatomical_constraints",
    "FootLockStats",
    "solve_two_bone_ik_analytic",
    "apply_foot_plant_lock",
    "Retargeter",
    "RetargetConfig",
    "RetargetReport",
    "infer_asset_format",
]
