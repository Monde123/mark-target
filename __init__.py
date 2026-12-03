"""
Module mark_target
==================
Moteur universel de retargeting cinématique 3D par marqueurs de surface et cages rigides.
Indépendant du rig source, de sa structure de rotation locale et du modèle cible.
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import (
    quat_normalize,
    quat_identity,
    quat_inv,
    quat_mul,
    rotate_vector,
    quat_from_two_vectors,
    matrix_to_quaternion,
    quaternion_to_matrix,
    swing_twist_decompose,
    kabsch_rotation,
    weighted_kabsch_rotation,
    kabsch_umeyama_rotation,
    weighted_kabsch_umeyama_rotation,
)
from markers import (
    segment_submesh_by_mask,
    build_bone_submeshes,
    farthest_point_sampling,
    sample_multi_markers_for_bone,
    extract_markers_positions,
    compute_marker_stability_weights,
    VirtualBoneCageGenerator,
    MarkerObserver,
)
from retargeting import (
    MarkerRetargetSolver,
    Retargeter,
    RetargetConfig,
    RetargetReport,
    apply_foot_plant_lock,
    clamp_quaternion_swing_twist,
    world_deltas_to_local_bind_pose,
    forward_kinematics_from_local,
    global_to_local_hierarchy,
    local_to_global_hierarchy,
    apply_euler_correction_to_root,
)
from mappings import MappingRegistry
from adapters import (
    SourceAdapter,
    TargetAdapter,
    TargetSkeleton,
    MarkerFrameSequence,
)
from benchmark.quality_evaluator import RetargetQualityEvaluator, QualityScorecard

__version__ = "2.0.0"

__all__ = [
    "quat_normalize",
    "quat_identity",
    "quat_inv",
    "quat_mul",
    "rotate_vector",
    "quat_from_two_vectors",
    "matrix_to_quaternion",
    "quaternion_to_matrix",
    "swing_twist_decompose",
    "kabsch_rotation",
    "weighted_kabsch_rotation",
    "kabsch_umeyama_rotation",
    "weighted_kabsch_umeyama_rotation",
    "segment_submesh_by_mask",
    "build_bone_submeshes",
    "farthest_point_sampling",
    "sample_multi_markers_for_bone",
    "extract_markers_positions",
    "compute_marker_stability_weights",
    "VirtualBoneCageGenerator",
    "MarkerObserver",
    "MarkerRetargetSolver",
    "Retargeter",
    "RetargetConfig",
    "RetargetReport",
    "apply_foot_plant_lock",
    "clamp_quaternion_swing_twist",
    "world_deltas_to_local_bind_pose",
    "forward_kinematics_from_local",
    "global_to_local_hierarchy",
    "local_to_global_hierarchy",
    "apply_euler_correction_to_root",
    "MappingRegistry",
    "SourceAdapter",
    "TargetAdapter",
    "TargetSkeleton",
    "MarkerFrameSequence",
    "RetargetQualityEvaluator",
    "QualityScorecard",
]
