"""Module core
===========
Export des briques de géométrie et Kabsch / Umeyama.
"""

from mark_target.core.geometry import (
    quat_normalize,
    quat_identity,
    quat_inv,
    quat_conjugate,
    quat_mul,
    rotate_vector,
    quat_from_two_vectors,
    matrix_to_quaternion,
    quaternion_to_matrix,
    quat_angle,
    project_to_so3,
    quat_from_axis_angle,
    quat_to_axis_angle,
    swing_twist_decompose,
    orthonormal_frame_from_vectors,
)
from mark_target.core.kabsch import (
    kabsch_rotation,
    weighted_kabsch_rotation,
    kabsch_umeyama_rotation,
    weighted_kabsch_umeyama_rotation,
    wahba_origin_rotation,
)

__all__ = [
    "quat_normalize",
    "quat_identity",
    "quat_inv",
    "quat_conjugate",
    "quat_mul",
    "rotate_vector",
    "quat_from_two_vectors",
    "matrix_to_quaternion",
    "quaternion_to_matrix",
    "quat_angle",
    "project_to_so3",
    "quat_from_axis_angle",
    "quat_to_axis_angle",
    "swing_twist_decompose",
    "orthonormal_frame_from_vectors",
    "kabsch_rotation",
    "weighted_kabsch_rotation",
    "kabsch_umeyama_rotation",
    "weighted_kabsch_umeyama_rotation",
    "wahba_origin_rotation",
]
