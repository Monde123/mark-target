"""Module markers
======================
Sous-package de placement, sélection, filtrage RANSAC et suivi des marqueurs 3D.
"""

from mark_target.markers.surface_sampling import (
    segment_submesh_by_mask,
    build_bone_submeshes,
    farthest_point_sampling,
    sample_multi_markers_for_bone,
)
from mark_target.markers.tracker import (
    extract_markers_positions,
    compute_marker_stability_weights,
)
from mark_target.markers.ransac_filter import (
    ransac_kabsch_alignment,
    compute_green_lagrange_strain,
)
from mark_target.markers.virtual_cage import VirtualBoneCageGenerator
from mark_target.markers.observer import MarkerObserver

__all__ = [
    "segment_submesh_by_mask",
    "build_bone_submeshes",
    "farthest_point_sampling",
    "sample_multi_markers_for_bone",
    "extract_markers_positions",
    "compute_marker_stability_weights",
    "ransac_kabsch_alignment",
    "compute_green_lagrange_strain",
    "VirtualBoneCageGenerator",
    "MarkerObserver",
]
