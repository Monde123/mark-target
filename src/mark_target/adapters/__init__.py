"""Module adapters
=======================
Exports des adaptateurs de formats d'entrée et de sortie.
Supporte le chargement paresseux (lazy-loading) pour fonctionner même sans pygltflib.
"""

from mark_target.adapters.base import (
    SourceAdapter,
    TargetAdapter,
    TargetSkeleton,
    MarkerFrameSequence,
)
from mark_target.adapters.bvh_adapter import BVHAdapter
from mark_target.adapters.bvh_parse import BvhClip, BvhParseError, format_report, parse_bvh, write_bvh

try:
    from mark_target.adapters.gltf_mixamo_adapter import GLTFMixamoAdapter
except ImportError:
    GLTFMixamoAdapter = None

try:
    from mark_target.adapters.vrm_adapter import VRMAdapter
except ImportError:
    VRMAdapter = None

try:
    from mark_target.adapters.hybrik_pk_adapter import HybrIKPKAdapter
except ImportError:
    HybrIKPKAdapter = None

__all__ = [
    "SourceAdapter",
    "TargetAdapter",
    "TargetSkeleton",
    "MarkerFrameSequence",
    "BVHAdapter",
    "BvhClip",
    "BvhParseError",
    "parse_bvh",
    "write_bvh",
    "format_report",
    "GLTFMixamoAdapter",
    "VRMAdapter",
    "HybrIKPKAdapter",
]
