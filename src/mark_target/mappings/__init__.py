"""
Module mappings
=======================
Exports des structures et registres de mappings, de l'ossature tampon et de l'auto-mapper.
"""
from mark_target.mappings.standard_humanoid import (
    STANDARD_HUMANOID_BONES,
    STANDARD_HUMANOID_PARENTS,
    MIXAMO_TO_STANDARD,
    STANDARD_TO_MIXAMO,
    VRM_TO_STANDARD,
    STANDARD_TO_VRM,
)
from mark_target.mappings.registry import MappingRegistry
from mark_target.mappings.buffer_armature import CanonicalBufferArmature
from mark_target.mappings.auto_mapper import AutoBoneIdentifier, BufferRigMapper
from mark_target.mappings.part_mapper import (
    BODY_PARTS_SPEC,
    BONE_TO_PART,
    load_part_mapping,
    structure_flat_mapping,
    generate_template_from_bones,
    inspect_coverage,
    extract_bones_from_asset,
    dump_template_for_asset,
)

__all__ = [
    "STANDARD_HUMANOID_BONES",
    "STANDARD_HUMANOID_PARENTS",
    "MIXAMO_TO_STANDARD",
    "STANDARD_TO_MIXAMO",
    "VRM_TO_STANDARD",
    "STANDARD_TO_VRM",
    "MappingRegistry",
    "CanonicalBufferArmature",
    "AutoBoneIdentifier",
    "BufferRigMapper",
    "BODY_PARTS_SPEC",
    "BONE_TO_PART",
    "load_part_mapping",
    "structure_flat_mapping",
    "generate_template_from_bones",
    "inspect_coverage",
    "extract_bones_from_asset",
    "dump_template_for_asset",
]
