"""Tests unitaires pour le module mappings.part_mapper et les profils JSON.
========================================================================
Vérifie la spécification anatomique en 8 parties, le chargement/sérialisation,
l'inspection de couverture et l'intégration dans BufferRigMapper et MappingRegistry.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from mark_target.mappings.standard_humanoid import STANDARD_HUMANOID_BONES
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
from mark_target.mappings.registry import MappingRegistry
from mark_target.mappings.auto_mapper import BufferRigMapper


class TestPartMapper(unittest.TestCase):
    """Suite de validation du mapping par parties anatomiques."""

    def test_body_parts_spec_completeness(self):
        """Vérifie que les 8 parties couvrent exactement et sans doublon les 55 os standards."""
        all_part_bones = []
        for part_name, bones in BODY_PARTS_SPEC.items():
            self.assertGreater(len(bones), 0, f"La partie {part_name} est vide")
            all_part_bones.extend(bones)

        self.assertEqual(len(all_part_bones), 55, "Il doit y avoir exactement 55 os dans la spécification")
        self.assertEqual(len(set(all_part_bones)), 55, "Aucun doublon ne doit exister dans les parties")
        self.assertEqual(set(all_part_bones), set(STANDARD_HUMANOID_BONES), "L'ensemble doit égaler STANDARD_HUMANOID_BONES")
        self.assertEqual(len(BONE_TO_PART), 55)

    def test_structure_and_load_part_mapping(self):
        """Vérifie la sérialisation en JSON structuré et son rechargement conforme."""
        flat_dict = {
            "Pelvis_Mesh": "Hips",
            "Spine_Mesh": "Spine",
            "Clavicle_L": "LeftShoulder",
            "UpperArm_L": "LeftArm",
            "LowerArm_L": "LeftForeArm",
            "Hand_L": "LeftHand",
            "Thigh_L": "LeftUpLeg",
            "Calf_L": "LeftLeg",
            "Foot_L": "LeftFoot",
        }
        structured = structure_flat_mapping(flat_dict, model_name="test_rig", unmapped_bones=["Prop_Gun", "Cloth_Cape"])

        self.assertIn("parts", structured)
        self.assertIn("torso", structured["parts"])
        self.assertEqual(structured["parts"]["torso"]["Hips"], "Pelvis_Mesh")
        self.assertEqual(structured["parts"]["left_arm"]["LeftArm"], "UpperArm_L")
        self.assertIsNone(structured["parts"]["torso"]["Spine2"])
        self.assertEqual(structured["unmapped_bones"], ["Prop_Gun", "Cloth_Cape"])

        # Test de rechargement depuis un fichier JSON
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(structured, f)
            temp_path = f.name

        try:
            loaded_map = load_part_mapping(temp_path)
            self.assertEqual(loaded_map["Pelvis_Mesh"], "Hips")
            self.assertEqual(loaded_map["UpperArm_L"], "LeftArm")
            self.assertEqual(len(loaded_map), len(flat_dict))
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_load_part_mapping_backward_compatibility(self):
        """Vérifie le chargement de fichiers JSON au format plat hérité."""
        legacy_flat = {
            "_description": "Mapping ancien",
            "mixamorig:Hips": "Hips",
            "mixamorig:Spine": "Spine",
            "mixamorig:LeftArm": "LeftArm",
        }
        loaded = load_part_mapping(legacy_flat)
        self.assertEqual(loaded["mixamorig:Hips"], "Hips")
        self.assertEqual(loaded["mixamorig:LeftArm"], "LeftArm")

    def test_generate_template_from_bones(self):
        """Vérifie la génération automatique d'un template avec os reconnus et orphelins."""
        bones = [
            "mixamorig:Hips",
            "mixamorig:Spine",
            "mixamorig:LeftArm",
            "mixamorig:RightArm",
            "weapon_sword",
            "skirt_cloth_01",
        ]
        template = generate_template_from_bones(bones, model_name="mixamo_sword")
        self.assertEqual(template["parts"]["torso"]["Hips"], "mixamorig:Hips")
        self.assertEqual(template["parts"]["left_arm"]["LeftArm"], "mixamorig:LeftArm")
        self.assertIn("weapon_sword", template["unmapped_bones"])
        self.assertIn("skirt_cloth_01", template["unmapped_bones"])

    def test_inspect_coverage(self):
        """Vérifie le calcul correct du diagnostic de couverture par parties anatomiques."""
        mixamo_bones = [
            "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
            "mixamorig:Neck", "mixamorig:Head",
            "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
            "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
            "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
            "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase",
        ]
        report = inspect_coverage(mixamo_bones)
        self.assertEqual(report["parts"]["torso"]["status"], "OK")
        self.assertEqual(report["parts"]["torso"]["matched_count"], 4)
        self.assertEqual(report["parts"]["left_arm"]["status"], "OK")
        self.assertEqual(report["parts"]["right_arm"]["status"], "OK")
        self.assertEqual(report["parts"]["left_leg"]["status"], "OK")
        self.assertEqual(report["parts"]["right_leg"]["status"], "OK")
        self.assertEqual(report["parts"]["left_hand"]["status"], "MISSING")

    def test_extract_and_dump_real_assets(self):
        """Vérifie l'extraction et la génération de template sur les fichiers réels du repo."""
        from mark_target.retargeting.pipeline import resolve_sample_path
        glb_path = resolve_sample_path("clara.glb")
        bvh_path = resolve_sample_path("a_out_precise.bvh")

        if os.path.exists(glb_path):
            bones_glb = extract_bones_from_asset(glb_path)
            self.assertGreater(len(bones_glb), 10)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                dump_path = f.name
            try:
                out = dump_template_for_asset(glb_path, output_path=dump_path)
                self.assertTrue(os.path.exists(out))
                loaded = load_part_mapping(out)
                self.assertGreater(len(loaded), 15)
            finally:
                if os.path.exists(dump_path):
                    os.remove(dump_path)

        if os.path.exists(bvh_path):
            bones_bvh = extract_bones_from_asset(bvh_path)
            self.assertGreater(len(bones_bvh), 10)

    def test_registry_profiles_integration(self):
        """Vérifie la disponibilité et la résolution des profils JSON intégrés."""
        profiles = MappingRegistry.list_profiles()
        self.assertIn("mixamo", profiles)
        self.assertIn("vrm", profiles)
        self.assertIn("unreal_mannequin_ue5", profiles)
        self.assertIn("blender_rigify", profiles)

        # Chargement par nom de profil court
        mapping = MappingRegistry.register_from_json("unreal_mannequin_ue5", "ue5", "mixamo")
        self.assertIn("pelvis", mapping)
        self.assertEqual(mapping["pelvis"], "Hips")

    def test_buffer_rig_mapper_custom_mapping_override(self):
        """Vérifie que BufferRigMapper prend en compte le mapping personnalisé et calcule l'alignement."""
        source_bones = ["root_joint", "arm_l", "forearm_l"]
        target_bones = ["pelvis_tgt", "arm_tgt", "forearm_tgt"]
        custom_map = {
            "root_joint": "Hips",
            "pelvis_tgt": "Hips",
            "arm_l": "LeftArm",
            "arm_tgt": "LeftArm",
            "forearm_l": "LeftForeArm",
            "forearm_tgt": "LeftForeArm",
        }
        mapper = BufferRigMapper(
            source_bones=source_bones,
            target_bones=target_bones,
            custom_mapping=custom_map,
        )
        resolved = mapper.get_source_to_target_bone_map()
        self.assertEqual(resolved.get("root_joint"), "pelvis_tgt")
        self.assertEqual(resolved.get("arm_l"), "arm_tgt")
        self.assertEqual(resolved.get("forearm_l"), "forearm_tgt")


if __name__ == "__main__":
    unittest.main()
