"""Tests unitaires pour l'auto-mapper topologique et géométrique aveugle à la nomenclature.
"""

import unittest
import numpy as np

from mark_target.mappings.buffer_armature import CanonicalBufferArmature
from mark_target.mappings.topological_mapper import TopologicalGeometricIdentifier
from mark_target.mappings.auto_mapper import BufferRigMapper


class TestTopologicalAutoMapper(unittest.TestCase):

    def setUp(self):
        """Construit un squelette anonyme complet basé sur la géométrie canonique."""
        canonical_pos = CanonicalBufferArmature.get_canonical_positions()
        canonical_parents = CanonicalBufferArmature.get_canonical_parents()

        # Liste des 22 os majeurs du corps
        self.major_bones = [
            "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
            "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
            "RightShoulder", "RightArm", "RightForeArm", "RightHand",
            "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
            "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"
        ]

        # Remplacement par des noms 100% anonymes (ex: B_00, B_01, ...)
        self.std_to_anon = {name: f"Bone_{i:03d}" for i, name in enumerate(self.major_bones)}
        self.anon_to_std = {v: k for k, v in self.std_to_anon.items()}

        self.anon_bones = list(self.std_to_anon.values())
        self.anon_positions = {
            self.std_to_anon[b]: canonical_pos[b].copy()
            for b in self.major_bones
        }
        self.anon_parents = {}
        for b in self.major_bones:
            p = canonical_parents.get(b)
            self.anon_parents[self.std_to_anon[b]] = self.std_to_anon[p] if p in self.std_to_anon else None

    def test_topological_identifier_axes_detection(self):
        """Vérifie la détection automatique des axes anatomiques (Up, Lateral, Forward)."""
        u_up, u_lat, u_fwd = TopologicalGeometricIdentifier.detect_rig_axes(self.anon_positions)

        # La géométrie canonique a Y-up (+Y = [0, 1, 0])
        np.testing.assert_allclose(u_up, np.array([0., 1., 0.]), atol=1e-3)
        # Axe latéral selon X (+X = [1, 0, 0])
        np.testing.assert_allclose(u_lat, np.array([1., 0., 0.]), atol=1e-3)
        # Axe avant orthogonal
        self.assertAlmostEqual(float(np.dot(u_up, u_lat)), 0.0, places=4)

    def test_topological_mapping_anonymous_rig(self):
        """Vérifie le mapping d'un rig totalement anonyme sans aucune sémantique textuelle."""
        mapping = TopologicalGeometricIdentifier.map_skeleton_topological(
            self.anon_bones,
            self.anon_parents,
            self.anon_positions,
        )

        # Vérification des os fondamentaux
        hips_anon = self.std_to_anon["Hips"]
        self.assertEqual(mapping.get(hips_anon), "Hips")

        # Vérification des bras
        l_arm_anon = self.std_to_anon["LeftArm"]
        r_arm_anon = self.std_to_anon["RightArm"]
        self.assertEqual(mapping.get(l_arm_anon), "LeftArm")
        self.assertEqual(mapping.get(r_arm_anon), "RightArm")

        # Vérification des jambes
        l_leg_anon = self.std_to_anon["LeftUpLeg"]
        r_leg_anon = self.std_to_anon["RightUpLeg"]
        self.assertEqual(mapping.get(l_leg_anon), "LeftUpLeg")
        self.assertEqual(mapping.get(r_leg_anon), "RightUpLeg")

        # Vérification de la tête
        head_anon = self.std_to_anon["Head"]
        self.assertEqual(mapping.get(head_anon), "Head")

    def test_buffer_rig_mapper_integration_with_anonymous_source(self):
        """Vérifie que BufferRigMapper active automatiquement le Tier 2 pour un rig source anonyme."""
        # Cible Mixamo standard
        mixamo_bones = [
            "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
            "mixamorig:Neck", "mixamorig:Head",
            "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
            "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
            "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
            "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase",
        ]

        mapper = BufferRigMapper(
            source_bones=self.anon_bones,
            target_bones=mixamo_bones,
            source_rest_positions=self.anon_positions,
            source_parents=self.anon_parents,
        )

        bone_map = mapper.get_source_to_target_bone_map()

        # Doit avoir mappé la source anonyme vers les os Mixamo correspondants
        hips_anon = self.std_to_anon["Hips"]
        self.assertEqual(bone_map.get(hips_anon), "mixamorig:Hips")

        l_arm_anon = self.std_to_anon["LeftArm"]
        self.assertEqual(bone_map.get(l_arm_anon), "mixamorig:LeftArm")

        r_leg_anon = self.std_to_anon["RightUpLeg"]
        self.assertEqual(bone_map.get(r_leg_anon), "mixamorig:RightUpLeg")

        head_anon = self.std_to_anon["Head"]
        self.assertEqual(bone_map.get(head_anon), "mixamorig:Head")


if __name__ == "__main__":
    unittest.main()
