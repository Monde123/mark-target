"""Tests de verrouillage analytique des pieds (Foot-Plant IK) et limites biomécaniques Swing-Twist."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mark_target.adapters.gltf_mixamo_adapter import GLTFMixamoAdapter
from mark_target.core.geometry import quat_from_axis_angle, quat_identity, quat_normalize, rotate_vector
from mark_target.cli import build_parser
from mark_target.benchmark.procedural_character_generator import (
    build_procedural_mixamo_character,
)
from mark_target.retargeting.constraints import (
    DEFAULT_HUMANOID_LIMITS,
    JointConeLimit,
    apply_anatomical_constraints,
    clamp_quaternion_swing_twist,
)
from mark_target.retargeting.foot_lock import solve_two_bone_ik_analytic
from mark_target.retargeting.kinematics import world_deltas_to_local_bind_pose
from mark_target.retargeting.pipeline import RetargetConfig, Retargeter


class TestFootLockAndConstraints(unittest.TestCase):
    """Validation physique du solveur IK 2-os, Swing-Twist et CLI/API."""

    def test_two_bone_analytic_ik_exact_lengths_and_reach(self):
        p_hip = np.array([0.1, 0.90, 0.0], dtype=np.float64)
        p_knee = np.array([0.1, 0.50, 0.05], dtype=np.float64)
        p_ankle = np.array([0.1, 0.05, 0.0], dtype=np.float64)
        target = np.array([0.12, 0.08, 0.14], dtype=np.float64)

        l1_orig = float(np.linalg.norm(p_knee - p_hip))
        l2_orig = float(np.linalg.norm(p_ankle - p_knee))

        q_h, q_k, p_k_new = solve_two_bone_ik_analytic(
            p_hip=p_hip,
            p_knee=p_knee,
            p_ankle=p_ankle,
            target_ankle=target,
            q_hip_world=quat_identity(),
            q_knee_world=quat_identity(),
            fallback_pole_dir=np.array([0.0, 0.0, 1.0]),
        )

        # La position reconstruite doit atteindre target au micromètre et préserver L1, L2 strictement
        l1_new = float(np.linalg.norm(p_k_new - p_hip))
        # Recalcul de l'extrémité via q_h/q_k autour du repos pour vérifier L2
        dq_h = q_h
        p_k_check = p_hip + rotate_vector(dq_h, p_knee - p_hip)
        p_a_check = p_k_check + rotate_vector(q_k, p_ankle - p_knee)
        l2_new = float(np.linalg.norm(p_a_check - p_k_check))

        self.assertAlmostEqual(l1_new, l1_orig, places=6)
        self.assertAlmostEqual(l2_new, l2_orig, places=6)
        self.assertLess(float(np.linalg.norm(p_a_check - target)), 1e-4)

        # Cible hors de portée : pas de NaN, extension max maîtrisée
        far_target = np.array([0.1, -0.5, 2.0], dtype=np.float64)
        q_hf, q_kf, p_kf = solve_two_bone_ik_analytic(
            p_hip, p_knee, p_ankle, far_target, quat_identity(), quat_identity(), np.array([0.0, 0.0, 1.0])
        )
        self.assertTrue(np.isfinite(q_hf).all() and np.isfinite(q_kf).all() and np.isfinite(p_kf).all())

    def test_foot_plant_lock_eliminates_sliding_across_unequal_morphologies_glb(self):
        """
        Marche 3D réelle sur source 1.76 m transférée vers cible beaucoup plus grande (2.30 m)
        où l'écart d'échelle crée du patinage sans verrouillage analytique.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            src_static = os.path.join(tmpdir, "walker_src_static.glb")
            src_anim = os.path.join(tmpdir, "walker_src_anim.glb")
            tgt_static = os.path.join(tmpdir, "giant_tgt_static.glb")
            out_unlocked = os.path.join(tmpdir, "giant_unlocked.glb")
            out_locked = os.path.join(tmpdir, "giant_locked.glb")

            build_procedural_mixamo_character(name="WalkerSrc", height_m=1.76, use_mixamo_prefix=True).export_glb(
                src_static, include_skin=True
            )
            build_procedural_mixamo_character(name="GiantTgt", height_m=2.30, use_mixamo_prefix=False).export_glb(
                tgt_static, include_skin=True
            )

            ad = GLTFMixamoAdapter()
            skel_src = ad.load_skeleton(src_static)
            n_f = 40
            clip = []
            for t in range(n_f):
                ph = t / max(n_f - 1, 1)
                # Cycle de marche simple : pied gauche en appui (t=0..25), jambe droite se balance
                dw = {
                    "mixamorig:Hips": quat_identity(),
                    "mixamorig:LeftUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.22 * ph),
                    "mixamorig:LeftLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.44 * ph),
                    "mixamorig:RightUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.45 * np.sin(np.pi * ph)),
                    "mixamorig:RightLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.75 * np.sin(np.pi * ph)),
                }
                q_loc, _ = world_deltas_to_local_bind_pose(dw, skel_src.parents, bind_world_rotations=skel_src.rest_rotations)
                clip.append({
                    "frame": t,
                    "bones": q_loc,
                    "root": [0.0, -0.02 * np.sin(np.pi * ph), 0.35 * ph],
                })
            ad.export_animation(src_static, src_anim, clip, skel_src, frame_time=1.0 / 30.0)

            rep_unlocked = Retargeter(
                RetargetConfig(smoothing_factor=0.25, use_foot_lock=False, use_surface_markers=True)
            ).retarget(src_anim, tgt_static, out_unlocked)

            rep_locked = Retargeter(
                RetargetConfig(smoothing_factor=0.25, use_foot_lock=True, use_surface_markers=True)
            ).retarget(src_anim, tgt_static, out_locked)

            self.assertFalse(rep_unlocked.foot_lock.applied)
            self.assertTrue(rep_locked.foot_lock.applied)
            self.assertGreater(rep_locked.foot_lock.slide_before_mm_s, 10.0)
            self.assertLess(
                rep_locked.foot_lock.slide_after_mm_s,
                rep_locked.foot_lock.slide_before_mm_s * 0.40,
                f"Glissement après verrouillage trop élevé: {rep_locked.foot_lock}",
            )

            # Conservation stricte des longueurs de jambe dans le GLB verrouillé
            seq_locked = ad.load(out_locked, use_surface_markers=False)
            skel_tgt = ad.load_skeleton(tgt_static)
            for b in ("LeftLeg", "LeftFoot", "RightLeg", "RightFoot"):
                p = skel_tgt.parents[b]
                l_rest = float(np.linalg.norm(skel_tgt.rest_positions[b] - skel_tgt.rest_positions[p]))
                for t in range(len(seq_locked.joint_positions)):
                    l_t = float(np.linalg.norm(seq_locked.joint_positions[t][b] - seq_locked.joint_positions[t][p]))
                    self.assertAlmostEqual(l_t, l_rest, places=4)

    def test_swing_twist_biomechanical_limits_prevent_hyperextension(self):
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        flex_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)  # rot + sur flex_axis envoie +X vers +Z (avant)
        elbow_limit = JointConeLimit(
            swing_flex_min_deg=0.0,
            swing_flex_max_deg=145.0,
            swing_lat_deg=15.0,
            twist_min_deg=-10.0,
            twist_max_deg=10.0,
        )
        # Hyperextension impossible (-45 deg -> envoie +X vers -Z)
        q_hyper = quat_from_axis_angle(flex_axis, np.radians(-45.0))
        q_clamped = clamp_quaternion_swing_twist(
            q_hyper,
            bone_axis=axis,
            flex_axis=flex_axis,
            limit=elbow_limit,
        )
        # La direction du bras doit rester ramenée dans la zone autorisée (Z >= ~0)
        v_rotated = rotate_vector(q_clamped, axis)
        self.assertGreaterEqual(float(v_rotated[2]), -1e-4)

        # Flexion naturelle +75 deg doit passer sans distorsion
        q_nat = quat_from_axis_angle(flex_axis, np.radians(75.0))
        q_nat_clamped = clamp_quaternion_swing_twist(
            q_nat,
            bone_axis=axis,
            flex_axis=flex_axis,
            limit=elbow_limit,
        )
        v_nat = rotate_vector(q_nat_clamped, axis)
        self.assertGreater(float(np.dot(v_nat, rotate_vector(q_nat, axis))), 0.99)

    def test_cli_parser_supports_batch_and_glb_sources(self):
        parser = build_parser()
        args = parser.parse_args(["retarget", "dance.glb", "clara.glb", "--joint-limits", "--no-foot-lock"])
        self.assertEqual(args.command, "retarget")
        self.assertEqual(args.source, "dance.glb")
        self.assertEqual(args.target, "clara.glb")
        self.assertTrue(args.no_foot_lock)
        self.assertTrue(args.joint_limits)

        args_b = parser.parse_args(["batch", "anims/", "clara.glb", "-o", "out/"])
        self.assertEqual(args_b.command, "batch")
        self.assertEqual(args_b.source_dir, "anims/")
        self.assertEqual(args_b.output_dir, "out/")


if __name__ == "__main__":
    unittest.main()
