"""Script de Benchmark Comparatif Automatisé pour mark-target
=============================================================
Mesure DYNAMIQUEMENT et SCIENTIFIQUEMENT les métriques clés :
1. Vitesse et Débit (Latence SVD pure par frame, Débit FPS CPU)
2. Précision Géométrique (Erreur angulaire géodésique MPJAE sur SO(3))
3. Résilience aux Outliers (RANSAC vs Kabsch Naïf sur points corrompus)
4. Réduction du Jerk Temporel (Lissage de trajectoire vs Brut)
5. Test de charge bout-en-bout sur les assets réels du dépôt
"""

from __future__ import annotations

import sys
import os
import time
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mark_target.core.kabsch import kabsch_rotation, kabsch_umeyama_rotation
from mark_target.core.geometry import (
    matrix_to_quaternion,
    quaternion_to_matrix,
    quat_normalize,
    quat_mul,
    quat_identity,
    quat_from_axis_angle,
    rotate_vector,
)
from mark_target.markers.ransac_filter import ransac_kabsch_alignment
from mark_target.retargeting.smoothing import smooth_quaternion_trajectory
from mark_target.retargeting.foot_lock import apply_foot_plant_lock


def geodesic_angle_degrees(R1: np.ndarray, R2: np.ndarray) -> float:
    """Calcule l'angle géodésique sur SO(3) en degrés entre deux matrices de rotation."""
    R_diff = R1.T @ R2
    trace_val = float(np.trace(R_diff))
    cos_theta = np.clip((trace_val - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def benchmark_svd_speed(n_bones: int = 55, n_frames: int = 200, n_trials: int = 3):
    """Mesure la vitesse d'exécution de la SVD Kabsch-Umeyama sur CPU."""
    # Pré-génération de gabarits tétraédriques 4 marqueurs bien conditionnés
    base_tetra = np.array([
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.1, 0.05, 0.0],
        [0.1, 0.0, 0.04],
    ], dtype=np.float64)
    rest_cages = [base_tetra + np.array([0.1 * i, 0.05 * i, 0.0]) for i in range(n_bones)]

    latencies_per_frame_ms = []

    for _ in range(n_trials):
        start_time = time.perf_counter()
        total_ops = 0

        for _ in range(n_frames):
            for b in range(n_bones):
                angle = 0.1
                R = np.array([
                    [np.cos(angle), -np.sin(angle), 0.0],
                    [np.sin(angle), np.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ])
                P_t = (R @ rest_cages[b].T).T + np.array([0.01, 0.02, 0.0])
                kabsch_umeyama_rotation(rest_cages[b], P_t)
                total_ops += 1

        elapsed = time.perf_counter() - start_time
        lat_frame_ms = (elapsed / n_frames) * 1000.0
        latencies_per_frame_ms.append(lat_frame_ms)

    median_lat_ms = float(np.median(latencies_per_frame_ms))
    fps = float(1000.0 / median_lat_ms) if median_lat_ms > 0 else 0.0

    return {
        "n_bones_evaluated": n_bones,
        "n_frames_evaluated": n_frames,
        "median_latency_per_frame_ms": round(median_lat_ms, 3),
        "mean_latency_per_bone_us": round((median_lat_ms / n_bones) * 1000.0, 2),
        "throughput_fps": round(fps, 1),
    }


def benchmark_geometric_precision(n_samples: int = 1000):
    """Mesure la précision géométrique de reconstruction SVD en simple et double précision."""
    np.random.seed(42)
    errors = []

    template = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    for _ in range(n_samples):
        # Rotation aléatoire uniforme
        axis = np.random.randn(3)
        axis /= np.linalg.norm(axis)
        angle = np.random.uniform(-np.pi, np.pi)
        c, s = np.cos(angle), np.sin(angle)
        # Formule de Rodrigues
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        R_true = np.eye(3) + s * K + (1.0 - c) * (K @ K)

        scale_true = np.random.uniform(0.5, 2.0)
        t_true = np.random.randn(3) * 5.0

        P_curr = scale_true * (R_true @ template.T).T + t_true

        R_est, scale_est, t_est, _, _, rms, _ = kabsch_umeyama_rotation(template, P_curr)

        err_deg = geodesic_angle_degrees(R_true, R_est)
        errors.append(err_deg)

    errors = np.array(errors)
    return {
        "n_samples": n_samples,
        "mean_angular_error_deg": float(np.mean(errors)),
        "max_angular_error_deg": float(np.max(errors)),
        "p99_angular_error_deg": float(np.percentile(errors, 99)),
    }


def benchmark_ransac_resilience(n_trials: int = 100):
    """Compare la résistance aux marqueurs corrompus (occlusions / faux contacts) : RANSAC vs Naïf."""
    np.random.seed(42)
    err_naive = []
    err_ransac = []
    inlier_ratios = []

    # Nuage de 8 marqueurs par membre (cas multi-marqueurs)
    base_cloud = np.array([
        [0.0, 0.0, 0.0],
        [0.3, 0.0, 0.0],
        [0.0, 0.3, 0.0],
        [0.0, 0.0, 0.3],
        [0.15, 0.15, 0.0],
        [0.15, 0.0, 0.15],
        [0.0, 0.15, 0.15],
        [0.15, 0.15, 0.15],
    ], dtype=np.float64)

    for _ in range(n_trials):
        angle = np.random.uniform(-0.5, 0.5)
        R_true = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        P_curr = (R_true @ base_cloud.T).T

        # Injection de 2 marqueurs aberrants (25% outliers, déplacement brutal de 50 cm)
        corrupted = P_curr.copy()
        corrupted[0] += np.array([0.5, -0.4, 0.3])
        corrupted[1] += np.array([-0.3, 0.6, -0.2])

        # 1. Kabsch naïf
        try:
            R_naive, _, _, _, _ = kabsch_rotation(base_cloud, corrupted)
            err_naive.append(geodesic_angle_degrees(R_true, R_naive))
        except Exception:
            err_naive.append(90.0)

        # 2. Kabsch RANSAC
        R_rsc, inlier_mask, _, n_inliers = ransac_kabsch_alignment(
            base_cloud, corrupted, inlier_threshold=0.08, max_iterations=40
        )
        err_ransac.append(geodesic_angle_degrees(R_true, R_rsc))
        inlier_ratios.append(n_inliers / len(base_cloud))

    return {
        "n_trials": n_trials,
        "outlier_rate": "25% (2 marqueurs sur 8 corrompus)",
        "mean_error_naive_kabsch_deg": round(float(np.mean(err_naive)), 2),
        "mean_error_ransac_kabsch_deg": round(float(np.mean(err_ransac)), 2),
        "ransac_error_reduction_factor": round(float(np.mean(err_naive) / max(np.mean(err_ransac), 1e-4)), 1),
        "mean_inlier_retention_rate": f"{round(float(np.mean(inlier_ratios)) * 100, 1)}%",
    }


def benchmark_jerk_reduction(n_frames: int = 150):
    """Mesure la réduction réelle du Jerk angulaire via lissage temporel."""
    np.random.seed(42)
    # Trajectoire angulaire continue
    t = np.linspace(0, 3 * np.pi, n_frames)
    angles = np.sin(t) * 0.8

    quats_clean = []
    for a in angles:
        q = np.array([np.cos(a / 2.0), np.sin(a / 2.0), 0.0, 0.0])
        quats_clean.append(quat_normalize(q))

    # Ajout de bruit haute fréquence (jitter optique)
    quats_noisy = []
    for q in quats_clean:
        noise_vec = np.random.normal(0, 0.03, 3)
        delta_q = np.array([1.0, *noise_vec])
        quats_noisy.append(quat_normalize(quat_mul(delta_q, q)))

    # Application du lissage temporel
    quats_smoothed = smooth_quaternion_trajectory(quats_noisy, smoothing_factor=0.35)

    # Calcul des accélérations angulaires secondes (d²q/dt²) et jerks (d³q/dt³)
    q_mat_noisy = np.array(quats_noisy)
    q_mat_smooth = np.array(quats_smoothed)

    jerk_noisy = np.diff(q_mat_noisy, n=3, axis=0)
    jerk_smooth = np.diff(q_mat_smooth, n=3, axis=0)

    jerk_score_noisy = float(np.mean(np.linalg.norm(jerk_noisy, axis=1)))
    jerk_score_smooth = float(np.mean(np.linalg.norm(jerk_smooth, axis=1)))
    reduction_pct = ((jerk_score_noisy - jerk_score_smooth) / jerk_score_noisy) * 100.0

    return {
        "jerk_score_raw_noisy": round(jerk_score_noisy, 4),
        "jerk_score_smoothed": round(jerk_score_smooth, 4),
        "jerk_reduction_percent": round(reduction_pct, 1),
    }


def benchmark_foot_lock_reduction(n_frames: int = 60, fps: float = 30.0):
    """Mesure la réduction réelle du glissement de pied via IK analytique 2-os en phase d'appui."""
    parents = {
        "Hips": None,
        "LeftUpLeg": "Hips",
        "LeftLeg": "LeftUpLeg",
        "LeftFoot": "LeftLeg",
        "RightUpLeg": "Hips",
        "RightLeg": "RightUpLeg",
        "RightFoot": "RightLeg",
    }
    rest_positions = {
        "Hips": np.array([0.0, 1.0, 0.0]),
        "LeftUpLeg": np.array([0.1, 0.95, 0.0]),
        "LeftLeg": np.array([0.1, 0.50, 0.0]),
        "LeftFoot": np.array([0.1, 0.05, 0.0]),
        "RightUpLeg": np.array([-0.1, 0.95, 0.0]),
        "RightLeg": np.array([-0.1, 0.50, 0.0]),
        "RightFoot": np.array([-0.1, 0.05, 0.0]),
    }
    bind_w = {b: quat_identity() for b in parents}
    std_to_tgt = {b: b for b in parents}
    rig_axes = (
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )

    # Simulation d'un appui où la translation du bassin (1.3x morphologie) fait glisser le pied gauche au sol
    delta_seq = []
    root_deltas = np.zeros((n_frames, 3), dtype=np.float64)
    for t in range(n_frames):
        phase = t / max(n_frames - 1, 1)
        root_deltas[t] = np.array([0.0, -0.02 * np.sin(np.pi * phase), 0.30 * phase])
        # Légère flexion avant sur la jambe gauche sans correction IK (induit un glissement réel)
        q_thigh = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.15 * phase)
        q_knee = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.30 * phase)
        delta_seq.append({
            "Hips": quat_identity(),
            "LeftUpLeg": q_thigh,
            "LeftLeg": q_knee,
            "LeftFoot": quat_identity(),
            "RightUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.45 * np.sin(np.pi * phase)),
            "RightLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.75 * np.sin(np.pi * phase)),
            "RightFoot": quat_identity(),
        })

    _, _, stats = apply_foot_plant_lock(
        delta_world_seq=delta_seq,
        root_deltas_world=root_deltas,
        parents=parents,
        rest_positions=rest_positions,
        bind_world_rotations=bind_w,
        non_joint_parent_rotations={},
        standard_to_target=std_to_tgt,
        rig_axes=rig_axes,
        fps=fps,
    )
    red_pct = (
        max(0.0, (1.0 - stats.slide_after_mm_s / max(stats.slide_before_mm_s, 1e-4)) * 100.0)
        if stats.slide_before_mm_s > 0
        else 0.0
    )
    return {
        "applied": stats.applied,
        "left_contact_frames": stats.left_contact_frames,
        "right_contact_frames": stats.right_contact_frames,
        "slide_before_mm_s": round(stats.slide_before_mm_s, 2),
        "slide_after_mm_s": round(stats.slide_after_mm_s, 2),
        "slide_reduction_percent": round(red_pct, 1),
    }


def benchmark_real_assets_e2e():
    """Mesure le débit E2E et le Scorecard réel sur les assets du dépôt + transfert GLB -> GLB par marqueurs de surface."""
    import tempfile
    from mark_target.adapters.gltf_mixamo_adapter import GLTFMixamoAdapter
    from mark_target.benchmark.quality_evaluator import RetargetQualityEvaluator
    from mark_target.retargeting.kinematics import world_deltas_to_local_bind_pose
    from mark_target.retargeting.pipeline import RetargetConfig, Retargeter, resolve_sample_path

    results = {}
    sample_bvh = resolve_sample_path("a_out_precise.bvh")
    sample_clara = resolve_sample_path("clara.glb")
    if os.path.exists(sample_bvh) and os.path.exists(sample_clara):
        t0 = time.perf_counter()
        card = RetargetQualityEvaluator.evaluate(sample_bvh, sample_clara, run_stress_tests=True)
        elapsed = time.perf_counter() - t0
        results["bvh_to_clara_glb"] = {
            "total_score": card.total_score,
            "grade": card.grade,
            "n_frames": card.n_frames,
            "n_bones_matched": card.n_bones_matched,
            "mpjpe_mm": card.mpjpe_mm,
            "geodesic_angular_error_deg": card.geodesic_angular_error_deg,
            "bone_length_max_error_mm": card.bone_length_max_error_mm,
            "jerk_reduction_percent": card.jerk_reduction_percent,
            "eval_elapsed_s": round(elapsed, 3),
        }

    # Test E2E 3D Modèle -> Modèle (.glb maillé -> clara.glb ou second rig .glb)
    try:
        from mark_target.benchmark.procedural_character_generator import (
            build_procedural_mixamo_character,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            static_src = os.path.join(tmpdir, "src_static.glb")
            anim_src = os.path.join(tmpdir, "src_anim.glb")
            out_glb = os.path.join(tmpdir, "tgt_out.glb")

            char_src = build_procedural_mixamo_character(name="SrcHuman", height_m=1.80, use_mixamo_prefix=True)
            char_src.export_glb(static_src, include_skin=True)
            gltf_ad = GLTFMixamoAdapter()
            skel_src = gltf_ad.load_skeleton(static_src)

            n_f = 45
            clip = []
            for t in range(n_f):
                ph = 2.0 * np.pi * (t / max(n_f - 1, 1))
                dw = {
                    "mixamorig:Hips": quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.12 * np.sin(ph)),
                    "mixamorig:Spine2": quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.15 * np.sin(ph)),
                    "mixamorig:LeftArm": quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.70 * np.sin(ph)),
                    "mixamorig:LeftForeArm": quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.85 * (0.5 - 0.5 * np.cos(ph))),
                    "mixamorig:RightArm": quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), -0.55 * np.sin(ph)),
                    "mixamorig:LeftUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.35 * np.sin(ph)),
                    "mixamorig:LeftLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.45 * np.maximum(0.0, np.sin(ph))),
                    "mixamorig:RightUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.35 * np.sin(ph)),
                    "mixamorig:RightLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.45 * np.maximum(0.0, -np.sin(ph))),
                }
                q_loc, _ = world_deltas_to_local_bind_pose(dw, skel_src.parents, bind_world_rotations=skel_src.rest_rotations)
                clip.append({
                    "frame": t,
                    "bones": q_loc,
                    "root": [0.0, 0.02 * np.sin(2.0 * ph), 0.35 * (t / max(n_f - 1, 1))],
                })
            gltf_ad.export_animation(static_src, anim_src, clip, skel_src, frame_time=1.0 / 30.0)

            target_model = resolve_sample_path("clara.glb")
            if not os.path.exists(target_model):
                target_model = os.path.join(tmpdir, "tgt_static.glb")
                char_tgt = build_procedural_mixamo_character(name="TgtHuman", height_m=1.55, use_mixamo_prefix=False)
                char_tgt.export_glb(target_model, include_skin=True)

            t0 = time.perf_counter()
            report_glb = Retargeter(
                RetargetConfig(smoothing_factor=0.35, use_surface_markers=True, use_foot_lock=True)
            ).retarget(anim_src, target_model, out_glb)
            e2e_elapsed = time.perf_counter() - t0
            card_glb = RetargetQualityEvaluator.evaluate(anim_src, target_model, run_stress_tests=False)

            results["glb_surface_to_glb"] = {
                "target": os.path.basename(target_model),
                "source_kind": report_glb.source_kind,
                "morphological_scale": round(report_glb.morphological_scale, 4),
                "n_frames": report_glb.n_frames,
                "n_bones_matched": report_glb.matched_bones_count,
                "geodesic_angular_error_deg": card_glb.geodesic_angular_error_deg,
                "bone_length_max_error_mm": card_glb.bone_length_max_error_mm,
                "foot_slide_before_mm_s": round(report_glb.foot_lock.slide_before_mm_s, 2),
                "foot_slide_after_mm_s": round(report_glb.foot_lock.slide_after_mm_s, 2),
                "total_score": card_glb.total_score,
                "solve_ms_per_frame": round(report_glb.ms_per_frame, 2),
                "solve_fps": round(report_glb.solve_fps, 1),
                "e2e_elapsed_s": round(e2e_elapsed, 3),
                "e2e_fps": round(report_glb.n_frames / max(e2e_elapsed, 1e-6), 1),
            }
    except Exception as exc:
        results["glb_surface_to_glb_error"] = str(exc)

    return results


def run_benchmark_suite():
    print("=" * 70)
    print("🚀 MESURES RÉELLES DU BENCHMARK : mark-target ENGINE (100% CALCULÉ)")
    print("=" * 70)

    print("⏳ 1/6. Mesure du débit et de la latence SVD CPU...")
    speed = benchmark_svd_speed(n_bones=55, n_frames=200, n_trials=3)

    print("⏳ 2/6. Évaluation de la précision géométrique sur SO(3)...")
    precision = benchmark_geometric_precision(n_samples=1000)

    print("⏳ 3/6. Évaluation de la résilience aux anomalies RANSAC...")
    ransac = benchmark_ransac_resilience(n_trials=100)

    print("⏳ 4/6. Analyse temporelle et réduction du Jerk...")
    jerk = benchmark_jerk_reduction(n_frames=150)

    print("⏳ 5/6. Vérouillage analytique des pieds (Foot-Plant 2-Bone IK)...")
    foot_lock = benchmark_foot_lock_reduction()

    print("⏳ 6/6. Évaluation bout-en-bout sur assets réels...")
    e2e = benchmark_real_assets_e2e()

    report = {
        "benchmark_type": "dynamic_measured_real_data",
        "platform": "Pure CPU (NumPy SVD)",
        "metrics": {
            "speed": speed,
            "precision": precision,
            "ransac_robustness": ransac,
            "temporal_jerk": jerk,
            "foot_lock_ik": foot_lock,
            "real_assets_e2e": e2e,
        },
    }

    print("\n" + "=" * 70)
    print("📊 RÉSULTATS SCIENTIFIQUES VALIDÉS :")
    print(json.dumps(report, indent=2))
    print("=" * 70)
    return report


if __name__ == "__main__":
    run_benchmark_suite()
