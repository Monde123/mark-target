"""
Banc d'évaluation réel multi-formats & multi-rigs pour mark-target.
Exécute une matrice complète de transferts croisés (GLB, VRM, BVH, PK -> GLB, VRM, BVH),
incluant explicitement VRM -> GLB et VRM -> autre VRM, enregistre les métriques
et génère le manifeste des résultats pour l'inspection visuelle Blender 5.1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mark_target.retargeting.pipeline import RetargetConfig, Retargeter


def run_matrix(only_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    ds_dir = ROOT / "datasets"
    tgt_dir = ds_dir / "targets"
    src_dir = ds_dir / "sources"
    res_dir = ds_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary_path = res_dir / "evaluation_results.json"
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if only_ids and summary_path.exists():
        for rec in json.loads(summary_path.read_text(encoding="utf-8")):
            if "id" in rec:
                existing_by_id[rec["id"]] = rec

    # Phase A : transferts depuis GLB (Khronos, Rigify, Mixamo), BVH et PK vers VRM, GLB et Rigify
    phase_a = [
        ("01_cesium_glb_to_exam_vrm", src_dir / "CesiumMan.glb", tgt_dir / "exam.vrm", res_dir / "01_cesium_to_exam.vrm", True),
        ("02_riggedfig_glb_to_seedsan_vrm", src_dir / "RiggedFigure.glb", tgt_dir / "Seed-san.vrm", res_dir / "02_riggedfig_to_seedsan.vrm", True),
        ("03_mixamo_multiskin_to_exam_vrm", src_dir / "mixamo_character.glb", tgt_dir / "exam.vrm", res_dir / "03_mixamo_to_exam.vrm", True),
        ("04_rigify_glb_to_bella_glb", src_dir / "rain_animated.glb", tgt_dir / "bella.glb", res_dir / "04_rigify_to_bella.glb", False),
        ("05_mixamo_glb_to_rain_rigify", src_dir / "model_bon.glb", tgt_dir / "rain_rigify.glb", res_dir / "05_mixamo_to_rain_rigify.glb", False),
        ("06_mixamo_to_clara_restyled", src_dir / "mixamo_character.glb", tgt_dir / "clara_restyled.glb", res_dir / "06_mixamo_to_clara_restyled.glb", True),
        ("07_smplx_bvh_to_seedsan_vrm", src_dir / "smplx_fused.bvh", tgt_dir / "Seed-san.vrm", res_dir / "07_smplx_bvh_to_seedsan.vrm", False),
        ("08_body48_bvh_to_bella_glb", src_dir / "a_out_precise.bvh", tgt_dir / "bella.glb", res_dir / "08_body48_to_bella.glb", False),
        ("09_wilor_pk_to_clara_restyled", src_dir / "res_wilor.pk", tgt_dir / "clara_restyled.glb", res_dir / "09_wilor_pk_to_clara.glb", False),
        ("10_lafan_1frame_bvh_to_sasha", src_dir / "lafan_pose.bvh", tgt_dir / "sasha.glb", res_dir / "10_lafan_1f_to_sasha.glb", False),
    ]

    # Phase B : transferts ayant un .vrm animé comme SOURCE -> .glb, autre .vrm et .bvh
    phase_b = [
        ("11_vrm_exam_to_clara_glb", res_dir / "03_mixamo_to_exam.vrm", tgt_dir / "clara_restyled.glb", res_dir / "11_vrm_exam_to_clara.glb", True),
        ("12_vrm_exam_to_seedsan_vrm", res_dir / "01_cesium_to_exam.vrm", tgt_dir / "Seed-san.vrm", res_dir / "12_vrm_exam_to_seedsan.vrm", True),
        ("13_vrm_seedsan_to_bella_glb", res_dir / "07_smplx_bvh_to_seedsan.vrm", tgt_dir / "bella.glb", res_dir / "13_vrm_seedsan_to_bella.glb", False),
        ("14_vrm_seedsan_to_exam_vrm", res_dir / "02_riggedfig_to_seedsan.vrm", tgt_dir / "exam.vrm", res_dir / "14_vrm_seedsan_to_exam.vrm", True),
        ("15_vrm_exam_to_smplx_bvh", res_dir / "03_mixamo_to_exam.vrm", src_dir / "smplx_fused.bvh", res_dir / "15_vrm_exam_to_smplx.bvh", False),
    ]

    all_jobs = phase_a + phase_b
    results: List[Dict[str, Any]] = []

    for job_id, src_p, tgt_p, out_p, use_foot_lock in all_jobs:
        if only_ids and job_id not in only_ids:
            if job_id in existing_by_id:
                results.append(existing_by_id[job_id])
            continue
        print(f"\n>>> [{job_id}] {src_p.name} -> {tgt_p.name} => {out_p.name}")
        if not src_p.exists() or not tgt_p.exists():
            msg = f"Fichier manquant (src={src_p.exists()}, tgt={tgt_p.exists()})"
            print(f"  ❌ SKIP/ERR: {msg}")
            results.append({"id": job_id, "status": "error", "error": msg})
            continue

        cfg = RetargetConfig(
            auto_map=True,
            use_virtual_cages=True,
            use_surface_markers=True,
            use_ransac=True,
            use_temporal_prior=True,
            smoothing_factor=0.35,
            use_foot_lock=use_foot_lock,
            use_joint_limits=False,
        )
        try:
            rep = Retargeter(config=cfg).retarget(str(src_p), str(tgt_p), str(out_p))
            rec = rep.to_dict()
            rec["id"] = job_id
            rec["status"] = "ok"
            results.append(rec)
            print(
                f"  ✅ OK: {rep.n_frames} frames @ {rep.fps:.1f} FPS | "
                f"kind={rep.source_kind} | matched={rep.matched_bones_count}/{rep.target_bones_count} | "
                f"time={rep.elapsed_seconds:.2f}s ({rep.ms_per_frame:.2f} ms/f) | "
                f"foot_lock={rep.foot_lock.applied}"
            )
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"  ❌ FAILED: {exc}\n{tb}")
            results.append({
                "id": job_id,
                "source_path": str(src_p),
                "target_path": str(tgt_p),
                "output_path": str(out_p),
                "status": "error",
                "error": str(exc),
            })

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    ok_cnt = sum(1 for r in results if r["status"] == "ok")
    print(f"\n=== Résumé : {ok_cnt}/{len(results)} transferts réussis -> {summary_path} ===")
    return {"ok": ok_cnt, "total": len(results), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Matrice d'évaluation multi-formats mark-target")
    parser.add_argument("--only", nargs="*", default=None, help="Exécuter uniquement certains IDs de tâches")
    args = parser.parse_args()
    run_matrix(only_ids=args.only)
