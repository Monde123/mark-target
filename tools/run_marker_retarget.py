"""
Script CLI Universel de Retargeting par Marqueurs
==================================================
Permet d'exécuter la méthode des marqueurs de façon découplée et robuste :
- Sources supportées : .pk (HybrIK/SMPL-X), .bvh, .glb/.gltf, .vrm
- Cibles supportées  : .glb/.gltf, .vrm, .bvh
- Délègue au moteur unifié `Retargeter` (SVD Kabsch-Umeyama, RANSAC,
  mémoire temporelle S3/so(3), lissage SQUAD C2, Foot-Lock IK 2-os)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mark_target.retargeting.pipeline import RetargetConfig, Retargeter


def main():
    parser = argparse.ArgumentParser(description="Retargeting universel par marqueurs 3D.")
    parser.add_argument("--source", required=True, help="Chemin vers le fichier source (.pk, .bvh, .glb, .gltf, .vrm)")
    parser.add_argument("--source-type", choices=["pk", "bvh", "mixamo", "glb", "gltf", "vrm"], required=True, help="Format source")
    parser.add_argument("--target", required=True, help="Chemin vers le modèle cible (.glb, .gltf, .vrm, .bvh)")
    parser.add_argument("--target-type", choices=["mixamo", "glb", "gltf", "vrm", "bvh"], required=True, help="Format cible")
    parser.add_argument("--output", required=True, help="Chemin de sortie pour l'animation")
    parser.add_argument("--root-x-degrees", type=float, default=0.0, help="Correction axiale X sur le root")
    parser.add_argument("--custom-mapping", type=str, default=None, help="Chemin vers un fichier JSON de mapping personnalise ou nom de profil")
    parser.add_argument("--auto-map", action="store_true", default=False, help="Active l'identification automatique et l'alignement via l'ossature tampon canonique")
    parser.add_argument("--use-temporal-prior", action="store_true", default=False, help="Active le moteur d'état temporel récursif (t-1 -> t) anti-occlusion")
    parser.add_argument("--use-umeyama", action="store_true", default=False, help="Active le solveur Kabsch-Umeyama avec absorption d'échelle uniforme")
    parser.add_argument("--smoothing-factor", type=float, default=0.0, help="Facteur de lissage temporel Bezier/SQUAD (0.0=aucun, 0.35=recommande)")
    parser.add_argument("--use-ransac", action="store_true", default=False, help="Active le filtrage robuste RANSAC contre les occlusions et marqueurs aberrants")
    parser.add_argument("--max-strain", type=float, default=None, help="Seuil d'énergie de déformation Green-Lagrange max tolérable avant fallback")
    parser.add_argument("--unit", choices=["m", "cm", "inch"], default=None, help="Unité déclarée du BVH.")
    parser.add_argument("--up-axis", choices=["Y", "Z"], default=None)
    parser.add_argument("--handedness", choices=["right", "left"], default=None)
    parser.add_argument("--use-virtual-cages", action="store_true", default=False, help="Cages tétraédriques rigides 4 marqueurs")
    parser.add_argument("--no-surface-markers", action="store_true", default=False, help="Désactive l'extraction FPS de surface sur les sources .glb/.vrm")
    parser.add_argument("--use-foot-lock", action="store_true", default=False, help="Active le verrouillage analytique des pieds au sol (Foot-Plant 2-Bone IK)")
    parser.add_argument("--no-foot-lock", action="store_true", default=False, help="Désactive le verrouillage analytique des pieds au sol")
    parser.add_argument("--use-joint-limits", action="store_true", default=False, help="Active les bornes biomécaniques Swing-Twist")
    parser.add_argument("--view-markers", action="store_true", default=False, help="Ouvrir le visualiseur 3D")
    parser.add_argument("--export-observer-json", type=str, default=None, help="Exporter diagnostic JSON pour Three.js")
    parser.add_argument("--report-json", type=str, default=None, help="Exporter le rapport d'exécution JSON")
    parser.add_argument("--ignore", default="", help="Os séparés par des virgules à laisser au repos.")
    args = parser.parse_args()

    ignored = tuple(item.strip() for item in args.ignore.split(",") if item.strip())
    obs_json = args.export_observer_json
    if args.view_markers and not obs_json:
        obs_json = str(_SRC / "mark_target" / "visualizer" / "marker_observations.json")

    foot_lock_enabled = args.use_foot_lock and not args.no_foot_lock

    cfg = RetargetConfig(
        auto_map=args.auto_map or (args.custom_mapping is not None),
        use_virtual_cages=args.use_virtual_cages,
        use_surface_markers=not args.no_surface_markers,
        use_umeyama=args.use_umeyama,
        use_ransac=args.use_ransac,
        max_strain=args.max_strain,
        use_temporal_prior=args.use_temporal_prior,
        smoothing_factor=args.smoothing_factor,
        use_joint_limits=args.use_joint_limits,
        use_foot_lock=foot_lock_enabled,
        root_x_degrees=args.root_x_degrees,
        custom_mapping=args.custom_mapping,
        ignored_bones=ignored,
        unit=args.unit,
        up_axis=args.up_axis,
        handedness=args.handedness,
        export_observer_json=obs_json,
    )

    print(f"[mark-target] Chargement & résolution ({args.source_type} -> {args.target_type})...")
    engine = Retargeter(config=cfg)
    report = engine.retarget(
        source_path=args.source,
        target_path=args.target,
        output_path=args.output,
        source_type=args.source_type,
        target_type=args.target_type,
    )

    print(
        f"[mark-target] Succès ! {report.n_frames} frames sur {report.matched_bones_count}/{report.target_bones_count} os "
        f"({report.ms_per_frame:.2f} ms/frame | {report.solve_fps:.0f} FPS) -> {report.output_path}"
    )
    if report.foot_lock.applied:
        print(
            f"[mark-target] Foot-Lock 2-Bone IK : slide {report.foot_lock.slide_before_mm_s:.1f} -> "
            f"{report.foot_lock.slide_after_mm_s:.1f} mm/s"
        )
    if report.observer_json_path:
        print(f"[mark-target] Diagnostic 3D exporté vers {report.observer_json_path}")

    if args.report_json:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"[mark-target] Rapport JSON écrit : {args.report_json}")

    if args.view_markers:
        import webbrowser
        viewer_html = str((_SRC / "mark_target" / "visualizer" / "marker_viewer.html").resolve())
        webbrowser.open(f"file:///{viewer_html.replace(os.sep, '/')}")


if __name__ == "__main__":
    main()
