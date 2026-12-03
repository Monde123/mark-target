"""
MarkTarget - Quickstart Script
==============================
Démonstration de transfert cinématique ultra-rapide par cages tétraédriques rigides (4 marqueurs)
et système d'observation / diagnostic 3D via l'API unifiée `Retargeter`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def run_quickstart():
    print("=" * 70)
    print("🚀 MARKTARGET : TRANSFERT DE MOUVEMENT PAR CAGES DE MARQUEURS 3D")
    print("=" * 70)

    from mark_target.retargeting.pipeline import RetargetConfig, Retargeter, resolve_sample_path

    source_bvh = resolve_sample_path("a_out_precise.bvh")
    target_glb = resolve_sample_path("clara.glb")
    out_dir = _ROOT / "datasets" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_glb = str(out_dir / "quickstart_clara_animated.glb")
    observer_json = str(_SRC / "mark_target" / "visualizer" / "marker_observations.json")

    for path, desc in [(source_bvh, "Source BVH"), (target_glb, "Modèle cible GLB")]:
        if not os.path.exists(path):
            print(f"❌ Erreur : Fichier requis introuvable : '{path}' ({desc})")
            return

    config = RetargetConfig(
        auto_map=True,
        use_virtual_cages=True,
        use_ransac=True,
        use_temporal_prior=True,
        smoothing_factor=0.35,
        use_foot_lock=True,
        export_observer_json=observer_json,
    )
    engine = Retargeter(config=config)
    report = engine.retarget(
        source_path=source_bvh,
        target_path=target_glb,
        output_path=output_glb,
    )

    file_size_mb = os.path.getsize(output_glb) / (1024 * 1024)
    print("-" * 70)
    print("✅ TRANSFERT RÉUSSI AVEC RIGIDITÉ ET BIND POSE EXACTS !")
    print(f"⏱️  Temps total de calcul : {report.elapsed_seconds:.3f} s ({report.n_frames} frames)")
    print(f"⚡ Vitesse moyenne         : {report.ms_per_frame:.2f} ms/frame ({report.solve_fps:.0f} FPS)")
    print(f"📦 Fichier GLB généré     : {output_glb} ({file_size_mb:.2f} Mo)")
    print(f"🦴 Articulations appariées : {report.matched_bones_count} / {report.target_bones_count} os")
    print(f"🔭 Données d'observation  : {observer_json}")
    print("=" * 70)


if __name__ == "__main__":
    run_quickstart()
