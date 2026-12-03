"""CLI Simplifiée et Moderne pour mark-target
===========================================
Interface universelle en ligne de commande :
- target <source> <target> : Retargeting direct 3D-vers-3D (.bvh/.glb/.gltf/.vrm/.pk -> .glb/.vrm/.bvh)
- target batch <src_dir> <target> : Traitement par lot studio d'un dossier d'animations
- target demo              : Démonstration instantanée 1-clic (a_out_precise.bvh -> clara.glb)
- target view              : Ouvre l'observateur 3D interactif WebGL dans le navigateur
- target bench             : Lance le benchmark scientifique réel (CPU SVD, FPS, RANSAC, SQUAD)
- target eval              : Lance l'évaluation qualité scientifique (/100 pts)
- target map               : Gestion/inspection des mappings JSON par parties anatomiques
- target test              : Lance la suite de tests automatisés (pytest)
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


def infer_format(path_str: str, is_source: bool = False) -> str:
    """Déduit automatiquement le type de format à partir de l'extension de fichier."""
    ext = Path(path_str).suffix.lower()
    if ext == ".bvh":
        return "bvh"
    if ext == ".pk":
        if not is_source:
            raise ValueError("Le format '.pk' n'est supporté qu'en source d'animation.")
        return "pk"
    if ext in (".glb", ".gltf"):
        return "mixamo"
    if ext == ".vrm":
        return "vrm"
    raise ValueError(
        f"Extension inconnue '{ext}' pour '{path_str}'. "
        "Formats supportés : .bvh, .glb, .gltf, .vrm, .pk (source) / .glb, .gltf, .vrm, .bvh (cible)."
    )


def cmd_retarget(args, extra_args: list[str] | None = None):
    """Exécute le retargeting en inférant les formats et en appliquant les paramètres optimaux."""
    source_path = args.source
    target_path = args.target

    if not os.path.exists(source_path):
        print(f"❌ Erreur : Fichier source introuvable : '{source_path}'")
        sys.exit(1)
    if not os.path.exists(target_path):
        print(f"❌ Erreur : Fichier cible introuvable : '{target_path}'")
        sys.exit(1)

    try:
        source_type = args.source_type or infer_format(source_path, is_source=True)
        target_type = args.target_type or infer_format(target_path, is_source=False)
    except ValueError as err:
        print(f"❌ Erreur : {err}")
        sys.exit(1)

    if args.output:
        output_path = args.output
    else:
        src_stem = Path(source_path).stem
        tgt_obj = Path(target_path)
        output_path = str(tgt_obj.with_name(f"{tgt_obj.stem}_{src_stem}_retargeted{tgt_obj.suffix}"))

    print("=" * 70)
    print("🚀 MARK-TARGET : RETARGETING UNIVERSEL EN COURS")
    print("=" * 70)
    print(f"📁 Source       : {source_path} (format: {source_type})")
    print(f"📁 Cible        : {target_path} (format: {target_type})")
    print(f"🎯 Sortie       : {output_path}")
    map_info = f", map={args.custom_mapping}" if getattr(args, "custom_mapping", None) else ""
    print(
        f"⚡ Paramètres   : auto-map={not args.no_automap}, cages={not args.no_cages}, "
        f"ransac={not args.no_ransac}, temporal={not args.no_temporal}, "
        f"foot-lock={not args.no_foot_lock}, smoothing={args.smoothing}{map_info}"
    )
    print("-" * 70)
    sys.stdout.flush()

    from mark_target.retargeting.pipeline import RetargetConfig, Retargeter

    cfg = RetargetConfig(
        auto_map=not args.no_automap,
        use_virtual_cages=not args.no_cages,
        use_ransac=not args.no_ransac,
        use_temporal_prior=not args.no_temporal,
        smoothing_factor=args.smoothing,
        use_foot_lock=not args.no_foot_lock,
        use_umeyama=bool(getattr(args, "umeyama", False)),
        use_joint_limits=bool(getattr(args, "joint_limits", False)),
        custom_mapping=getattr(args, "custom_mapping", None),
    )

    try:
        report = Retargeter(config=cfg).retarget(
            source_path=source_path,
            target_path=target_path,
            output_path=output_path,
            source_type=source_type,
            target_type=target_type,
        )
        if getattr(args, "report_json", None):
            with open(args.report_json, "w", encoding="utf-8") as f:
                json.dump(report.to_dict(), f, indent=2)
            print(f"📄 Rapport JSON exporté : {args.report_json}")

        print("=" * 70)
        print(f"✅ SUCCÈS ! Animation générée dans : {output_path}")
        print(
            f"   ({report.n_frames} frames @ {report.fps:.1f} FPS, "
            f"{report.matched_bones_count}/{report.target_bones_count} os, "
            f"{report.ms_per_frame:.2f} ms/frame)"
        )
        print("=" * 70)
        if args.view:
            cmd_view(args)
    except KeyboardInterrupt:
        print("\n🛑 Opération interrompue par l'utilisateur.")
        sys.exit(130)
    except Exception as exc:
        print(f"❌ Échec du retargeting : {exc}")
        sys.exit(1)


def cmd_batch(args):
    """Traitement par lot studio d'un dossier ou motif d'animations vers un modèle cible."""
    from mark_target.retargeting.pipeline import RetargetConfig, Retargeter

    src_pattern = args.source_dir
    recursive = bool(getattr(args, "recursive", False))
    fail_fast = bool(getattr(args, "fail_fast", False))
    exts = ("*.bvh", "*.glb", "*.gltf", "*.vrm", "*.pk")
    base_dir = Path(src_pattern) if os.path.isdir(src_pattern) else None

    if base_dir is not None:
        files_set = set()
        for ext in exts:
            it = base_dir.rglob(ext) if recursive else base_dir.glob(ext)
            files_set.update(str(p) for p in it if p.is_file())
        files = sorted(files_set)
    else:
        files = sorted(glob.glob(src_pattern, recursive=recursive))

    if not files:
        print(f"❌ Aucune animation trouvée pour : {src_pattern}")
        sys.exit(1)
    if not os.path.exists(args.target):
        print(f"❌ Modèle cible introuvable : {args.target}")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tgt_obj = Path(args.target)

    cfg = RetargetConfig(
        auto_map=True,
        use_virtual_cages=True,
        use_ransac=True,
        use_temporal_prior=True,
        smoothing_factor=args.smoothing,
        use_foot_lock=not args.no_foot_lock,
        use_joint_limits=args.joint_limits,
        custom_mapping=args.custom_mapping,
    )
    engine = Retargeter(config=cfg)
    reports = []
    failures = []
    used_outputs = set()

    print(f"🚀 Traitement par lot de {len(files)} animations vers {args.target}...")
    for src in files:
        if os.path.abspath(src) == os.path.abspath(args.target):
            continue
        src_p = Path(src)
        if base_dir is not None and recursive:
            rel_parent = src_p.parent.relative_to(base_dir)
            sub_out_dir = out_dir / rel_parent
            sub_out_dir.mkdir(parents=True, exist_ok=True)
        else:
            sub_out_dir = out_dir

        cand_out = sub_out_dir / f"{tgt_obj.stem}_{src_p.stem}{tgt_obj.suffix}"
        if str(cand_out) in used_outputs:
            idx = 2
            while str(sub_out_dir / f"{tgt_obj.stem}_{src_p.stem}_{idx}{tgt_obj.suffix}") in used_outputs:
                idx += 1
            cand_out = sub_out_dir / f"{tgt_obj.stem}_{src_p.stem}_{idx}{tgt_obj.suffix}"
        used_outputs.add(str(cand_out))

        try:
            rep = engine.retarget(src, args.target, str(cand_out))
            reports.append(rep.to_dict())
            print(f"  ✅ {src_p.name} -> {cand_out.name} ({rep.n_frames} frames, {rep.ms_per_frame:.2f} ms/f)")
        except Exception as exc:
            failures.append({"source": src, "error": str(exc)})
            print(f"  ❌ {src_p.name} : {exc}")
            if fail_fast:
                sys.exit(1)

    if args.summary_json:
        payload = {"reports": reports, "failures": failures}
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"📄 Résumé batch exporté : {args.summary_json}")

    if failures:
        print(f"⚠️  {len(failures)} animation(s) en échec sur {len(files)}.")
        sys.exit(1)


def cmd_demo(args):
    """Lance la démonstration rapide 1-clic."""
    print("🚀 Lancement de la démonstration 1-clic...")
    repo_quickstart = Path(__file__).resolve().parents[2] / "examples" / "quickstart.py"
    try:
        if repo_quickstart.is_file():
            ret = subprocess.run([sys.executable, str(repo_quickstart)])
            if ret.returncode == 0:
                if not args.no_view:
                    cmd_view(args)
            else:
                sys.exit(ret.returncode)
        else:
            from mark_target.retargeting.pipeline import RetargetConfig, Retargeter, resolve_sample_path

            src = resolve_sample_path("a_out_precise.bvh")
            tgt = resolve_sample_path("clara.glb")
            if not os.path.exists(src) or not os.path.exists(tgt):
                print(f"❌ Assets de démonstration introuvables : source='{src}', cible='{tgt}'")
                sys.exit(1)
            obs_json = os.path.join(os.path.dirname(__file__), "visualizer", "marker_observations.json")
            out_glb = os.path.abspath("clara_animated.glb")
            rep = Retargeter(RetargetConfig(smoothing_factor=0.35, use_foot_lock=True, export_observer_json=obs_json)).retarget(
                src, tgt, out_glb
            )
            print(f"✅ Démonstration terminée -> {rep.output_path} ({rep.n_frames} frames, {rep.ms_per_frame:.2f} ms/f)")
            if not args.no_view:
                cmd_view(args)
    except KeyboardInterrupt:
        print("\n🛑 Démonstration interrompue.")
        sys.exit(130)


def cmd_view(args=None):
    """Ouvre le visualiseur 3D WebGL dans le navigateur (avec option serveur local anti-CORS)."""
    viewer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "visualizer", "marker_viewer.html"))
    if not os.path.exists(viewer_path):
        print(f"❌ Visualiseur introuvable : {viewer_path}")
        return

    serve = getattr(args, "serve", False) if args else False
    port = getattr(args, "port", 8080) if args else 8080

    if serve:
        import http.server
        import socket
        import socketserver
        import threading

        project_root = os.path.dirname(os.path.abspath(__file__))

        class DiscretHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=project_root, **kw)

            def log_message(self, format, *a):
                pass

        for test_port in range(port, port + 50):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", test_port)) != 0:
                    port = test_port
                    break

        server = socketserver.ThreadingTCPServer(("127.0.0.1", port), DiscretHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        url = f"http://localhost:{port}/visualizer/marker_viewer.html"
        print("=" * 70)
        print(f"🌐 SERVEUR HTTP LOCAL ACTIF (Anti-CORS) : http://localhost:{port}")
        print(f"🔭 Ouverture du visualiseur 3D WebGL : {url}")
        print("=" * 70)
        webbrowser.open(url)
        print("ℹ️  Le serveur reste actif en arrière-plan. Appuyez sur Ctrl+C pour quitter.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Arrêt du serveur local.")
            server.shutdown()
    else:
        url = f"file:///{viewer_path.replace(os.sep, '/')}"
        print(f"🔭 Ouverture du visualiseur 3D : {url}")
        webbrowser.open(url)


def cmd_map(args):
    """Gestion, génération et inspection des mappings par parties anatomiques."""
    if not hasattr(args, "map_action") or not args.map_action:
        print("Usage: target map {dump,inspect,list} ...")
        return

    from mark_target.mappings.part_mapper import (
        dump_template_for_asset,
        extract_bones_from_asset,
        inspect_coverage,
        load_part_mapping,
    )
    from mark_target.mappings.registry import MappingRegistry

    if args.map_action == "dump":
        out = dump_template_for_asset(args.asset, output_path=args.output)
        print("=" * 70)
        print("✅ Template JSON de mapping généré avec succès :")
        print(f"📄 {out}")
        print("=" * 70)
        print("💡 Vous pouvez éditer les correspondances par parties anatomiques dans ce fichier")
        print(f"   puis l'utiliser avec : target <source> {args.asset} --map {out}")

    elif args.map_action == "inspect":
        bones = extract_bones_from_asset(args.asset)
        custom_map = None
        if getattr(args, "custom_mapping", None):
            custom_map = load_part_mapping(args.custom_mapping)

        rep = inspect_coverage(bones, custom_map=custom_map)
        print("=" * 70)
        print(f"🔍 DIAGNOSTIC DE COUVERTURE ANATOMIQUE : {args.asset}")
        if getattr(args, "custom_mapping", None):
            print(f"📄 Mapping appliqué : {args.custom_mapping}")
        print("=" * 70)
        print(f"📊 Os détectés dans l'asset : {rep['total_bones_in_asset']}")
        print(f"🎯 Os standards appariés  : {rep['total_mapped_bones']} / {rep['total_standard_bones']} ({rep['global_coverage_pct']}%)")
        print("-" * 70)
        for part_name, pinfo in rep["parts"].items():
            stat_icon = "🟢 OK     " if pinfo["status"] == "OK" else ("🟡 PARTIEL" if pinfo["status"] == "PARTIAL" else "🔴 ABSENT ")
            print(f"  {stat_icon} | {part_name:<11} : {pinfo['matched_count']:>2}/{pinfo['total']:<2} os ({pinfo['coverage_pct']:>5.1f}%)")
            if pinfo["missing"] and len(pinfo["missing"]) <= 5:
                print(f"              └─ Manquants : {', '.join(pinfo['missing'])}")
        print("=" * 70)

    elif args.map_action == "list":
        profiles = MappingRegistry.list_profiles()
        print("=" * 70)
        print("📚 PROFILS DE MAPPING INTÉGRÉS DISPONIBLES :")
        print("=" * 70)
        for prof in profiles:
            path = MappingRegistry.resolve_profile_path(prof)
            print(f"  • {prof:<25} -> {path}")
        print("-" * 70)
        print("💡 Vous pouvez les utiliser directement avec : target source.bvh target.glb --map <nom_profil>")
        print("=" * 70)


def cmd_bench(args=None):
    """Lance le banc d'évaluation comparatif réel."""
    try:
        ret = subprocess.run([sys.executable, "-m", "mark_target.benchmark.run_comparative_benchmark"])
        sys.exit(ret.returncode)
    except KeyboardInterrupt:
        print("\n🛑 Benchmark interrompu.")
        sys.exit(130)


def cmd_test(args=None):
    """Lance la suite complète de tests unitaires et d'intégration."""
    print("🧪 Exécution de la suite complète de tests (pytest)...")
    tests_dir = Path(__file__).resolve().parents[2] / "tests"
    target_tests = str(tests_dir) if tests_dir.is_dir() else "tests/"
    try:
        ret = subprocess.run([sys.executable, "-m", "pytest", target_tests, "-v"])
        sys.exit(ret.returncode)
    except KeyboardInterrupt:
        print("\n🛑 Tests interrompus.")
        sys.exit(130)


def cmd_eval(args):
    """Lance le banc d'évaluation scientifique de la qualité du retargeting."""
    from mark_target.benchmark.quality_evaluator import RetargetQualityEvaluator
    from mark_target.retargeting.pipeline import resolve_sample_path
    source = resolve_sample_path(args.source or "a_out_precise.bvh")
    target = resolve_sample_path(args.target or "clara.glb")

    if not os.path.exists(source):
        print(f"❌ Erreur : Fichier source introuvable : '{source}'")
        sys.exit(1)
    if not os.path.exists(target):
        print(f"❌ Erreur : Fichier cible introuvable : '{target}'")
        sys.exit(1)

    print("⏳ Exécution de l'évaluation scientifique de la qualité en cours...")
    sys.stdout.flush()
    try:
        card = RetargetQualityEvaluator.evaluate(
            source_path=source,
            target_path=target,
            run_stress_tests=not args.no_stress,
        )
        print(card.format_console())

        md_path = args.export_md or "RETARGET_QUALITY_REPORT.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(card.to_markdown())
        print(f"📄 Rapport Markdown complet généré : {md_path}")

        if args.export_json:
            with open(args.export_json, "w", encoding="utf-8") as f:
                json.dump(card.to_dict(), f, indent=2)
            print(f"📦 Données JSON exportées dans : {args.export_json}")
    except KeyboardInterrupt:
        print("\n🛑 Évaluation interrompue.")
        sys.exit(130)


def build_parser() -> argparse.ArgumentParser:
    """Construit et retourne le parseur CLI principal."""
    parser = argparse.ArgumentParser(
        prog="target",
        description="Moteur Universel de Retargeting d'Animation 3D (100% CPU en forme fermée SVD).",
    )
    subparsers = parser.add_subparsers(dest="command", help="Commandes disponibles")

    # 1. retarget
    p_retarget = subparsers.add_parser("retarget", help="Transfère une animation source vers un avatar 3D")
    p_retarget.add_argument("source", help="Fichier source d'animation (.bvh, .glb, .gltf, .vrm, .pk)")
    p_retarget.add_argument("target", help="Avatar 3D cible (.glb, .gltf, .vrm, .bvh)")
    p_retarget.add_argument("-o", "--output", default=None, help="Chemin du fichier de sortie")
    p_retarget.add_argument("-m", "--map", "--mapping", dest="custom_mapping", default=None, help="Fichier JSON ou profil de mapping")
    p_retarget.add_argument("--source-type", choices=["bvh", "mixamo", "glb", "gltf", "vrm", "pk"], default=None)
    p_retarget.add_argument("--target-type", choices=["mixamo", "glb", "gltf", "vrm", "bvh"], default=None)
    p_retarget.add_argument("--smoothing", type=float, default=0.35, help="Facteur de lissage SQUAD (défaut: 0.35)")
    p_retarget.add_argument("--no-automap", action="store_true", help="Désactive l'auto-mapping et l'alignement A-Pose/T-Pose")
    p_retarget.add_argument("--no-cages", action="store_true", help="Désactive la génération de cages 4 marqueurs")
    p_retarget.add_argument("--no-temporal", action="store_true", help="Désactive le verrouillage temporel S3")
    p_retarget.add_argument("--no-ransac", action="store_true", help="Désactive le filtre robuste RANSAC")
    p_retarget.add_argument("--no-foot-lock", action="store_true", help="Désactive le verrouillage analytique des pieds au sol")
    p_retarget.add_argument("--umeyama", action="store_true", help="Active l'absorption d'échelle Umeyama")
    p_retarget.add_argument("--joint-limits", action="store_true", help="Active les limites biomécaniques Swing-Twist")
    p_retarget.add_argument("--report-json", default=None, help="Exporte un rapport JSON détaillé")
    p_retarget.add_argument("-v", "--view", action="store_true", help="Ouvre le visualiseur 3D dès la fin du retargeting")

    # 2. batch
    p_batch = subparsers.add_parser("batch", help="Traite un dossier ou motif d'animations vers un modèle cible")
    p_batch.add_argument("source_dir", help="Dossier ou motif glob (.bvh, .glb, .vrm, .pk)")
    p_batch.add_argument("target", help="Modèle cible (.glb, .gltf, .vrm, .bvh)")
    p_batch.add_argument("-o", "--output-dir", default="retargeted_batch", help="Dossier de sortie")
    p_batch.add_argument("-m", "--map", "--mapping", dest="custom_mapping", default=None)
    p_batch.add_argument("--smoothing", type=float, default=0.35)
    p_batch.add_argument("--no-foot-lock", action="store_true")
    p_batch.add_argument("--joint-limits", action="store_true")
    p_batch.add_argument("--recursive", action="store_true", help="Parcours récursif des sous-dossiers")
    p_batch.add_argument("--fail-fast", action="store_true", help="Stoppe dès la première erreur")
    p_batch.add_argument("--summary-json", default=None)
    p_batch.set_defaults(func=cmd_batch)

    # 3. demo
    p_demo = subparsers.add_parser("demo", help="Lance la démonstration en 1 clic sur les assets locaux")
    p_demo.add_argument("--no-view", action="store_true", help="Ne pas ouvrir le navigateur à la fin")
    p_demo.set_defaults(func=cmd_demo)

    # 4. view
    p_view = subparsers.add_parser("view", help="Ouvre le visualiseur WebGL 3D dans le navigateur")
    p_view.add_argument("--serve", action="store_true", help="Lance un serveur HTTP local pour éliminer les restrictions CORS")
    p_view.add_argument("--port", type=int, default=8080, help="Port du serveur HTTP local (défaut: 8080)")
    p_view.set_defaults(func=cmd_view)

    # 5. bench
    p_bench = subparsers.add_parser("bench", help="Lance le benchmark scientifique mesuré sur CPU")
    p_bench.set_defaults(func=cmd_bench)

    # 6. test
    p_test = subparsers.add_parser("test", help="Lance la suite de tests unitaires (pytest)")
    p_test.set_defaults(func=cmd_test)

    # 7. eval
    p_eval = subparsers.add_parser("eval", help="Lance l'évaluation scientifique de la qualité cinématique (/100 pts)")
    p_eval.add_argument("source", nargs="?", default="a_out_precise.bvh", help="Fichier source (défaut: a_out_precise.bvh)")
    p_eval.add_argument("target", nargs="?", default="clara.glb", help="Avatar cible (défaut: clara.glb)")
    p_eval.add_argument("--export-md", default="RETARGET_QUALITY_REPORT.md", help="Chemin du rapport Markdown")
    p_eval.add_argument("--export-json", default=None, help="Chemin d'export JSON des métriques")
    p_eval.add_argument("--no-stress", action="store_true", help="Désactive les stress-tests de perturbations")
    p_eval.set_defaults(func=cmd_eval)

    # 8. map
    p_map = subparsers.add_parser("map", help="Gestion et diagnostic des mappings JSON par parties anatomiques")
    sp_map = p_map.add_subparsers(dest="map_action", help="Action sur les mappings")

    p_map_dump = sp_map.add_parser("dump", help="Génère un template JSON de mapping à partir d'un asset 3D")
    p_map_dump.add_argument("asset", help="Fichier 3D modèle (.glb, .vrm, .bvh)")
    p_map_dump.add_argument("-o", "--output", default=None)

    p_map_inspect = sp_map.add_parser("inspect", help="Vérifie la couverture anatomique d'un modèle")
    p_map_inspect.add_argument("asset", help="Fichier 3D modèle (.glb, .vrm, .bvh)")
    p_map_inspect.add_argument("-m", "--map", "--mapping", dest="custom_mapping", default=None)

    sp_map.add_parser("list", help="Liste les profils de mapping prédéfinis intégrés")
    p_map.set_defaults(func=cmd_map)
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")
    valid_subcommands = {"retarget", "batch", "demo", "view", "bench", "test", "eval", "map"}
    is_help_only = len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help")
    has_subcmd = any(arg in valid_subcommands for arg in sys.argv[1:])

    if len(sys.argv) > 1 and not has_subcmd and not is_help_only:
        sys.argv.insert(1, "retarget")

    parser = build_parser()
    args, unknown = parser.parse_known_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "retarget":
        cmd_retarget(args, extra_args=unknown)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
