"""Script outil pour générer un modèle humain Mixamo 65 os procédural (.glb)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mark_target.benchmark.procedural_character_generator import build_procedural_mixamo_character


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "generated_mixamo"
    out_dir.mkdir(parents=True, exist_ok=True)
    character = build_procedural_mixamo_character(
        name="MixamoStylizedHuman65_Static",
        height_m=1.76,
        use_mixamo_prefix=True,
    )
    glb_out = character.export_glb(str(out_dir / "MixamoStylizedHuman65_Static.glb"), include_skin=True)
    print("=== Personnage 3D Stylisé Mixamo (65 os) — Sortie GLB ===")
    print(f"Nom du modèle     : {character.name}")
    print(f"Nombre d'os       : {len(character.skeleton.ordered_bones)}")
    print(f"Maillage généré   : {len(character.vertices)} sommets | {len(character.faces)} triangles")
    print(f"Export glTF (.glb): {glb_out} ({os.path.getsize(glb_out) / 1024.0:.1f} Ko)")


if __name__ == "__main__":
    main()
