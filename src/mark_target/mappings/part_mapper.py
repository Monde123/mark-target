"""Module mappings.part_mapper
===========================
Moteur de mapping modulaire par parties anatomiques de modèles 3D (MVP).
Organise les correspondances d'os en groupes corporels intuitifs (torse, tête, membres, mains)
et offre la génération, l'inspection et la sérialisation de fichiers de mapping déclaratifs JSON.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

from mark_target.mappings.standard_humanoid import (
    STANDARD_HUMANOID_BONES,
)
from mark_target.mappings.auto_mapper import AutoBoneIdentifier


# Spécification canonique des 8 groupes anatomiques (55 os standards)
BODY_PARTS_SPEC: Dict[str, List[str]] = {
    "torso": [
        "Hips",
        "Spine",
        "Spine1",
        "Spine2",
    ],
    "head": [
        "Neck",
        "Head",
        "Jaw",
        "LeftEye",
        "RightEye",
    ],
    "left_arm": [
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
    ],
    "right_arm": [
        "RightShoulder",
        "RightArm",
        "RightForeArm",
        "RightHand",
    ],
    "left_leg": [
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
    ],
    "right_leg": [
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToeBase",
    ],
    "left_hand": [
        "LeftHandThumb1", "LeftHandThumb2", "LeftHandThumb3",
        "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3",
        "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3",
        "LeftHandRing1", "LeftHandRing2", "LeftHandRing3",
        "LeftHandPinky1", "LeftHandPinky2", "LeftHandPinky3",
    ],
    "right_hand": [
        "RightHandThumb1", "RightHandThumb2", "RightHandThumb3",
        "RightHandIndex1", "RightHandIndex2", "RightHandIndex3",
        "RightHandMiddle1", "RightHandMiddle2", "RightHandMiddle3",
        "RightHandRing1", "RightHandRing2", "RightHandRing3",
        "RightHandPinky1", "RightHandPinky2", "RightHandPinky3",
    ],
}

# Table inverse : standard_bone -> nom de partie
BONE_TO_PART: Dict[str, str] = {
    bone: part
    for part, bones in BODY_PARTS_SPEC.items()
    for bone in bones
}

STANDARD_SET = set(STANDARD_HUMANOID_BONES)


def load_part_mapping(source: Union[str, Path, Dict[str, Any]]) -> Dict[str, str]:
    """
    Charge et normalise un mapping depuis un fichier JSON ou un dictionnaire Python.
    Supporte à la fois :
      1. Le format hiérarchique par parties : {"parts": {"torso": {"Hips": "pelvis", ...}}}
      2. Le format à plat : {"pelvis": "Hips", "spine_01": "Spine"} ou {"Hips": "pelvis"}
      3. Le conteneur générique : {"mapping": { ... }}

    Retourne toujours un dictionnaire normalisé : {nom_os_modele: nom_os_standard}.
    """
    if isinstance(source, (str, Path)):
        file_path = str(source)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Fichier de mapping introuvable : {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif isinstance(source, dict):
        data = source
    else:
        raise TypeError(f"Source de mapping non valide (reçu {type(source)})")

    model_to_standard: Dict[str, str] = {}

    # Format 1 : Hiérarchique par parties ("parts")
    if isinstance(data, dict) and "parts" in data and isinstance(data["parts"], dict):
        for part_name, part_dict in data["parts"].items():
            if not isinstance(part_dict, dict):
                continue
            for k, v in part_dict.items():
                if v is None:
                    continue
                k_str = str(k).strip()
                v_str = str(v).strip()
                if not k_str or not v_str:
                    continue
                
                # Détermine qui est l'os standard et qui est l'os du modèle
                if k_str in STANDARD_SET:
                    std_bone = k_str
                    model_bone = v_str
                elif v_str in STANDARD_SET:
                    std_bone = v_str
                    model_bone = k_str
                else:
                    # Si aucun n'est dans STANDARD_SET, k est standard (selon structure de la partie)
                    std_bone = k_str
                    model_bone = v_str

                model_to_standard[model_bone] = std_bone
        return model_to_standard

    # Format 2 : Conteneur sous clé "mapping"
    if isinstance(data, dict) and "mapping" in data and isinstance(data["mapping"], dict):
        raw_map = data["mapping"]
    elif isinstance(data, dict):
        # Format 3 : Dictionnaire plat direct
        raw_map = {k: v for k, v in data.items() if not str(k).startswith(("_", "$"))}
    else:
        raise ValueError(f"Contenu de mapping non reconnu : {type(data)}")

    for k, v in raw_map.items():
        if v is None:
            continue
        k_str = str(k).strip()
        v_str = str(v).strip()
        if not k_str or not v_str:
            continue

        if k_str in STANDARD_SET:
            model_to_standard[v_str] = k_str
        elif v_str in STANDARD_SET:
            model_to_standard[k_str] = v_str
        else:
            # Sans certitude, convention mark-target : model -> standard
            model_to_standard[k_str] = v_str

    return model_to_standard


def structure_flat_mapping(
    flat_map: Dict[str, str],
    model_name: str = "custom_model",
    unmapped_bones: Optional[List[str]] = None,
    description: str = "",
) -> Dict[str, Any]:
    """
    Structure un dictionnaire plat {model_bone: standard_bone} en document JSON complet
    organisé selon les 8 parties anatomiques canoniques.
    """
    # Inversion : standard_bone -> model_bone
    std_to_model: Dict[str, str] = {}
    for model_bone, std_bone in flat_map.items():
        if std_bone in STANDARD_SET:
            std_to_model[std_bone] = model_bone

    parts_dict: Dict[str, Dict[str, Optional[str]]] = {}
    for part_name, standard_bones in BODY_PARTS_SPEC.items():
        parts_dict[part_name] = {}
        for std_bone in standard_bones:
            parts_dict[part_name][std_bone] = std_to_model.get(std_bone, None)

    return {
        "$schema": "https://mark-target.org/schemas/mapping-v1.json",
        "version": "1.0",
        "format_name": model_name,
        "description": description or f"Profil de mapping anatomique pour {model_name}",
        "target_standard": "StandardHumanoid55",
        "parts": parts_dict,
        "unmapped_bones": unmapped_bones or [],
    }


def generate_template_from_bones(
    bone_names: List[str],
    model_name: str = "model",
) -> Dict[str, Any]:
    """
    Analyse une liste de noms d'os avec AutoBoneIdentifier, pré-remplit les parties du corps,
    identifie les os non appariés (orphelins) et retourne le document JSON structuré.
    """
    detected_mapping = AutoBoneIdentifier.map_skeleton(bone_names)
    mapped_raw_bones = set(detected_mapping.keys())
    unmapped = [b for b in bone_names if b not in mapped_raw_bones]

    return structure_flat_mapping(
        flat_map=detected_mapping,
        model_name=model_name,
        unmapped_bones=unmapped,
        description=f"Template de mapping généré automatiquement pour '{model_name}' ({len(detected_mapping)}/{len(bone_names)} os appariés)",
    )


def inspect_coverage(
    bone_names: List[str],
    custom_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Calcule et retourne les métriques de couverture anatomique par groupe corporel.
    """
    if custom_map is not None:
        active_map = custom_map
    else:
        active_map = AutoBoneIdentifier.map_skeleton(bone_names)

    # Inversion standard -> model
    std_to_model: Dict[str, str] = {}
    for m_bone, std_bone in active_map.items():
        if std_bone in STANDARD_SET:
            std_to_model[std_bone] = m_bone

    report: Dict[str, Any] = {
        "total_bones_in_asset": len(bone_names),
        "total_standard_bones": len(STANDARD_HUMANOID_BONES),
        "total_mapped_bones": len(std_to_model),
        "global_coverage_pct": round((len(std_to_model) / len(STANDARD_HUMANOID_BONES)) * 100, 1),
        "parts": {},
    }

    for part_name, bones in BODY_PARTS_SPEC.items():
        matched = {b: std_to_model[b] for b in bones if b in std_to_model}
        missing = [b for b in bones if b not in std_to_model]
        cov_pct = round((len(matched) / len(bones)) * 100, 1)
        report["parts"][part_name] = {
            "total": len(bones),
            "matched_count": len(matched),
            "coverage_pct": cov_pct,
            "status": "OK" if len(missing) == 0 else ("PARTIAL" if len(matched) > 0 else "MISSING"),
            "matched": matched,
            "missing": missing,
        }

    return report


def extract_bones_from_asset(asset_path: str) -> List[str]:
    """
    Extrait la liste ordonnée des noms d'os présents dans un fichier 3D (.glb, .vrm, .bvh, .pk).
    """
    path = Path(asset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier asset introuvable : {asset_path}")

    ext = path.suffix.lower()

    if ext in (".glb", ".gltf"):
        from mark_target.adapters.gltf_mixamo_adapter import GLTFMixamoAdapter
        adapter = GLTFMixamoAdapter()
        skeleton = adapter.load_skeleton(str(path))
        return list(skeleton.parents.keys())

    elif ext == ".vrm":
        from mark_target.adapters.vrm_adapter import VRMAdapter
        adapter = VRMAdapter()
        skeleton = adapter.load_skeleton(str(path))
        return list(skeleton.parents.keys())

    elif ext == ".bvh":
        from mark_target.adapters.bvh_adapter import BVHAdapter
        adapter = BVHAdapter()
        skeleton = adapter.load_skeleton(str(path))
        return list(skeleton.parents.keys())

    elif ext == ".pk":
        from mark_target.adapters.hybrik_pk_adapter import HybrIKPKAdapter
        adapter = HybrIKPKAdapter()
        seq = adapter.load(str(path))
        return list(seq.rest_markers.keys())

    else:
        raise ValueError(f"Format de fichier non pris en charge pour l'extraction d'os : {ext}")


def dump_template_for_asset(
    asset_path: str,
    output_path: Optional[str] = None,
) -> str:
    """
    Extrait les os de l'asset spécifié, génère le document JSON de mapping par parties
    et l'enregistre sur disque. Retourne le chemin du fichier JSON écrit.
    """
    bone_names = extract_bones_from_asset(asset_path)
    model_name = Path(asset_path).stem

    template_data = generate_template_from_bones(bone_names, model_name=model_name)

    if output_path is None:
        target_path = Path(asset_path).with_name(f"{model_name}_mapping.json")
    else:
        target_path = Path(output_path)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(template_data, f, indent=2, ensure_ascii=False)

    return str(target_path)
