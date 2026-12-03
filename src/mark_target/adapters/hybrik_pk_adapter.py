"""
Module adapters.hybrik_pk_adapter
=========================================
Adaptateur pour les sorties HybrIK / SMPL-X / WiLoR (.pk) :
- Charge en sécurité les fichiers .pk via un Unpickler restreint aux types NumPy/standard
- Supporte les clés réelles (pred_xyz_jts, pred_xyz_29, pred_xyz_jts_29, joints3d, quats, pred_quats)
- Corrige automatiquement le repère caméra Y-down -> Y-up sur pred_xyz_29 et fournit la hiérarchie SMPL-X
"""
from __future__ import annotations

import logging
import pickle
from typing import Any, Dict, List, Optional
import numpy as np

from mark_target.adapters.base import MarkerFrameSequence, SourceAdapter
from mark_target.mappings.buffer_armature import CanonicalBufferArmature
from mark_target.mappings.standard_humanoid import SMPLX_TO_STANDARD, STANDARD_HUMANOID_PARENTS, STANDARD_TO_SMPLX

logger = logging.getLogger("mark_target")

_SAFE_PICKLE_PREFIXES = (
    "builtins",
    "collections",
    "numpy",
    "numpy.core",
    "numpy._core",
    "codecs",
    "copyreg",
    "_codecs",
)
_SAFE_PICKLE_NAMES = {
    "dict", "list", "tuple", "set", "frozenset", "str", "bytes", "bytearray",
    "int", "float", "bool", "complex", "slice", "range", "object",
    "OrderedDict", "defaultdict", "encode",
    "ndarray", "dtype", "_reconstruct", "_frombuffer", "scalar",
}


class _SafeNumpyUnpickler(pickle.Unpickler):
    """Unpickler restreint aux structures Python standard et tableaux NumPy."""

    def find_class(self, module: str, name: str) -> Any:
        if (
            any(module == p or module.startswith(p + ".") for p in _SAFE_PICKLE_PREFIXES)
            and (module.startswith("numpy") or name in _SAFE_PICKLE_NAMES)
        ):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Type pickle non autorisé dans .pk : {module}.{name}")


def _build_smplx_parents(smplx_names: List[str]) -> Dict[str, Optional[str]]:
    name_set = set(smplx_names)
    parents: Dict[str, Optional[str]] = {}
    for smpl_name in smplx_names:
        std = SMPLX_TO_STANDARD.get(smpl_name)
        std_parent = STANDARD_HUMANOID_PARENTS.get(std) if std else None
        smpl_parent = STANDARD_TO_SMPLX.get(std_parent) if std_parent else None
        parents[smpl_name] = smpl_parent if smpl_parent in name_set else None
    return parents


def _validate_finite(arr: np.ndarray, label: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.size > 0 and not np.isfinite(out).all():
        logger.warning("Valeurs non finies (NaN/Inf) détectées dans '%s' -> remplacées par 0.", label)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


class HybrIKPKAdapter(SourceAdapter):
    """Adaptateur de lecture pour les fichiers res.pk / res_wilor.pk (HybrIK / SMPL-X)."""

    def __init__(self, smplx_model_path: Optional[str] = None, markers_per_bone: int = 4):
        self.smplx_model_path = smplx_model_path
        self.markers_per_bone = markers_per_bone

    def load(self, source_path: str, **kwargs) -> MarkerFrameSequence:
        """Charge le fichier .pk (HybrIK / SMPL-X / WiLoR)."""
        with open(source_path, "rb") as f:
            data = _SafeNumpyUnpickler(f).load()

        if not isinstance(data, dict):
            raise ValueError(f"Le fichier {source_path} ne contient pas un dictionnaire de données valide.")

        quats_key = next((k for k in ("quats", "pred_quats") if k in data and len(data[k]) > 0), None)
        jts_key = next(
            (
                k
                for k in ("pred_xyz_jts", "joints3d", "pred_xyz_jts_29", "pred_xyz_29", "joint_positions")
                if k in data and len(data[k]) > 0
            ),
            None,
        )

        n_frames = int(
            data.get("n_frames")
            or (len(data[quats_key]) if quats_key else 0)
            or (len(data[jts_key]) if jts_key else 0)
            or 0
        )
        if n_frames <= 0:
            raise ValueError(f"Le fichier {source_path} ne contient aucune frame d'animation valide.")

        raw_fps = float(data.get("fps", 30.0) or 30.0)
        if not np.isfinite(raw_fps) or raw_fps <= 0.0:
            logger.warning("FPS invalide (%s) dans %s -> repli à 30.0 FPS.", raw_fps, source_path)
            fps = 30.0
        else:
            fps = raw_fps

        quats = _validate_finite(data[quats_key], quats_key) if quats_key is not None else None
        transl = _validate_finite(data["transl"], "transl") if ("transl" in data and len(data["transl"]) > 0) else None

        raw_names = data.get("smplx_joint_names")
        if isinstance(raw_names, (list, tuple)) and len(raw_names) >= 22:
            smplx_names = [str(n) for n in raw_names]
        else:
            smplx_names = list(SMPLX_TO_STANDARD.keys())
        smplx_parents = _build_smplx_parents(smplx_names)

        # 1. Cas où les positions 3D articulaires sont directement présentes
        if jts_key is not None:
            raw_jts = _validate_finite(data[jts_key], jts_key)  # (n_frames, n_joints, 3)
            n_jts = raw_jts.shape[1] if raw_jts.ndim >= 3 else 0
            if n_jts == 0:
                raise ValueError(f"Le champ '{jts_key}' de {source_path} est vide ou mal dimensionné.")

            # Les sorties caméra HybrIK/WiLoR (pred_xyz_29) ont Y vers le bas et Z vers l'arrière :
            # si tête (idx 15) est sous pelvis (idx 0) et pieds (idx 7/8) au-dessus, appliquer R_x(180°) = (x, -y, -z).
            if n_jts > 15 and jts_key in ("pred_xyz_29", "pred_xyz_24_struct"):
                pelvis_y = float(np.mean(raw_jts[:, 0, 1]))
                head_y = float(np.mean(raw_jts[:, 15, 1]))
                ankle_y = float(np.mean(raw_jts[:, 7:9, 1]))
                if head_y < pelvis_y and ankle_y > pelvis_y:
                    raw_jts = raw_jts.copy()
                    raw_jts[..., 1] = -raw_jts[..., 1]
                    raw_jts[..., 2] = -raw_jts[..., 2]
                    if transl is not None and transl.ndim == 2 and transl.shape[1] >= 3:
                        transl = transl.copy()
                        transl[:, 1] = -transl[:, 1]
                        transl[:, 2] = -transl[:, 2]

            used_count = min(n_jts, len(smplx_names))
            used_names = smplx_names[:used_count]
            frames_markers: List[Dict[str, np.ndarray]] = []
            rest_markers: Dict[str, np.ndarray] = {}
            rest_joint_pos: Dict[str, np.ndarray] = {}

            for j_idx, bone_name in enumerate(used_names):
                p0 = raw_jts[0, j_idx].reshape(3)
                rest_markers[bone_name] = p0.reshape(1, 3)
                rest_joint_pos[bone_name] = p0.copy()

            for t in range(n_frames):
                frame_dict: Dict[str, np.ndarray] = {}
                for j_idx, bone_name in enumerate(used_names):
                    frame_dict[bone_name] = raw_jts[t, j_idx].reshape(1, 3)
                frames_markers.append(frame_dict)

            root_trans = (
                transl[:n_frames]
                if (transl is not None and len(transl) >= n_frames)
                else raw_jts[:n_frames, 0, :].copy()
            )
            return MarkerFrameSequence(
                frames_markers=frames_markers,
                rest_markers=rest_markers,
                root_rotations=[quats[t, 0] for t in range(n_frames)] if (quats is not None and len(quats) >= n_frames) else None,
                root_translations=root_trans,
                rest_joint_positions=rest_joint_pos,
                parents={n: smplx_parents.get(n) for n in used_names},
                fps=fps,
                source_kind="pk_3d_joints",
            )

        # 2. Cas où seules les rotations de joints (quats) sont disponibles
        if quats is not None and len(quats) > 0:
            canonical_pos = CanonicalBufferArmature.get_canonical_positions()
            canonical_parents = CanonicalBufferArmature.get_canonical_parents()

            rest_markers = {b: np.asarray(p, dtype=np.float64).reshape(1, 3) for b, p in canonical_pos.items()}
            rest_joint_pos = {b: np.asarray(p, dtype=np.float64).reshape(3) for b, p in canonical_pos.items()}

            joint_rots_seq: List[Dict[str, np.ndarray]] = []
            frames_markers = []

            for t in range(n_frames):
                frame_rots: Dict[str, np.ndarray] = {}
                frame_pos: Dict[str, np.ndarray] = {}
                for j_idx in range(min(quats.shape[1], len(smplx_names))):
                    smpl_name = smplx_names[j_idx]
                    std_name = SMPLX_TO_STANDARD.get(smpl_name)
                    if not std_name:
                        continue
                    q = quats[t, j_idx]
                    frame_rots[std_name] = q
                    p_rest = canonical_pos.get(std_name, np.zeros(3))
                    frame_pos[std_name] = p_rest.reshape(1, 3)

                joint_rots_seq.append(frame_rots)
                frames_markers.append(frame_pos)

            return MarkerFrameSequence(
                frames_markers=frames_markers,
                rest_markers=rest_markers,
                root_rotations=[quats[t, 0] for t in range(n_frames)],
                root_translations=transl[:n_frames] if (transl is not None and len(transl) >= n_frames) else None,
                joint_rotations=joint_rots_seq,
                rest_joint_positions=rest_joint_pos,
                parents=canonical_parents,
                fps=fps,
                source_kind="pk_quaternions",
            )

        raise ValueError(
            f"Le fichier {source_path} ne contient ni positions 3D ('pred_xyz_jts'/'pred_xyz_29') "
            f"ni rotations ('quats'/'pred_quats')."
        )
