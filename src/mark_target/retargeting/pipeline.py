"""Module retargeting.pipeline
=============================
Moteur unifié et industrialisé de retargeting cinématique 3D par marqueurs (`Retargeter`).

Fournit une API Python de niveau production et une exécution déterministe 100% CPU :
- Sources supportées : .bvh (MoCap), .glb/.gltf (maillages skinnés/animés), .vrm, .pk (HybrIK/SMPL-X)
- Cibles supportées : .glb/.gltf, .vrm, .bvh
- Auto-mapping sémantique + topologique 3D aveugle à la nomenclature
- Alignement exact de repère global (Y-up/Z-up) et de pose de repos (A-Pose <-> T-Pose)
- Solveur SVD Kabsch-Umeyama + RANSAC + Green-Lagrange + mémoire temporelle S3/so(3)
- Lissage sphérique SQUAD C2 + Savitzky-Golay
- Contraintes biomécaniques Swing-Twist (optionnelles) et verrouillage pieds au sol (Foot-Lock 2-Bone IK)
- Export des métriques et diagnostics complets (`RetargetReport`)
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("mark_target")

from mark_target.adapters.base import MarkerFrameSequence, TargetSkeleton
from mark_target.adapters.bvh_adapter import BVHAdapter
from mark_target.adapters.gltf_mixamo_adapter import GLTFMixamoAdapter
from mark_target.adapters.hybrik_pk_adapter import HybrIKPKAdapter
from mark_target.adapters.vrm_adapter import VRMAdapter
from mark_target.core.geometry import (
    matrix_to_quaternion,
    quat_identity,
    quat_inv,
    quat_mul,
    quat_normalize,
    rotate_vector,
)
from mark_target.core.kabsch import (
    kabsch_rotation,
    kabsch_umeyama_rotation,
    weighted_kabsch_rotation,
    weighted_kabsch_umeyama_rotation,
)
from mark_target.mappings.auto_mapper import BufferRigMapper
from mark_target.mappings.part_mapper import load_part_mapping
from mark_target.mappings.registry import MappingRegistry
from mark_target.mappings.standard_humanoid import STANDARD_HUMANOID_PARENTS
from mark_target.markers.observer import MarkerObserver
from mark_target.markers.ransac_filter import compute_green_lagrange_strain, ransac_kabsch_alignment
from mark_target.markers.virtual_cage import VirtualBoneCageGenerator
from mark_target.retargeting.constraints import apply_anatomical_constraints
from mark_target.retargeting.foot_lock import FootLockStats, apply_foot_plant_lock
from mark_target.retargeting.kinematics import (
    apply_euler_correction_to_root,
    forward_kinematics_from_local,
    topological_bone_order,
    world_deltas_to_local_bind_pose,
)
from mark_target.retargeting.smoothing import smooth_quaternion_trajectory, smooth_translation_trajectory
from mark_target.retargeting.temporal_state import TemporalRetargetState


@dataclass
class RetargetConfig:
    """Configuration complète et reproductible du moteur de retargeting mark-target."""

    auto_map: bool = True
    use_virtual_cages: bool = True
    use_surface_markers: bool = True
    use_umeyama: bool = False
    use_ransac: bool = True
    ransac_threshold: Optional[float] = None
    max_strain: Optional[float] = None
    use_temporal_prior: bool = True
    smoothing_factor: float = 0.35
    use_joint_limits: bool = False
    use_foot_lock: bool = True
    root_x_degrees: float = 0.0
    custom_mapping: Optional[Any] = None  # chemin JSON, nom de profil, ou dict
    ignored_bones: Tuple[str, ...] = ()
    unit: Optional[str] = None
    up_axis: Optional[str] = None
    handedness: Optional[str] = None
    anim_index: int = 0
    fps: Optional[float] = None
    animation_name: str = "marker_retarget_motion"
    export_observer_json: Optional[str] = None


@dataclass
class RetargetReport:
    """Rapport quantitatif et diagnostique d'une exécution de retargeting."""

    source_path: str
    target_path: str
    output_path: str
    source_kind: str
    n_frames: int
    fps: float
    matched_bones_count: int
    target_bones_count: int
    morphological_scale: float
    elapsed_seconds: float
    ms_per_frame: float
    solve_fps: float
    foot_lock: FootLockStats = field(default_factory=FootLockStats)
    bone_mapping: Dict[str, str] = field(default_factory=dict)
    status_counts: Dict[str, int] = field(default_factory=dict)
    observer_json_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "target_path": self.target_path,
            "output_path": self.output_path,
            "source_kind": self.source_kind,
            "n_frames": self.n_frames,
            "fps": self.fps,
            "matched_bones_count": self.matched_bones_count,
            "target_bones_count": self.target_bones_count,
            "morphological_scale": round(self.morphological_scale, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "ms_per_frame": round(self.ms_per_frame, 4),
            "solve_fps": round(self.solve_fps, 1),
            "foot_lock": {
                "applied": self.foot_lock.applied,
                "floor_height": round(self.foot_lock.floor_height, 4),
                "left_contact_frames": self.foot_lock.left_contact_frames,
                "right_contact_frames": self.foot_lock.right_contact_frames,
                "slide_before_mm_s": round(self.foot_lock.slide_before_mm_s, 2),
                "slide_after_mm_s": round(self.foot_lock.slide_after_mm_s, 2),
            },
            "status_counts": self.status_counts,
            "observer_json_path": self.observer_json_path,
        }


def resolve_sample_path(filename: str) -> str:
    """Résout un asset d'exemple depuis le CWD ou les dossiers datasets/examples du dépôt."""
    if os.path.exists(filename):
        return filename
    base = os.path.basename(filename)
    roots = [Path.cwd(), Path(__file__).resolve().parents[3]]
    candidates = []
    for r in roots:
        candidates.extend([
            r / filename,
            r / "datasets" / "sources" / base,
            r / "datasets" / "targets" / base,
            r / "examples" / base,
        ])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return filename


def infer_asset_format(path_str: str) -> str:
    """Déduit le type d'adaptateur depuis l'extension du fichier 3D."""
    ext = Path(path_str).suffix.lower()
    if ext == ".bvh":
        return "bvh"
    if ext in (".glb", ".gltf"):
        return "mixamo"
    if ext == ".vrm":
        return "vrm"
    if ext == ".pk":
        return "pk"
    raise ValueError(
        f"Extension non reconnue '{ext}' pour '{path_str}'. "
        "Formats supportés : .bvh, .glb, .gltf, .vrm, .pk"
    )


def _create_adapter(fmt: str):
    f = fmt.lower()
    if f == "bvh":
        return BVHAdapter()
    if f in ("mixamo", "glb", "gltf"):
        return GLTFMixamoAdapter()
    if f == "vrm":
        return VRMAdapter()
    if f == "pk":
        return HybrIKPKAdapter()
    raise ValueError(f"Format non supporté : {fmt}")


def _resolve_custom_mapping(custom_mapping: Optional[Any], src_fmt: str, tgt_fmt: str) -> Optional[Dict[str, str]]:
    if not custom_mapping:
        return None
    if isinstance(custom_mapping, dict):
        return dict(custom_mapping)
    if isinstance(custom_mapping, (str, Path)):
        p_str = str(custom_mapping)
        resolved = MappingRegistry.resolve_profile_path(p_str) or p_str
        return load_part_mapping(resolved)
    raise TypeError(f"Type de custom_mapping non supporté : {type(custom_mapping)}")


def _estimate_morphological_scale(
    src_pos: Dict[str, np.ndarray],
    src_parents: Dict[str, Optional[str]],
    tgt_pos: Dict[str, np.ndarray],
    tgt_parents: Dict[str, Optional[str]],
    mapping: Dict[str, str],
) -> float:
    """
    Estime le ratio d'échelle morphologique cible/source (ex: m/cm ou grand/petit)
    à partir des longueurs de segments correspondants ou de l'étendue des squelettes.
    """
    ratios: List[float] = []
    for src_b, tgt_b in mapping.items():
        if src_b not in src_pos or tgt_b not in tgt_pos:
            continue
        sp = src_parents.get(src_b)
        tp = tgt_parents.get(tgt_b)
        if sp and tp and sp in src_pos and tp in tgt_pos:
            ls = float(np.linalg.norm(np.asarray(src_pos[src_b]).reshape(3) - np.asarray(src_pos[sp]).reshape(3)))
            lt = float(np.linalg.norm(np.asarray(tgt_pos[tgt_b]).reshape(3) - np.asarray(tgt_pos[tp]).reshape(3)))
            if ls > 1e-5 and lt > 1e-5:
                ratios.append(lt / ls)
    if ratios:
        return float(np.median(ratios))

    # Repli par enveloppe spatiale des points appariés
    s_pts = [np.asarray(src_pos[s]).reshape(3) for s in mapping if s in src_pos]
    t_pts = [np.asarray(tgt_pos[t]).reshape(3) for s, t in mapping.items() if s in src_pos and t in tgt_pos]
    if len(s_pts) >= 2 and len(t_pts) >= 2:
        s_span = float(np.linalg.norm(np.ptp(np.array(s_pts), axis=0)))
        t_span = float(np.linalg.norm(np.ptp(np.array(t_pts), axis=0)))
        if s_span > 1e-5:
            return t_span / s_span
    return 1.0


class Retargeter:
    """
    Moteur principal de retargeting géométrique 3D par marqueurs.
    """

    def __init__(self, config: Optional[RetargetConfig] = None):
        self.config = config or RetargetConfig()

    def retarget(
        self,
        source_path: str,
        target_path: str,
        output_path: Optional[str] = None,
        source_type: Optional[str] = None,
        target_type: Optional[str] = None,
    ) -> RetargetReport:
        """Exécute le retargeting complet d'un fichier source vers un modèle cible."""
        t_start = time.perf_counter()
        cfg = self.config

        src_fmt = source_type or infer_asset_format(source_path)
        tgt_fmt = target_type or infer_asset_format(target_path)

        if output_path is None:
            src_stem = Path(source_path).stem
            tgt_path_obj = Path(target_path)
            output_path = str(tgt_path_obj.with_name(f"{tgt_path_obj.stem}_{src_stem}_retargeted{tgt_path_obj.suffix}"))

        source_adapter = _create_adapter(src_fmt)
        target_adapter = _create_adapter(tgt_fmt)

        load_opts: Dict[str, Any] = {}
        if cfg.unit is not None:
            load_opts["unit"] = cfg.unit
        if cfg.up_axis is not None:
            load_opts["up_axis"] = cfg.up_axis
        if cfg.handedness is not None:
            load_opts["handedness"] = cfg.handedness
        if src_fmt in ("mixamo", "glb", "gltf", "vrm"):
            load_opts["anim_index"] = cfg.anim_index
            load_opts["use_surface_markers"] = cfg.use_surface_markers
            if cfg.fps is not None:
                load_opts["fps"] = cfg.fps

        skeleton = target_adapter.load_skeleton(target_path, **{
            k: v for k, v in load_opts.items() if k in ("unit", "up_axis", "handedness")
        })
        sequence = source_adapter.load(source_path, **load_opts)

        if not sequence.frames_markers:
            raise ValueError(f"La source '{source_path}' ne contient aucune frame d'animation.")

        custom_map_dict = _resolve_custom_mapping(cfg.custom_mapping, src_fmt, tgt_fmt)

        clip, report = self.solve_to_clip(
            sequence=sequence,
            skeleton=skeleton,
            source_format=src_fmt,
            target_format=tgt_fmt,
            source_name=source_path,
            target_name=target_path,
            output_path=output_path,
            custom_map_dict=custom_map_dict,
        )

        # Exportation vers le format cible
        source_frame_time = None
        source_clip = getattr(source_adapter, "last_clip", None)
        if source_clip is not None and getattr(source_clip, "normalization", None) is not None:
            source_frame_time = source_clip.normalization.frame_time
        elif sequence.fps and sequence.fps > 0:
            source_frame_time = 1.0 / float(sequence.fps)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        target_adapter.export_animation(
            target_model_path=target_path,
            output_path=output_path,
            animation_clip=clip,
            skeleton=skeleton,
            animation_name=cfg.animation_name,
            frame_time=source_frame_time,
        )

        elapsed = time.perf_counter() - t_start
        report.elapsed_seconds = elapsed
        report.ms_per_frame = (elapsed / max(report.n_frames, 1)) * 1000.0
        report.solve_fps = report.n_frames / max(elapsed, 1e-6)
        return report

    def solve_to_clip(
        self,
        sequence: MarkerFrameSequence,
        skeleton: TargetSkeleton,
        source_format: str = "bvh",
        target_format: str = "mixamo",
        source_name: str = "source",
        target_name: str = "target",
        output_path: str = "",
        custom_map_dict: Optional[Dict[str, str]] = None,
    ) -> Tuple[List[Dict[str, Any]], RetargetReport]:
        """
        Résout en mémoire une séquence de marqueurs vers une liste de frames prête pour export.
        """
        cfg = self.config
        t0 = time.perf_counter()

        if not sequence.frames_markers:
            raise ValueError("La séquence source ne contient aucune frame.")

        # Validation topologique préalable (rejette les cycles parentaux)
        topological_bone_order(skeleton.parents)

        # Sanitisation des valeurs NaN/Inf éventuelles dans les marqueurs
        clean_rest_markers: Dict[str, np.ndarray] = {}
        for b, pts in sequence.rest_markers.items():
            arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            if arr.size > 0 and np.isfinite(arr).all():
                clean_rest_markers[b] = arr
            elif arr.size > 0:
                logger.warning("NaN/Inf ignoré dans rest_markers['%s'].", b)

        # Positions de pivots au repos côté source (pour l'alignement géométrique & échelle)
        src_joint_rest = sequence.rest_joint_positions or {
            b: arr[0]
            for b, arr in clean_rest_markers.items()
            if len(arr) > 0
        }
        src_parents = sequence.parents or {}

        # 1. Résolution du mapping source -> cible & alignements de repère/pose
        if cfg.auto_map or custom_map_dict is not None:
            mapper = BufferRigMapper(
                source_bones=list(sequence.rest_markers.keys()),
                target_bones=list(skeleton.parents.keys()),
                source_rest_positions=src_joint_rest,
                target_rest_positions=skeleton.rest_positions,
                source_parents=src_parents,
                target_parents=skeleton.parents,
                custom_mapping=custom_map_dict,
            )
            raw_mapping = mapper.get_source_to_target_bone_map()
        else:
            raw_mapping = MappingRegistry.get_mapping(source_format, target_format)
            mapper = BufferRigMapper(
                source_bones=list(sequence.rest_markers.keys()),
                target_bones=list(skeleton.parents.keys()),
                source_rest_positions=src_joint_rest,
                target_rest_positions=skeleton.rest_positions,
                source_parents=src_parents,
                target_parents=skeleton.parents,
                custom_mapping=raw_mapping if raw_mapping else None,
            )
            if not raw_mapping:
                raw_mapping = mapper.get_source_to_target_bone_map()

        ignored = set(cfg.ignored_bones)
        mapping: Dict[str, str] = {}
        claimed_tgt = set()
        for src_b, tgt_b in raw_mapping.items():
            if src_b in ignored or tgt_b in ignored:
                continue
            if src_b in sequence.rest_markers and tgt_b in skeleton.parents and tgt_b not in claimed_tgt:
                mapping[src_b] = tgt_b
                claimed_tgt.add(tgt_b)
        for b in sequence.rest_markers:
            if b not in mapping and b not in ignored and b in skeleton.parents and b not in claimed_tgt:
                mapping[b] = b
                claimed_tgt.add(b)

        tgt_to_src = {tgt: src for src, tgt in mapping.items()}

        q_w_align = mapper.world_basis_alignment
        q_w_align_inv = quat_inv(q_w_align)
        rest_offset_map = {
            tgt: mapper.get_rest_pose_offset_quaternion(src, tgt)
            for src, tgt in mapping.items()
        }

        # 2. Préparer les nuages de marqueurs rang-3 par os (surface hybride ou cages rigides)
        rest_clouds: Dict[str, np.ndarray] = {}
        n_frames = len(sequence.frames_markers)
        frames_clouds: List[Dict[str, np.ndarray]] = [{} for _ in range(n_frames)]

        need_cages_for = [
            b for b in sequence.rest_markers
            if np.asarray(sequence.rest_markers[b]).reshape(-1, 3).shape[0] < 3
        ]

        if cfg.use_virtual_cages and need_cages_for and src_parents:
            cage_gen = VirtualBoneCageGenerator()
            rest_cages, frames_cages = cage_gen.generate_bone_cages_sequence(
                parents=src_parents,
                rest_positions=src_joint_rest,
                frames_positions=[
                    {
                        b: np.asarray(pts, dtype=np.float64).reshape(-1, 3)[0]
                        for b, pts in f.items()
                        if len(np.asarray(pts).reshape(-1, 3)) > 0
                    }
                    for f in sequence.frames_markers
                ],
                joint_rotations=sequence.joint_rotations,
            )
        else:
            rest_cages, frames_cages = {}, [{} for _ in range(n_frames)]

        for b, pts in sequence.rest_markers.items():
            arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            if arr.shape[0] >= 3:
                rest_clouds[b] = arr
                for t in range(n_frames):
                    if b in sequence.frames_markers[t]:
                        frames_clouds[t][b] = np.asarray(sequence.frames_markers[t][b], dtype=np.float64).reshape(-1, 3)
            elif b in rest_cages:
                rest_clouds[b] = rest_cages[b]
                for t in range(n_frames):
                    if b in frames_cages[t]:
                        frames_clouds[t][b] = frames_cages[t][b]

        # 3. Export optionnel du payload d'observation WebGL 3D
        obs_path_written = None
        if cfg.export_observer_json and rest_clouds:
            os.makedirs(os.path.dirname(os.path.abspath(cfg.export_observer_json)), exist_ok=True)
            observer = MarkerObserver(
                bones_hierarchy=src_parents or {b: None for b in rest_clouds},
                rest_cages=rest_clouds,
                frames_cages=frames_clouds,
                fps=float(sequence.fps or 30.0),
            )
            obs_path_written = observer.export_observation_json(
                cfg.export_observer_json, source_name=source_name, target_name=target_name
            )

        # 4. Échelle morphologique & trajectoire de translation racine
        morph_scale = _estimate_morphological_scale(
            src_joint_rest,
            src_parents,
            skeleton.rest_positions or {},
            skeleton.parents,
            mapping,
        )

        root_src_bone = tgt_to_src.get(skeleton.root_name)
        root_deltas_world = np.zeros((n_frames, 3), dtype=np.float64)
        if root_src_bone and sequence.root_translations is not None and len(sequence.root_translations) >= n_frames:
            src_root_rest = np.asarray(src_joint_rest.get(root_src_bone, sequence.root_translations[0]), dtype=np.float64).reshape(3)
            for t in range(n_frames):
                disp_src = np.asarray(sequence.root_translations[t], dtype=np.float64).reshape(3) - src_root_rest
                root_deltas_world[t] = rotate_vector(q_w_align, disp_src * morph_scale)
            if cfg.smoothing_factor > 0.0 and n_frames >= 3:
                root_deltas_world = np.array(
                    smooth_translation_trajectory(root_deltas_world, window_size=5, preserve_peaks=True),
                    dtype=np.float64,
                )

        # 5. Résolution frame par frame des deltas monde ΔQ_tgt(t) via Kabsch/Umeyama + RANSAC + État Temporel
        fps = float(sequence.fps or skeleton.fps or 30.0)
        temporal_state = TemporalRetargetState(fps=fps) if cfg.use_temporal_prior else None
        status_counts: Dict[str, int] = {}
        delta_world_seq: List[Dict[str, np.ndarray]] = []
        weights_map = sequence.weights or {}

        # Mode dégradé 1-point par articulation si cages désactivées et pas de nuage multi-points
        use_joint_points_fallback = (len(rest_clouds) == 0)
        if use_joint_points_fallback:
            from mark_target.retargeting.joint_markers import solve_joint_markers

            src_rest_pts = {
                b: np.asarray(p, dtype=np.float64).reshape(-1, 3)[0]
                for b, p in sequence.rest_markers.items()
                if len(np.asarray(p).reshape(-1, 3)) > 0
            }
            mapped_src_parents = {
                tgt: mapping[src_parents[src]]
                for src, tgt in mapping.items()
                if src_parents.get(src) in mapping
            }
            for tgt_b in mapping.values():
                mapped_src_parents.setdefault(tgt_b, None)

            prev_joint_q: Optional[Dict[str, np.ndarray]] = None
            for t in range(n_frames):
                frame_m = sequence.frames_markers[t]
                tgt_pts_t = {
                    mapping[s]: np.asarray(v, dtype=np.float64).reshape(-1, 3)[0]
                    for s, v in frame_m.items()
                    if s in mapping and len(np.asarray(v).reshape(-1, 3)) > 0
                }
                tgt_rest_pts = {
                    mapping[s]: src_rest_pts[s]
                    for s in mapping
                    if s in src_rest_pts and mapping[s] in tgt_pts_t
                }
                if tgt_pts_t:
                    q_j, diag_j = solve_joint_markers(
                        tgt_pts_t,
                        tgt_rest_pts,
                        skeleton.parents,
                        prev_quaternions=prev_joint_q,
                    )
                    prev_joint_q = q_j
                    delta_tgt_t = {}
                    for tgt_b, q_src_delta in q_j.items():
                        q_src_in_tgt = quat_normalize(quat_mul(q_w_align, quat_mul(q_src_delta, q_w_align_inv)))
                        delta_tgt_t[tgt_b] = quat_normalize(quat_mul(q_src_in_tgt, rest_offset_map[tgt_b]))
                    for _, info in diag_j.items():
                        st = info.get("status", "joint_markers")
                        status_counts[st] = status_counts.get(st, 0) + 1
                else:
                    delta_tgt_t = {}
                delta_world_seq.append(delta_tgt_t)
        else:
            for t in range(n_frames):
                clouds_t = frames_clouds[t]
                delta_tgt_t: Dict[str, np.ndarray] = {}

                for tgt_bone, src_bone in tgt_to_src.items():
                    if src_bone not in rest_clouds or src_bone not in clouds_t:
                        if temporal_state is not None and temporal_state.has_history() and tgt_bone in temporal_state.rotations_prev:
                            delta_tgt_t[tgt_bone] = temporal_state.predict_rotation(tgt_bone, quat_identity())
                            status_counts["temporal_extrapolation"] = status_counts.get("temporal_extrapolation", 0) + 1
                        continue

                    pts_r = rest_clouds[src_bone]
                    pts_c = clouds_t[src_bone]
                    if len(pts_r) < 3 or len(pts_c) < 3 or not (np.isfinite(pts_r).all() and np.isfinite(pts_c).all()):
                        if temporal_state is not None and temporal_state.has_history() and tgt_bone in temporal_state.rotations_prev:
                            delta_tgt_t[tgt_bone] = temporal_state.predict_rotation(tgt_bone, quat_identity())
                            status_counts["nonfinite_fallback_temporal"] = status_counts.get("nonfinite_fallback_temporal", 0) + 1
                        continue

                    # Contrôle de déformation non rigide Green-Lagrange
                    if cfg.max_strain is not None:
                        _, strain_val = compute_green_lagrange_strain(pts_r, pts_c)
                        if strain_val > cfg.max_strain:
                            if temporal_state is not None and temporal_state.has_history() and tgt_bone in temporal_state.rotations_prev:
                                delta_tgt_t[tgt_bone] = temporal_state.predict_rotation(tgt_bone, quat_identity())
                                status_counts["strain_fallback_temporal"] = status_counts.get("strain_fallback_temporal", 0) + 1
                            continue

                    w_bone = weights_map.get(src_bone)
                    if w_bone is not None and len(w_bone) != len(pts_r):
                        w_bone = None

                    try:
                        if cfg.use_ransac and len(pts_r) >= 4:
                            R_move, inlier_mask, _, n_inliers = ransac_kabsch_alignment(
                                pts_r, pts_c, inlier_threshold=cfg.ransac_threshold
                            )
                            if w_bone is not None and n_inliers >= 3:
                                if cfg.use_umeyama:
                                    R_move, _, _, _, _, _, _ = weighted_kabsch_umeyama_rotation(
                                        pts_r[inlier_mask], pts_c[inlier_mask], w_bone[inlier_mask]
                                    )
                                else:
                                    R_move, _, _, _, _ = weighted_kabsch_rotation(
                                        pts_r[inlier_mask], pts_c[inlier_mask], w_bone[inlier_mask]
                                    )
                            status_counts["ransac_kabsch"] = status_counts.get("ransac_kabsch", 0) + 1
                        elif cfg.use_umeyama:
                            if w_bone is not None:
                                R_move, _, _, _, _, _, _ = weighted_kabsch_umeyama_rotation(pts_r, pts_c, w_bone)
                            else:
                                R_move, _, _, _, _, _, _ = kabsch_umeyama_rotation(pts_r, pts_c)
                            status_counts["umeyama"] = status_counts.get("umeyama", 0) + 1
                        else:
                            if w_bone is not None:
                                R_move, _, _, _, _ = weighted_kabsch_rotation(pts_r, pts_c, w_bone)
                            else:
                                R_move, _, _, _, _ = kabsch_rotation(pts_r, pts_c)
                            status_counts["kabsch"] = status_counts.get("kabsch", 0) + 1

                        q_src_delta = matrix_to_quaternion(R_move)
                        # Transfert repère global + alignement exact de pose de repos
                        q_src_in_tgt = quat_normalize(quat_mul(q_w_align, quat_mul(q_src_delta, q_w_align_inv)))
                        q_tgt_delta = quat_normalize(quat_mul(q_src_in_tgt, rest_offset_map[tgt_bone]))

                        if temporal_state is not None:
                            q_tgt_delta = temporal_state.regularize_quaternion(tgt_bone, q_tgt_delta)

                        delta_tgt_t[tgt_bone] = q_tgt_delta
                    except ValueError:
                        status_counts["degenerate_fallback"] = status_counts.get("degenerate_fallback", 0) + 1
                        if temporal_state is not None and temporal_state.has_history() and tgt_bone in temporal_state.rotations_prev:
                            delta_tgt_t[tgt_bone] = temporal_state.predict_rotation(tgt_bone, quat_identity())

                if temporal_state is not None and delta_tgt_t:
                    temporal_state.update_frame(delta_tgt_t)
                delta_world_seq.append(delta_tgt_t)

        # 6. Lissage temporel SQUAD C2 par os résolu
        if cfg.smoothing_factor > 0.0 and n_frames > 2:
            solved_bones = sorted({b for d in delta_world_seq for b in d})
            for b in solved_bones:
                if all(b in delta_world_seq[f] for f in range(n_frames)):
                    traj = [delta_world_seq[f][b] for f in range(n_frames)]
                    smoothed = smooth_quaternion_trajectory(traj, smoothing_factor=cfg.smoothing_factor)
                    for f in range(n_frames):
                        delta_world_seq[f][b] = smoothed[f]

        # 7. Contraintes biomécaniques Swing-Twist (optionnelles)
        if cfg.use_joint_limits and skeleton.rest_positions:
            tgt_to_std = mapper.target_to_standard
            rest_bone_axes: Dict[str, np.ndarray] = {}
            children_tgt: Dict[str, List[str]] = {b: [] for b in skeleton.parents}
            for b, p in skeleton.parents.items():
                if p is not None and p in children_tgt:
                    children_tgt[p].append(b)
            for b in skeleton.parents:
                kids = [k for k in children_tgt[b] if k in skeleton.rest_positions]
                if kids and b in skeleton.rest_positions:
                    best_k = max(
                        kids,
                        key=lambda k: float(np.linalg.norm(skeleton.rest_positions[k] - skeleton.rest_positions[b])),
                    )
                    v = skeleton.rest_positions[best_k] - skeleton.rest_positions[b]
                    if float(np.linalg.norm(v)) > 1e-6:
                        rest_bone_axes[b] = v / float(np.linalg.norm(v))
            for f in range(n_frames):
                delta_world_seq[f] = apply_anatomical_constraints(
                    delta_world_seq[f],
                    skeleton.parents,
                    tgt_to_std,
                    rest_bone_axes,
                    mapper.target_rig_axes,
                )

        # 8. Verrouillage analytique des pieds au sol (Foot-Plant 2-Bone IK) si jambes & mouvement racine ou jambes
        foot_stats = FootLockStats(applied=False)
        has_root_disp = float(np.ptp(root_deltas_world, axis=0).max()) > 1e-4
        has_leg_motion = False
        if not has_root_disp and skeleton.rest_positions and n_frames >= 3:
            for side in ("Left", "Right"):
                ankle_b = mapper.standard_to_target.get(f"{side}Foot")
                hip_b = mapper.standard_to_target.get(f"{side}UpLeg")
                knee_b = mapper.standard_to_target.get(f"{side}Leg")
                if ankle_b and hip_b and knee_b:
                    leg_qs = [delta_world_seq[f].get(hip_b, quat_identity()) for f in range(n_frames)]
                    if float(np.ptp(np.array(leg_qs), axis=0).max()) > 0.02:
                        has_leg_motion = True
                        break
        if (
            cfg.use_foot_lock
            and skeleton.rest_positions
            and (has_root_disp or has_leg_motion)
        ):
            delta_world_seq, root_deltas_world, foot_stats = apply_foot_plant_lock(
                delta_world_seq=delta_world_seq,
                root_deltas_world=root_deltas_world,
                parents=skeleton.parents,
                rest_positions=skeleton.rest_positions,
                bind_world_rotations=skeleton.rest_rotations,
                non_joint_parent_rotations=skeleton.non_joint_parent_rotations or {},
                standard_to_target=mapper.standard_to_target,
                rig_axes=mapper.target_rig_axes,
                fps=fps,
            )

        # Détecter d'éventuels os cibles mappés dont le parent glTF est absent/détaché (ex: Rigify DEF-* sous RIG-rain)
        anat_parent_of_tgt: Dict[str, str] = {}
        anat_order: List[str] = []
        if skeleton.rest_positions:
            for tgt_b, std_b in mapper.target_to_standard.items():
                if tgt_b != skeleton.root_name and skeleton.parents.get(tgt_b) is None:
                    cur_std = STANDARD_HUMANOID_PARENTS.get(std_b)
                    while cur_std is not None:
                        cand_tgt = mapper.standard_to_target.get(cur_std)
                        if cand_tgt and cand_tgt in skeleton.rest_positions:
                            anat_parent_of_tgt[tgt_b] = cand_tgt
                            break
                        cur_std = STANDARD_HUMANOID_PARENTS.get(cur_std)
            if anat_parent_of_tgt:
                # Ordonner les os standards pour résoudre la chaîne anatomique parent -> enfant
                std_order = topological_bone_order(STANDARD_HUMANOID_PARENTS)
                anat_order = [
                    mapper.standard_to_target[s]
                    for s in std_order
                    if s in mapper.standard_to_target and mapper.standard_to_target[s] in skeleton.rest_positions
                ]

        # 9. Assemblage hiérarchique exact en rotations locales bind-pose
        animation_clip: List[Dict[str, Any]] = []
        has_root_motion = float(np.max(np.abs(root_deltas_world))) > 1e-6

        for t in range(n_frames):
            Q_local, Q_world = world_deltas_to_local_bind_pose(
                delta_world_seq[t],
                skeleton.parents,
                bind_world_rotations=skeleton.rest_rotations,
                non_joint_parent_rotations=skeleton.non_joint_parent_rotations,
            )
            if cfg.root_x_degrees != 0.0:
                Q_local = apply_euler_correction_to_root(
                    Q_local,
                    root_name=skeleton.root_name,
                    axis="x",
                    degrees=cfg.root_x_degrees,
                )

            frame_entry: Dict[str, Any] = {
                "frame": t,
                "bones": Q_local,
                "world": Q_world,
                "delta_world": delta_world_seq[t],
                "root": root_deltas_world[t].tolist(),
            }
            if has_root_motion:
                frame_entry["root_world_delta"] = root_deltas_world[t].tolist()

            if anat_parent_of_tgt and skeleton.rest_positions:
                fk_pos_std, _ = forward_kinematics_from_local(
                    Q_local,
                    skeleton.parents,
                    skeleton.rest_positions,
                    bind_world_rotations=skeleton.rest_rotations,
                    non_joint_parent_rotations=skeleton.non_joint_parent_rotations,
                    root_world_delta=root_deltas_world[t],
                )
                anat_world_pos: Dict[str, np.ndarray] = dict(fk_pos_std)
                for tgt_b in anat_order:
                    ap = anat_parent_of_tgt.get(tgt_b)
                    if ap and ap in anat_world_pos:
                        dq_ap = delta_world_seq[t].get(ap, quat_identity())
                        offset_rest = skeleton.rest_positions[tgt_b] - skeleton.rest_positions[ap]
                        anat_world_pos[tgt_b] = anat_world_pos[ap] + rotate_vector(dq_ap, offset_rest)
                frame_entry["detached_world_positions"] = {
                    tgt_b: anat_world_pos[tgt_b]
                    for tgt_b in anat_parent_of_tgt
                    if tgt_b in anat_world_pos
                }

            if target_format.lower() == "bvh" and skeleton.rest_positions:
                _, Q_world_bvh = world_deltas_to_local_bind_pose(
                    delta_world_seq[t],
                    skeleton.parents,
                    bind_world_rotations=None,
                    non_joint_parent_rotations=None,
                )
                fk_pos, _ = forward_kinematics_from_local(
                    Q_local,
                    skeleton.parents,
                    skeleton.rest_positions,
                    bind_world_rotations=skeleton.rest_rotations,
                    non_joint_parent_rotations=skeleton.non_joint_parent_rotations,
                    root_world_delta=root_deltas_world[t],
                )
                frame_entry["world"] = Q_world_bvh
                frame_entry["positions"] = fk_pos

            animation_clip.append(frame_entry)

        elapsed = time.perf_counter() - t0
        report = RetargetReport(
            source_path=source_name,
            target_path=target_name,
            output_path=output_path,
            source_kind=sequence.source_kind,
            n_frames=n_frames,
            fps=fps,
            matched_bones_count=len(mapping),
            target_bones_count=len(skeleton.parents),
            morphological_scale=morph_scale,
            elapsed_seconds=elapsed,
            ms_per_frame=(elapsed / max(n_frames, 1)) * 1000.0,
            solve_fps=n_frames / max(elapsed, 1e-6),
            foot_lock=foot_stats,
            bone_mapping=mapping,
            status_counts=status_counts,
            observer_json_path=obs_path_written,
        )
        return animation_clip, report
