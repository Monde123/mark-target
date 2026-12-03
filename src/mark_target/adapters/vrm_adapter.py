"""
Module adapters.vrm_adapter
===================================
Adaptateur bidirectionnel VRM (format glTF binaire avec extension VRM 0.x ou VRM 1.0 VRMC_vrm) :
- SourceAdapter : lit un .vrm animé (binaire ou JSON) et extrait les marqueurs 3D (surface + cages)
- TargetAdapter : lit la bind pose (avec échelles & parents) et exporte les pistes glTF en VRM binaire
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Any

from mark_target.adapters.base import SourceAdapter, TargetAdapter, TargetSkeleton, MarkerFrameSequence
from mark_target.adapters.gltf_utils import (
    compute_scene_world_transforms,
    export_gltf_animation,
    load_gltf_any,
    load_gltf_animation_sequence,
    node_local_trs,
)
from mark_target.mappings.standard_humanoid import VRM_TO_STANDARD


class VRMAdapter(SourceAdapter, TargetAdapter):
    """Adaptateur bidirectionnel pour les avatars 3D au format VRM (0.x et 1.0)."""

    def _inspect_vrm(self, model_path: str):
        gltf = load_gltf_any(model_path)
        nodes = gltf.nodes

        vrm_ext = None
        if hasattr(gltf, "extensions") and gltf.extensions:
            vrm_ext = gltf.extensions.get("VRMC_vrm") or gltf.extensions.get("VRM")

        node_to_vrm_bone: Dict[int, str] = {}
        if vrm_ext and "humanoid" in vrm_ext:
            human_bones = vrm_ext["humanoid"].get("humanBones", [])
            if isinstance(human_bones, list):
                for hb in human_bones:
                    bone_type = hb.get("bone")
                    node_idx = hb.get("node")
                    if bone_type and node_idx is not None:
                        node_to_vrm_bone[int(node_idx)] = bone_type
            elif isinstance(human_bones, dict):
                for bone_type, info in human_bones.items():
                    if isinstance(info, dict) and info.get("node") is not None:
                        node_to_vrm_bone[int(info["node"])] = bone_type

        # Repli vers les joints du squelette principal si l'extension VRM est absente/incomplète
        if not node_to_vrm_bone and gltf.skins:
            main_skin = max(gltf.skins, key=lambda s: len(s.joints or []))
            for j_idx in (main_skin.joints or []):
                raw = nodes[j_idx].name or f"node_{j_idx}"
                node_to_vrm_bone[int(j_idx)] = raw

        parent_of_idx: Dict[int, int] = {}
        node_local_quat: Dict[int, np.ndarray] = {}
        node_local_trans: Dict[int, np.ndarray] = {}
        for i, node in enumerate(nodes):
            for child in (node.children or []):
                parent_of_idx[int(child)] = i
            t, q, _ = node_local_trs(node)
            node_local_trans[i] = t
            node_local_quat[i] = q

        world_mats, world_quats = compute_scene_world_transforms(nodes, parent_of_idx)

        Q_rest: Dict[str, np.ndarray] = {}
        Pos_rest: Dict[str, np.ndarray] = {}
        bind_local: Dict[str, np.ndarray] = {}
        bind_local_trans: Dict[str, np.ndarray] = {}
        parents: Dict[str, Optional[str]] = {}
        raw_names: Dict[str, str] = {}
        raw_node_indices: Dict[str, int] = {}
        node_name_of: Dict[int, str] = {}
        non_joint_parent_rotations: Dict[str, np.ndarray] = {}
        non_joint_parent_matrices: Dict[str, np.ndarray] = {}

        used_std_names: Dict[str, int] = {}
        for n_idx, vrm_bone in node_to_vrm_bone.items():
            base_std = VRM_TO_STANDARD.get(vrm_bone, vrm_bone)
            if base_std in used_std_names:
                std_name = f"{base_std}#{n_idx}"
            else:
                std_name = base_std
            used_std_names[std_name] = n_idx
            node_name_of[n_idx] = std_name

        for n_idx, std_name in node_name_of.items():
            Q_rest[std_name] = world_quats[n_idx]
            Pos_rest[std_name] = world_mats[n_idx][:3, 3].copy()
            bind_local[std_name] = node_local_quat[n_idx]
            bind_local_trans[std_name] = node_local_trans[n_idx]
            raw_names[std_name] = nodes[n_idx].name or f"node_{n_idx}"
            raw_node_indices[std_name] = n_idx

            p_idx = parent_of_idx.get(n_idx)
            seen = {n_idx}
            while p_idx is not None and p_idx not in node_name_of and p_idx not in seen:
                seen.add(p_idx)
                p_idx = parent_of_idx.get(p_idx)

            if p_idx is not None and p_idx in node_name_of:
                parents[std_name] = node_name_of[p_idx]
            else:
                parents[std_name] = None
                imm_parent = parent_of_idx.get(n_idx)
                if imm_parent is not None:
                    non_joint_parent_rotations[std_name] = world_quats[imm_parent]
                    non_joint_parent_matrices[std_name] = world_mats[imm_parent]

        root_name = "Hips" if "Hips" in parents else next((b for b, p in parents.items() if p is None), "Hips")
        return (
            gltf,
            sorted(node_name_of.keys()),
            node_name_of,
            parent_of_idx,
            Q_rest,
            Pos_rest,
            bind_local,
            bind_local_trans,
            parents,
            raw_names,
            raw_node_indices,
            non_joint_parent_rotations,
            non_joint_parent_matrices,
            root_name,
        )

    def load_skeleton(self, target_model_path: str, **kwargs) -> TargetSkeleton:
        """Parse un avatar VRM (binaire/JSON) et extrait les os humanoid standardisés."""
        (
            _gltf,
            _joint_nodes,
            _node_name_of,
            _parent_of_idx,
            Q_rest,
            Pos_rest,
            bind_local,
            bind_local_trans,
            parents,
            raw_names,
            raw_node_indices,
            non_joint_parent_rotations,
            non_joint_parent_matrices,
            root_name,
        ) = self._inspect_vrm(target_model_path)

        return TargetSkeleton(
            rest_rotations=Q_rest,
            parents=parents,
            raw_names=raw_names,
            bind_local_rotations=bind_local,
            bind_local_translations=bind_local_trans,
            rest_positions=Pos_rest,
            non_joint_parent_rotations=non_joint_parent_rotations,
            non_joint_parent_matrices=non_joint_parent_matrices,
            raw_node_indices=raw_node_indices,
            root_name=root_name,
            fps=30.0,
        )

    def load(self, source_path: str, **kwargs) -> MarkerFrameSequence:
        """Charge un fichier VRM animé et extrait sa séquence de marqueurs 3D."""
        (
            gltf,
            joint_nodes,
            node_name_of,
            parent_of_idx,
            Q_rest,
            Pos_rest,
            _bind_local,
            _bind_local_trans,
            parents,
            _raw_names,
            _raw_node_indices,
            _nj_rot,
            _nj_mat,
            root_name,
        ) = self._inspect_vrm(source_path)

        data = load_gltf_animation_sequence(
            gltf=gltf,
            canonical_name_fn=lambda s: s,
            skeleton_parents=parents,
            skeleton_rest_pos=Pos_rest,
            skeleton_rest_rot=Q_rest,
            joint_nodes=joint_nodes,
            node_name_of=node_name_of,
            parent_of_idx=parent_of_idx,
            root_name=root_name,
            anim_index=int(kwargs.get("anim_index", 0)),
            fps=kwargs.get("fps", None),
            use_surface_markers=bool(kwargs.get("use_surface_markers", True)),
            max_markers_per_bone=int(kwargs.get("max_markers_per_bone", 6)),
        )

        return MarkerFrameSequence(
            frames_markers=data["frames_markers"],
            rest_markers=data["rest_markers"],
            weights=data["weights"],
            root_rotations=data["root_rotations"],
            root_translations=data["root_translations"],
            joint_rotations=data["joint_rotations"],
            joint_positions=data["joint_positions"],
            rest_joint_positions=Pos_rest,
            parents=parents,
            fps=data["fps"],
            source_kind=data["source_kind"],
            metadata={
                "surface_bones_count": data["surface_bones_count"],
                "total_bones_count": data["total_bones_count"],
            },
        )

    def export_animation(
        self,
        target_model_path: str,
        output_path: str,
        animation_clip: List[Dict[str, Any]],
        skeleton: TargetSkeleton,
        animation_name: str = "vrm_animation",
        frame_time: Optional[float] = None,
        **kwargs
    ) -> None:
        """Exporte l'animation sur le modèle VRM en binaire conforme glTF/VRM."""
        gltf = load_gltf_any(target_model_path)
        node_map: Dict[str, int] = {}
        for idx, node in enumerate(gltf.nodes):
            if node.name:
                node_map[node.name] = idx

        if skeleton.raw_names:
            for std_name, raw_n in skeleton.raw_names.items():
                if raw_n in node_map:
                    node_map[std_name] = node_map[raw_n]

        export_gltf_animation(
            gltf=gltf,
            output_path=output_path,
            animation_clip=animation_clip,
            skeleton=skeleton,
            node_map=node_map,
            animation_name=animation_name,
            frame_time=frame_time,
            replace_existing=bool(kwargs.get("replace_existing", True)),
        )
