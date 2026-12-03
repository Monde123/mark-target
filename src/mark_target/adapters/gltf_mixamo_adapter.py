"""
Module adapters.gltf_mixamo_adapter
===========================================
Adaptateur bidirectionnel glTF / GLB pour avatars Mixamo, Rigify et rigs glTF génériques :
- SourceAdapter : lit un .glb/.gltf animé, évalue le skinning LBS multi-maillages et extrait de vrais
  marqueurs de surface (FPS + poids de pureté LBS) + repli cages rigides
- TargetAdapter : extrait la bind pose exacte (avec échelles & nœuds parents comme Armature)
  et exporte les pistes d'animation dans le conteneur glTF / GLB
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


class GLTFMixamoAdapter(SourceAdapter, TargetAdapter):
    """Adaptateur bidirectionnel pour modèles glTF / GLB (Mixamo, Rigify ou rigs arbitraires)."""

    @staticmethod
    def canonical_bone_name(raw_name: str) -> str:
        """Standardise les noms d'os Mixamo tout en préservant les autres nomenclatures."""
        if ":" in raw_name:
            prefix, suffix = raw_name.rsplit(":", 1)
            if "mixamorig" in prefix.lower():
                return "mixamorig:" + suffix
        return raw_name

    def _inspect_gltf(self, model_path: str):
        gltf = load_gltf_any(model_path)
        nodes = gltf.nodes
        if not gltf.skins:
            raise ValueError(f"Aucun skin trouvé dans le fichier {model_path}")

        node_name: Dict[int, str] = {}
        node_local_quat: Dict[int, np.ndarray] = {}
        node_local_trans: Dict[int, np.ndarray] = {}
        for i, node in enumerate(nodes):
            raw = (node.name or "").strip() or f"node_{i}"
            node_name[i] = self.canonical_bone_name(raw)
            t, q, _ = node_local_trs(node)
            node_local_trans[i] = t
            node_local_quat[i] = q

        parent_of_idx: Dict[int, int] = {}
        for i, node in enumerate(nodes):
            for child in (node.children or []):
                parent_of_idx[int(child)] = i

        joint_indices = sorted({int(j) for skin in gltf.skins for j in (skin.joints or [])})
        joint_set = set(joint_indices)

        # Dédupliquer tout nom collisionnant parmi les joints pour éviter l'écrasement silencieux
        seen_joint_names: Dict[str, int] = {}
        for j_idx in joint_indices:
            base = node_name[j_idx]
            if base in seen_joint_names:
                node_name[j_idx] = f"{base}#{j_idx}"
            seen_joint_names[node_name[j_idx]] = j_idx

        world_mats, world_quats = compute_scene_world_transforms(nodes, parent_of_idx)

        Q_rest: Dict[str, np.ndarray] = {}
        Pos_rest: Dict[str, np.ndarray] = {}
        bind_local: Dict[str, np.ndarray] = {}
        bind_local_trans: Dict[str, np.ndarray] = {}
        parents: Dict[str, Optional[str]] = {}
        canonical_to_raw: Dict[str, str] = {}
        raw_node_indices: Dict[str, int] = {}
        non_joint_parent_rotations: Dict[str, np.ndarray] = {}
        non_joint_parent_matrices: Dict[str, np.ndarray] = {}

        for j_idx in joint_indices:
            c_name = node_name[j_idx]
            raw_name = nodes[j_idx].name or c_name
            Q_rest[c_name] = world_quats[j_idx]
            Pos_rest[c_name] = world_mats[j_idx][:3, 3].copy()
            bind_local[c_name] = node_local_quat[j_idx]
            bind_local_trans[c_name] = node_local_trans[j_idx]
            canonical_to_raw[c_name] = raw_name
            raw_node_indices[c_name] = j_idx

            # Remonter jusqu'au premier ancêtre figurant dans joint_set (saute les nœuds helpers)
            p_idx = parent_of_idx.get(j_idx)
            seen = {j_idx}
            while p_idx is not None and p_idx not in joint_set and p_idx not in seen:
                seen.add(p_idx)
                p_idx = parent_of_idx.get(p_idx)

            if p_idx is not None and p_idx in joint_set:
                parents[c_name] = node_name[p_idx]
            else:
                parents[c_name] = None
                imm_parent = parent_of_idx.get(j_idx)
                if imm_parent is not None:
                    non_joint_parent_rotations[c_name] = world_quats[imm_parent]
                    non_joint_parent_matrices[c_name] = world_mats[imm_parent]

        roots = [b for b, p in parents.items() if p is None]
        if "mixamorig:Hips" in roots:
            root_name = "mixamorig:Hips"
        elif "Hips" in roots:
            root_name = "Hips"
        elif "DEF-Pelvis" in roots:
            root_name = "DEF-Pelvis"
        elif roots:
            children_map: Dict[str, List[str]] = {b: [] for b in parents}
            for b, p in parents.items():
                if p is not None and p in children_map:
                    children_map[p].append(b)

            def _count_desc(b: str, visited: Optional[set] = None) -> int:
                if visited is None:
                    visited = set()
                if b in visited:
                    return 0
                visited.add(b)
                return 1 + sum(_count_desc(c, visited) for c in children_map.get(b, []))

            root_name = max(roots, key=lambda r: _count_desc(r))
        else:
            root_name = next(iter(parents), "mixamorig:Hips")

        return (
            gltf,
            joint_indices,
            node_name,
            parent_of_idx,
            Q_rest,
            Pos_rest,
            bind_local,
            bind_local_trans,
            parents,
            canonical_to_raw,
            raw_node_indices,
            non_joint_parent_rotations,
            non_joint_parent_matrices,
            root_name,
        )

    def load_skeleton(self, target_model_path: str, **kwargs) -> TargetSkeleton:
        """Lit la bind pose (avec transformations et échelles d'Armature) et la hiérarchie."""
        (
            _gltf,
            _joint_indices,
            _node_name,
            _parent_of_idx,
            Q_rest,
            Pos_rest,
            bind_local,
            bind_local_trans,
            parents,
            canonical_to_raw,
            raw_node_indices,
            non_joint_parent_rotations,
            non_joint_parent_matrices,
            root_name,
        ) = self._inspect_gltf(target_model_path)

        return TargetSkeleton(
            rest_rotations=Q_rest,
            parents=parents,
            raw_names=canonical_to_raw,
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
        """Charge un modèle .glb/.gltf animé et en extrait les marqueurs de surface 3D."""
        (
            gltf,
            joint_indices,
            node_name,
            parent_of_idx,
            Q_rest,
            Pos_rest,
            _bind_local,
            _bind_local_trans,
            parents,
            _canonical_to_raw,
            _raw_node_indices,
            _nj_rot,
            _nj_mat,
            root_name,
        ) = self._inspect_gltf(source_path)

        anim_index = int(kwargs.get("anim_index", 0))
        fps = kwargs.get("fps", None)
        use_surface_markers = bool(kwargs.get("use_surface_markers", True))
        max_markers = int(kwargs.get("max_markers_per_bone", 6))

        data = load_gltf_animation_sequence(
            gltf=gltf,
            canonical_name_fn=self.canonical_bone_name,
            skeleton_parents=parents,
            skeleton_rest_pos=Pos_rest,
            skeleton_rest_rot=Q_rest,
            joint_nodes=joint_indices,
            node_name_of=node_name,
            parent_of_idx=parent_of_idx,
            root_name=root_name,
            anim_index=anim_index,
            fps=fps,
            use_surface_markers=use_surface_markers,
            max_markers_per_bone=max_markers,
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
        animation_name: str = "marker_animation",
        frame_time: Optional[float] = None,
        **kwargs
    ) -> None:
        """Exporte l'animation résolue dans le GLB/glTF cible sous forme de vraies pistes glTF."""
        gltf = load_gltf_any(target_model_path)
        node_map: Dict[str, int] = {}
        for idx, node in enumerate(gltf.nodes):
            if node.name:
                node_map[node.name] = idx
                node_map[self.canonical_bone_name(node.name)] = idx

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
