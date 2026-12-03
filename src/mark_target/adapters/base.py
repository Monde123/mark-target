"""
Module adapters.base
============================
Interfaces de base (Protocols / Abstract Classes) pour les entrées et sorties.
Permet d'accueillir n'importe quel format (PK, BVH, Mixamo, GLB/glTF, VRM, MoCap).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import numpy as np


@dataclass
class TargetSkeleton:
    """Structure standardisée d'un rig ou squelette cible."""
    rest_rotations: Dict[str, np.ndarray]  # {bone_name: quat_rest [w, x, y, z] monde}
    parents: Dict[str, Optional[str]]       # {bone_name: parent_name or None}
    raw_names: Optional[Dict[str, str]] = None  # {nom_canonique: nom_dans_le_fichier}
    bind_local_rotations: Optional[Dict[str, np.ndarray]] = None  # {bone_name: quat_local [w, x, y, z]}
    bind_local_translations: Optional[Dict[str, np.ndarray]] = None  # {bone_name: vec3_local}
    rest_positions: Optional[Dict[str, np.ndarray]] = None  # {bone_name: position_3d_repos_monde}
    non_joint_parent_rotations: Optional[Dict[str, np.ndarray]] = None  # {root_bone: quat_parent_monde}
    non_joint_parent_matrices: Optional[Dict[str, np.ndarray]] = None   # {root_bone: mat4_parent_monde}
    raw_node_indices: Optional[Dict[str, int]] = None  # {bone_name: gltf_node_index}
    root_name: str = "Hips"
    fps: float = 30.0


@dataclass
class MarkerFrameSequence:
    """Séquence temporelle de positions 3D de marqueurs."""
    frames_markers: List[Dict[str, np.ndarray]]  # liste de {bone_name: (N, 3)}
    rest_markers: Dict[str, np.ndarray]          # {bone_name: (N, 3)}
    weights: Optional[Dict[str, np.ndarray]] = None  # {bone_name: (N,)}
    root_rotations: Optional[List[np.ndarray]] = None  # liste de [w, x, y, z] pour la racine si dispo
    root_translations: Optional[np.ndarray] = None     # (n_frames, 3) position monde de la racine
    joint_rotations: Optional[List[Dict[str, np.ndarray]]] = None  # rotations monde [w, x, y, z]
    joint_positions: Optional[List[Dict[str, np.ndarray]]] = None  # positions monde des pivots (3,)
    rest_joint_positions: Optional[Dict[str, np.ndarray]] = None     # positions monde repos des pivots (3,)
    parents: Optional[Dict[str, Optional[str]]] = None
    fps: float = 30.0
    source_kind: str = "markers"
    metadata: Dict[str, Any] = field(default_factory=dict)


class SourceAdapter(ABC):
    """Adaptateur abstrait transformant une source quelconque en séquence de marqueurs."""

    @abstractmethod
    def load(self, source_path: str, **kwargs) -> MarkerFrameSequence:
        """Charge le fichier source et extrait la séquence de marqueurs."""
        pass


class TargetAdapter(ABC):
    """Adaptateur abstrait pour charger le squelette cible et exporter l'animation calculée."""

    @abstractmethod
    def load_skeleton(self, target_model_path: str, **kwargs) -> TargetSkeleton:
        """Charge la bind pose et la hiérarchie du modèle cible."""
        pass

    @abstractmethod
    def export_animation(
        self,
        target_model_path: str,
        output_path: str,
        animation_clip: List[Dict[str, Any]],
        skeleton: TargetSkeleton,
        **kwargs
    ) -> None:
        """Exporte l'animation résolue sur le modèle cible."""
        pass
