"""
Module markers.tracker
==============================
Suivi et reconstruction temporelle des marqueurs:
- Évaluation des positions 3D des marqueurs par frame à partir d'un maillage déformé
- Calcul des poids de confiance / rigidité par marqueur (ex: pureté LBS)
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple

def extract_markers_positions(
    deformed_vertices: np.ndarray,
    markers_definition: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Extrait les coordonnées 3D des marqueurs d'une frame.
    
    markers_definition: dict {bone_name: vertex_indices_array}
    deformed_vertices: ndarray (V, 3) des sommets déformés à la frame t
    
    Retourne:
        dict {bone_name: ndarray (N_markers, 3)}
    """
    deformed_vertices = np.asarray(deformed_vertices, dtype=np.float64)
    positions = {}
    for bone_name, v_ids in markers_definition.items():
        v_ids = np.asarray(v_ids, dtype=np.int64)
        positions[bone_name] = deformed_vertices[v_ids]
    return positions

def compute_marker_stability_weights(
    skinning_weights: np.ndarray,
    marker_vertex_ids: np.ndarray,
    target_joint_idx: int,
    min_weight: float = 0.05,
) -> np.ndarray:
    """
    Calcule un vecteur de poids de confiance bien conditionné pour un ensemble de marqueurs.
    Favorise les sommets fortement liés à l'os cible tout en conservant un plancher min_weight
    afin de ne pas effondrer le rang du nuage 3D lors de l'alignement pondéré.
    """
    v_ids = np.asarray(marker_vertex_ids, dtype=np.int64)
    w_mat = skinning_weights[v_ids]  # (N_markers, N_joints)

    own = np.clip(w_mat[:, target_joint_idx], 0.0, 1.0)
    sorted_w = np.sort(w_mat, axis=1)
    second = sorted_w[:, -2] if sorted_w.shape[1] >= 2 else np.zeros_like(own)
    margin = np.clip(own - second, 0.0, 1.0)

    # Pondération lisse avec plancher de sécurité anti-effondrement de rang
    raw_weights = own * (0.20 + 0.80 * margin)
    weights = np.maximum(raw_weights, float(min_weight))
    if float(np.sum(weights)) <= 1e-8:
        return np.ones(len(v_ids), dtype=np.float64)

    return weights.astype(np.float64)


def evaluate_barycentric_markers(
    deformed_vertices: np.ndarray,
    faces: np.ndarray,
    barycentric_attachments: List[Tuple[int, np.ndarray]],
) -> np.ndarray:
    """Évalue les positions 3D d'une liste de marqueurs barycentriques sur un maillage déformé."""
    verts = np.asarray(deformed_vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if not barycentric_attachments:
        return np.zeros((0, 3), dtype=np.float64)

    out = np.zeros((len(barycentric_attachments), 3), dtype=np.float64)
    for idx, (f_idx, bary) in enumerate(barycentric_attachments):
        tri = verts[tris[f_idx]]
        out[idx] = bary[0] * tri[0] + bary[1] * tri[1] + bary[2] * tri[2]
    return out