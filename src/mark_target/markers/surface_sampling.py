"""
Module markers.surface_sampling
=======================================
Outils d'échantillonnage de surface génériques et agnostiques :
- Découpage d'un maillage global en sous-maillages (submeshes) par dominance de poids
- Farthest Point Sampling (FPS) pour garantir l'espacement et la non-colinéarité
- Calcul de marqueurs basés sur barycentres de triangles ou sommets discrets
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple, Optional


def segment_submesh_by_mask(
    faces: np.ndarray,
    vert_mask: np.ndarray,
    min_vert_in_face: int = 3
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrait un sous-maillage à partir d'un masque booléen sur les sommets.
    
    Retourne:
        sub_faces: Faces réindexées relatives au sous-maillage (M, 3)
        global_vert_ids: Indices des sommets dans le maillage source original (K,)
    """
    faces = np.asarray(faces, dtype=np.int64)
    vert_mask = np.asarray(vert_mask, dtype=bool)

    if faces.size == 0:
        return np.zeros((0, 3), dtype=np.int64), np.where(vert_mask)[0]

    # Un triangle valide du sous-maillage requiert ses 3 sommets dans le masque
    effective_min = max(int(min_vert_in_face), 3)
    face_mask = np.sum(vert_mask[faces.ravel()].reshape(-1, 3), axis=1) >= effective_min
    global_vert_ids = np.where(vert_mask)[0]

    old_to_new = -np.ones(len(vert_mask), dtype=np.int64)
    old_to_new[global_vert_ids] = np.arange(len(global_vert_ids))

    sub_faces = old_to_new[faces[face_mask]]
    valid_face_rows = np.all(sub_faces >= 0, axis=1)
    sub_faces = sub_faces[valid_face_rows]

    return sub_faces, global_vert_ids


def build_bone_submeshes(
    faces: np.ndarray,
    skinning_weights: np.ndarray,
    joint_indices_map: Dict[str, int],
    min_purity: float = 0.85,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Découpe le maillage en sous-parties rigides pour chaque segment squelettique.
    Filtre en priorité les sommets au coeur rigide de l'os (poids LBS >= min_purity)
    afin d'éviter les zones de pliure articulaire, avec repli progressif sur os fins.
    """
    dominant_joint = np.argmax(skinning_weights, axis=1)
    dominant_weight = np.max(skinning_weights, axis=1)
    submeshes = {}

    for bone_name, joint_idx in joint_indices_map.items():
        base_mask = (dominant_joint == joint_idx)
        if base_mask.sum() < 3:
            continue

        # Sélectionner le noyau rigide loin des articulations (repli progressif si os fin)
        vert_mask = base_mask
        for thresh in (min_purity, 0.70, 0.50, 0.0):
            cand_mask = base_mask & (dominant_weight >= thresh)
            if cand_mask.sum() >= 4:
                vert_mask = cand_mask
                break

        sub_faces, vertex_ids = segment_submesh_by_mask(faces, vert_mask, min_vert_in_face=3)
        if len(vertex_ids) < 3:
            continue
        submeshes[bone_name] = {
            "vertex_ids": vertex_ids,
            "faces": sub_faces,
        }

    return submeshes
def farthest_point_sampling(
    points: np.ndarray,
    n_samples: int,
    initial_idx: Optional[int] = None
) -> List[int]:
    """
    Échantillonne n_samples points maximisant la distance mutuelle (FPS).
    Garantit une bonne assise spatiale pour la stabilité de l'algorithme Kabsch.
    """
    points = np.asarray(points, dtype=np.float64)
    n_points = points.shape[0]
    if n_points <= n_samples:
        return list(range(n_points))

    if initial_idx is None:
        initial_idx = 0

    chosen = [int(initial_idx)]
    dists = np.linalg.norm(points - points[chosen[0]][None, :], axis=1)

    for _ in range(n_samples - 1):
        dists[chosen] = -1.0
        next_idx = int(np.argmax(dists))
        chosen.append(next_idx)
        new_dists = np.linalg.norm(points - points[next_idx][None, :], axis=1)
        dists = np.minimum(dists, new_dists)

    return chosen

def sample_multi_markers_for_bone(
    rest_vertices: np.ndarray,
    candidate_vertex_ids: np.ndarray,
    joint_pivot: Optional[np.ndarray] = None,
    n_markers: int = 4,
    eps_collinear: float = 1e-3,
) -> Optional[np.ndarray]:
    """
    Sélectionne n_markers sommets non-colinéaires sur un os via FPS,
    amorcé au barycentre du noyau rigide de l'os (loin des pliures articulaires).
    
    Retourne les indices globaux des sommets choisis, ou None si non viable.
    """
    candidate_ids = np.asarray(candidate_vertex_ids, dtype=np.int64)
    if len(candidate_ids) < n_markers:
        return None

    candidate_pos = np.asarray(rest_vertices[candidate_ids], dtype=np.float64)
    # Amorçage au sommet le plus proche du barycentre du segment rigide (milieu de diaphyse)
    core_centroid = candidate_pos.mean(axis=0)
    dists_to_center = np.linalg.norm(candidate_pos - core_centroid[None, :], axis=1)
    seed_idx = int(np.argmin(dists_to_center))

    chosen_local = farthest_point_sampling(candidate_pos, n_markers, initial_idx=seed_idx)
    chosen_global = candidate_ids[chosen_local]

    # Vérification normalisée de non-colinéarité (rapport S1/S0 des points centrés)
    if n_markers >= 3:
        pts = np.asarray(rest_vertices[chosen_global], dtype=np.float64)
        pts_c = pts - pts.mean(axis=0)
        singular = np.linalg.svd(pts_c, compute_uv=False)
        if singular[0] < 1e-8 or (singular[1] / singular[0]) < eps_collinear:
            return None

    return chosen_global


def compute_barycentric_markers(
    vertices: np.ndarray,
    faces: np.ndarray,
    marker_points: np.ndarray,
) -> List[Tuple[int, np.ndarray]]:
    """
    Projette des points 3D arbitraires sur les triangles les plus proches du maillage
    et retourne [(face_idx, barycentric_weights (3,)), ...].
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    pts = np.asarray(marker_points, dtype=np.float64).reshape(-1, 3)

    tri_verts = verts[tris]  # (F, 3, 3)
    tri_centers = tri_verts.mean(axis=1)  # (F, 3)

    attachments: List[Tuple[int, np.ndarray]] = []
    for p in pts:
        # Sélectionner les triangles candidats les plus proches du centroïde
        dists = np.linalg.norm(tri_centers - p[None, :], axis=1)
        top_k = np.argsort(dists)[: min(16, len(tris))]
        best_dist = float("inf")
        best_f = int(top_k[0])
        best_bary = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        for f_idx in top_k:
            a, b, c = tri_verts[f_idx]
            v0 = b - a
            v1 = c - a
            v2 = p - a
            d00 = float(np.dot(v0, v0))
            d01 = float(np.dot(v0, v1))
            d11 = float(np.dot(v1, v1))
            d20 = float(np.dot(v2, v0))
            d21 = float(np.dot(v2, v1))
            denom = d00 * d11 - d01 * d01
            if abs(denom) < 1e-16:
                continue
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            bary = np.clip(np.array([u, v, w], dtype=np.float64), 0.0, 1.0)
            bary /= np.sum(bary)
            proj = bary[0] * a + bary[1] * b + bary[2] * c
            dist = float(np.linalg.norm(p - proj))
            if dist < best_dist:
                best_dist = dist
                best_f = int(f_idx)
                best_bary = bary

        attachments.append((best_f, best_bary))

    return attachments