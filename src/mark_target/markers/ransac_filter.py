"""Module markers.ransac_filter
=======================================
Filtre algébrique robuste RANSAC et métrique de déformation élastique Green-Lagrange :
- Élimination des marqueurs aberrants (occlusions, glissements, bruit optique) par consensus déterministe
- Tenseur intrinsèque de Green-Lagrange dans le sous-espace tangent de rang r (2D surface ou 3D volume)
"""

from __future__ import annotations
from itertools import combinations
import numpy as np
from typing import Optional, Tuple
from mark_target.core.kabsch import kabsch_rotation


def ransac_kabsch_alignment(
    P_rest: np.ndarray,
    P_current: np.ndarray,
    inlier_threshold: Optional[float] = None,
    max_iterations: int = 40,
    min_inlier_ratio: float = 0.5,
    relative_threshold: float = 0.15,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """
    Estime la rotation optimale via consensus robuste déterministe RANSAC.
    Rejette les marqueurs aberrants (outliers) causés par les occlusions ou glissements de peau.
    """
    A = np.asarray(P_rest, dtype=np.float64)
    B = np.asarray(P_current, dtype=np.float64)
    n = A.shape[0]

    if n < 3:
        raise ValueError(f"RANSAC requiert au moins 3 points, reçu {n}")

    # Si 3 points seulement, Kabsch standard direct (aucun sous-échantillon de taille 3 distinct)
    if n == 3:
        R, _, _, rms, _ = kabsch_rotation(A, B)
        return R, np.ones(n, dtype=bool), rms, n

    # Seuil adaptatif à l'échelle du nuage si inlier_threshold n'est pas imposé explicitement
    A_c = A - A.mean(axis=0)
    cloud_radius = float(np.sqrt(np.mean(np.sum(A_c * A_c, axis=1))))
    eff_threshold = (
        float(inlier_threshold)
        if inlier_threshold is not None
        else max(cloud_radius * float(relative_threshold), 1e-4)
    )

    # Contrôle rapide de consensus intégral : si la solution globale Kabsch
    # satisfait déjà tous les points sous le seuil, aucun sous-ensemble ne peut la battre.
    try:
        R_full, cent_A_full, cent_B_full, rms_full, _ = kabsch_rotation(A, B)
        t_full = cent_B_full - cent_A_full @ R_full.T
        res_full = np.linalg.norm(B - (A @ R_full.T + t_full), axis=1)
        if np.all(res_full < eff_threshold):
            return R_full, np.ones(n, dtype=bool), rms_full, n
    except ValueError:
        pass

    rng = np.random.default_rng(seed)

    best_inlier_count = 0
    best_inlier_mask = np.zeros(n, dtype=bool)
    best_R = np.eye(3, dtype=np.float64)
    best_rms = float("inf")

    if n <= 5:
        sample_candidates = [np.array(comb, dtype=np.int64) for comb in combinations(range(n), 3)]
    else:
        sample_candidates = [rng.choice(n, size=3, replace=False) for _ in range(max_iterations)]

    for sample_indices in sample_candidates:
        pts_A_sample = A[sample_indices]
        pts_B_sample = B[sample_indices]

        try:
            R_cand, cent_A_s, cent_B_s, _, _ = kabsch_rotation(pts_A_sample, pts_B_sample)
        except ValueError:
            continue

        # 2. Translation candidate issue uniquement de l'échantillon sain
        t_cand = cent_B_s - cent_A_s @ R_cand.T

        # 3. Prédiction globale sur l'ensemble des N points
        B_pred = A @ R_cand.T + t_cand
        residuals = np.linalg.norm(B - B_pred, axis=1)

        # 4. Décompte du consensus avec départage par RMS minimal
        inliers = residuals < eff_threshold
        inlier_count = int(np.sum(inliers))
        cand_rms = (
            float(np.sqrt(np.mean(residuals[inliers] ** 2)))
            if inlier_count > 0
            else float("inf")
        )

        if (inlier_count > best_inlier_count) or (
            inlier_count == best_inlier_count and inlier_count >= 3 and cand_rms < best_rms
        ):
            best_inlier_count = inlier_count
            best_inlier_mask = inliers
            best_R = R_cand
            best_rms = cand_rms

            if inlier_count == n and cand_rms < eff_threshold * 0.1:
                break

    # 5. Repli propre si le consensus est sous le seuil minimal requis
    min_required = max(3, int(np.ceil(n * float(min_inlier_ratio))))
    if best_inlier_count < min_required:
        R_fb, _, _, rms_fb, _ = kabsch_rotation(A, B)
        return R_fb, np.ones(n, dtype=bool), rms_fb, n

    # 6. Raffinement final par Kabsch (compatible coplanaire) sur tous les inliers validés
    A_inliers = A[best_inlier_mask]
    B_inliers = B[best_inlier_mask]
    best_R, cent_A_in, cent_B_in, _, _ = kabsch_rotation(A_inliers, B_inliers)
    t_final = cent_B_in - cent_A_in @ best_R.T
    diff = B_inliers - (A_inliers @ best_R.T + t_final)
    best_rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    return best_R, best_inlier_mask, best_rms, best_inlier_count


def compute_green_lagrange_strain(
    P_rest: np.ndarray,
    P_current: np.ndarray,
    regularization: float = 1e-10,
) -> Tuple[np.ndarray, float]:
    """
    Calcule le tenseur de déformation intrinsèque de Green-Lagrange dans le sous-espace
    tangent de rang r (r=2 pour une surface coplanaire/3 points, r=3 pour un volume 3D) :
    E_sub = 0.5 * (F_sub^T @ F_sub - I_r)
    
    Élimine l'écrasement normal fantôme (0.50) sur les marqueurs de peau coplanaires.
    """
    A = np.asarray(P_rest, dtype=np.float64)
    B = np.asarray(P_current, dtype=np.float64)

    if A.shape[0] < 3:
        return np.zeros((3, 3), dtype=np.float64), 0.0

    A_c = A - A.mean(axis=0)
    B_c = B - B.mean(axis=0)

    # Extraire la base orthonormée du sous-espace tangent non dégénéré de A_c
    _, S, Vt = np.linalg.svd(A_c, full_matrices=False)
    if S[0] < 1e-10:
        return np.zeros((3, 3), dtype=np.float64), 0.0

    rank = int(np.sum(S > S[0] * 1e-4))
    if rank < 2:
        return np.zeros((3, 3), dtype=np.float64), 0.0

    U_r = Vt[:rank].T  # (3, r) directions tangentes de référence
    A_sub = A_c @ U_r   # (N, r)

    cov_AA = A_sub.T @ A_sub + regularization * np.eye(rank, dtype=np.float64)
    cov_AB = A_sub.T @ B_c

    try:
        Ft_sub = np.linalg.solve(cov_AA, cov_AB)  # (r, 3)
        F_sub = Ft_sub.T                           # (3, r)
    except np.linalg.LinAlgError:
        return np.zeros((3, 3), dtype=np.float64), 0.0

    C_sub = F_sub.T @ F_sub  # (r, r)
    E_sub = 0.5 * (C_sub - np.eye(rank, dtype=np.float64))
    strain_energy = float(np.linalg.norm(E_sub, ord="fro"))

    # Plonger E_sub dans R^(3x3) pour compatibilité de forme de sortie
    E_3d = U_r @ E_sub @ U_r.T
    return E_3d, strain_energy