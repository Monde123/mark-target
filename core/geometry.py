"""
Module core.geometry
============================
Opérations d'algèbre 3D purement basées sur NumPy:
- Quaternions avec convention [w, x, y, z]
- Conversions matrices de rotation (3x3) <-> quaternions
- Rotation de vecteurs
"""
from __future__ import annotations

import numpy as np
from typing import Union, Sequence


def quat_normalize(q: Union[np.ndarray, Sequence[float]], eps: float = 1e-12) -> np.ndarray:
    """Normalise un quaternion [w, x, y, z]."""
    q_arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q_arr)
    if norm < eps or not np.isfinite(norm):
        raise ValueError(f"Quaternion invalide ou norme proche de zéro: {norm}")
    return q_arr / norm


def quat_identity() -> np.ndarray:
    """Retourne le quaternion identité [1.0, 0.0, 0.0, 0.0]."""
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Calcule le conjugué/inverse d'un quaternion unitaire [w, x, y, z]."""
    q_norm = quat_normalize(q)
    return np.array([q_norm[0], -q_norm[1], -q_norm[2], -q_norm[3]], dtype=np.float64)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Alias pour quat_inv : conjugué d'un quaternion [w, -x, -y, -z]."""
    return quat_inv(q)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiplie deux quaternions a et b (convention [w, x, y, z])."""
    aw, ax, ay, az = quat_normalize(a)
    bw, bx, by, bz = quat_normalize(b)
    return quat_normalize(np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], dtype=np.float64))


def rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fait tourner un vecteur 3D v par le quaternion unitaire q [w, x, y, z] (formule de Rodrigues)."""
    q_norm = quat_normalize(q)
    v_arr = np.asarray(v, dtype=np.float64)
    w = q_norm[0]
    u = q_norm[1:4]
    t = 2.0 * np.cross(u, v_arr)
    return v_arr + w * t + np.cross(u, t)


def quat_from_two_vectors(u: np.ndarray, v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Calcule le quaternion de rotation minimale alignant le vecteur u sur v."""
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
    norm_u = np.linalg.norm(u_arr)
    norm_v = np.linalg.norm(v_arr)
    if norm_u < eps or norm_v < eps:
        return quat_identity()
    u_norm = u_arr / norm_u
    v_norm = v_arr / norm_v

    dot = float(np.dot(u_norm, v_norm))
    if dot >= 1.0 - eps:
        return quat_identity()
    if dot <= -1.0 + eps:
        # 180 degrés : trouver un axe orthogonal
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u_norm[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(u_norm, ortho)
        axis /= np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)

    axis = np.cross(u_norm, v_norm)
    w = 1.0 + dot
    return quat_normalize(np.array([w, axis[0], axis[1], axis[2]], dtype=np.float64))


def matrix_to_quaternion(R: np.ndarray, ortho_tol: float = 1e-4) -> np.ndarray:
    """Convertit une matrice de rotation 3x3 propre et orthogonale en quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"R doit avoir la forme (3,3), reçu {R.shape}")
    if not np.isfinite(R).all():
        raise ValueError("R contient des valeurs non finies (NaN / Inf)")

    # Contrôle d'orthogonalité (R^T R = I_3) pour rejeter tout cisaillement ou mise à l'échelle
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3, dtype=np.float64), ord="fro"))
    if ortho_err > ortho_tol:
        raise ValueError(
            f"R n'est pas orthogonale (||R^T R - I||_F = {ortho_err:.2e} > {ortho_tol})"
        )

    # Anti-réflexion si nécessaire
    det = np.linalg.det(R)
    if det < 0.0:
        raise ValueError(f"R contient une réflexion (det={det:.4f})")

    t = np.trace(R)
    if t > 0.0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = np.array([
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        ])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 1e-12))
        q = np.array([
            (R[2, 1] - R[1, 2]) / s,
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
        ])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 1e-12))
        q = np.array([
            (R[0, 2] - R[2, 0]) / s,
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
        ])
    else:
        s = 2.0 * np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 1e-12))
        q = np.array([
            (R[1, 0] - R[0, 1]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
        ])
    return quat_normalize(q)


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convertit un quaternion [w, x, y, z] en matrice de rotation 3x3."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1.0 - 2.0*(y*y + z*z), 2.0*(x*y - z*w),       2.0*(x*z + y*w)],
        [2.0*(x*y + z*w),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z - x*w)],
        [2.0*(x*z - y*w),       2.0*(y*z + x*w),       1.0 - 2.0*(x*x + y*y)],
    ], dtype=np.float64)


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Distance géodésique angulaire (en radians) entre deux quaternions sur SO(3)."""
    q1_n = quat_normalize(q1)
    q2_n = quat_normalize(q2)
    dot = abs(float(np.dot(q1_n, q2_n)))
    dot = min(1.0, max(-1.0, dot))
    return 2.0 * float(np.arccos(dot))

def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Projette une matrice 3x3 sur la variété SO(3) par décomposition SVD (det = +1)."""
    M_arr = np.asarray(M, dtype=np.float64)
    if M_arr.shape != (3, 3) or not np.isfinite(M_arr).all():
        raise ValueError("Matrice 3x3 finie requise pour la projection sur SO(3)")
    U, _, Vt = np.linalg.svd(M_arr)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float, eps: float = 1e-12) -> np.ndarray:
    """Construit un quaternion unitaire [w, x, y, z] à partir d'un axe et d'un angle en radians."""
    ax = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(ax))
    if norm < eps or abs(angle_rad) < eps:
        return quat_identity()
    u = ax / norm
    half = 0.5 * float(angle_rad)
    return quat_normalize(np.array([np.cos(half), *(np.sin(half) * u)], dtype=np.float64))


def quat_to_axis_angle(q: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, float]:
    """Extrait (axe unitaire, angle en radians in [0, pi]) d'un quaternion unitaire."""
    qn = quat_normalize(q)
    if qn[0] < 0.0:
        qn = -qn
    w = float(np.clip(qn[0], -1.0, 1.0))
    v = qn[1:4]
    v_norm = float(np.linalg.norm(v))
    if v_norm < eps:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    angle = 2.0 * float(np.arctan2(v_norm, w))
    return v / v_norm, angle


def swing_twist_decompose(
    q: np.ndarray,
    twist_axis: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Décomposition algébrique exacte Swing-Twist : q = q_swing * q_twist.
    - q_twist : rotation pure autour de `twist_axis` (roulis axial).
    - q_swing : rotation d'axe strictement orthogonal à `twist_axis` (flexion/abduction).
    """
    qn = quat_normalize(q)
    axis = np.asarray(twist_axis, dtype=np.float64).reshape(3)
    ax_norm = float(np.linalg.norm(axis))
    if ax_norm < eps:
        raise ValueError("L'axe de twist ne peut pas être nul.")
    u = axis / ax_norm

    proj = float(np.dot(qn[1:4], u)) * u
    twist_raw = np.array([qn[0], proj[0], proj[1], proj[2]], dtype=np.float64)
    twist_norm = float(np.linalg.norm(twist_raw))

    if twist_norm < eps:
        return qn.copy(), quat_identity()

    q_twist = twist_raw / twist_norm
    if q_twist[0] < 0.0:
        q_twist = -q_twist
    q_swing = quat_normalize(quat_mul(qn, quat_inv(q_twist)))
    if q_swing[0] < 0.0:
        q_swing = -q_swing
    return q_swing, q_twist


def orthonormal_frame_from_vectors(
    primary: np.ndarray,
    secondary_hint: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Construit une base orthonormée directe F in SO(3) (colonnes [e1, e2, e3], det = +1)
    telle que e1 = primary / ||primary|| et e2 est orthogonalisé vers secondary_hint.
    """
    p = np.asarray(primary, dtype=np.float64).reshape(3)
    np_norm = float(np.linalg.norm(p))
    if np_norm < eps:
        return np.eye(3, dtype=np.float64)
    e1 = p / np_norm

    s = np.asarray(secondary_hint, dtype=np.float64).reshape(3)
    s_proj = s - float(np.dot(s, e1)) * e1
    ns = float(np.linalg.norm(s_proj))
    if ns < eps:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(fallback, e1))) > 0.9:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback, e1))) > 0.9:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        s_proj = fallback - float(np.dot(fallback, e1)) * e1
        ns = float(np.linalg.norm(s_proj))
    e2 = s_proj / max(ns, eps)
    e3 = np.cross(e1, e2)
    e3 /= max(float(np.linalg.norm(e3)), eps)
    e2 = np.cross(e3, e1)
    return np.column_stack([e1, e2, e3])
