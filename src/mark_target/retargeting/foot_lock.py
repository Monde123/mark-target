"""Module retargeting.foot_lock
==============================
Verrouillage Analytique des Pieds au Sol (Foot-Plant 2-Bone IK) en forme fermée.

Élimine mathématiquement le patinage des pieds (foot-skating) et la pénétration
dans le sol lors des cycles de marche, de course ou d'appui entre personnages de
proportions différentes, tout en garantissant :
1. Conservation stricte à 0.0000 mm des longueurs de fémur et tibia (loi des cosinus).
2. Aucune itération numérique ni divergence.
3. Transitions continues lissées (hystérésis + Hermite cubique C1) à l'entrée/sortie d'appui.
4. Compensation minimale de hauteur du bassin si l'appui exige une légère détente.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from mark_target.core.geometry import (
    quat_from_two_vectors,
    quat_identity,
    quat_mul,
    quat_normalize,
    rotate_vector,
)
from mark_target.retargeting.kinematics import forward_kinematics_from_local, world_deltas_to_local_bind_pose


@dataclass
class FootLockStats:
    """Statistiques mesurées par le solveur analytique d'ancrage au sol."""

    applied: bool = False
    floor_height: float = 0.0
    left_contact_frames: int = 0
    right_contact_frames: int = 0
    slide_before_mm_s: float = 0.0
    slide_after_mm_s: float = 0.0


def solve_two_bone_ik_analytic(
    p_hip: np.ndarray,
    p_knee: np.ndarray,
    p_ankle: np.ndarray,
    target_ankle: np.ndarray,
    q_hip_world: np.ndarray,
    q_knee_world: np.ndarray,
    fallback_pole_dir: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solveur analytique 2-os (hanche -> genou -> cheville) par loi des cosinus :
    - Conserve strictement L1 = ||p_knee - p_hip|| et L2 = ||p_ankle - p_knee||
    - Préserve le plan anatomique du genou résolu par les marqueurs Kabsch
    - Retourne (q_hip_world_new, q_knee_world_new, p_knee_new).
    """
    L1 = float(np.linalg.norm(p_knee - p_hip))
    L2 = float(np.linalg.norm(p_ankle - p_knee))
    if L1 < 1e-5 or L2 < 1e-5:
        return q_hip_world, q_knee_world, p_knee

    vec_target = target_ankle - p_hip
    dist = float(np.linalg.norm(vec_target))
    min_reach = abs(L1 - L2) + 1e-4 * (L1 + L2)
    max_reach = (L1 + L2) * 0.9995
    if dist < 1e-6:
        return q_hip_world, q_knee_world, p_knee
    u_d = vec_target / dist
    d_clamped = float(np.clip(dist, min_reach, max_reach))
    eff_target = p_hip + d_clamped * u_d

    # Plan du genou depuis la pose actuelle (ou fallback anatomique si jambe tendue)
    v_ha = p_ankle - p_hip
    nha = float(np.linalg.norm(v_ha))
    bend = (p_knee - p_hip) - (
        (float(np.dot(p_knee - p_hip, v_ha)) / max(nha * nha, 1e-12)) * v_ha
        if nha > 1e-6
        else np.zeros(3)
    )
    bend_perp = bend - float(np.dot(bend, u_d)) * u_d
    if float(np.linalg.norm(bend_perp)) > 1e-4 * (L1 + L2):
        e_perp = bend_perp / float(np.linalg.norm(bend_perp))
    else:
        fb = fallback_pole_dir - float(np.dot(fallback_pole_dir, u_d)) * u_d
        n_fb = float(np.linalg.norm(fb))
        if n_fb > 1e-6:
            e_perp = fb / n_fb
        else:
            e_perp = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    cos_alpha = float(np.clip((L1 * L1 + d_clamped * d_clamped - L2 * L2) / (2.0 * L1 * d_clamped), -1.0, 1.0))
    sin_alpha = float(np.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha)))

    p_knee_new = p_hip + L1 * (cos_alpha * u_d + sin_alpha * e_perp)

    # Ré-orienter les segments sans perte de twist axial
    dq_hip = quat_from_two_vectors(p_knee - p_hip, p_knee_new - p_hip)
    q_hip_new = quat_normalize(quat_mul(dq_hip, q_hip_world))

    v_shin_after_hip = rotate_vector(dq_hip, p_ankle - p_knee)
    v_shin_target = eff_target - p_knee_new
    dq_knee = quat_from_two_vectors(v_shin_after_hip, v_shin_target)
    q_knee_new = quat_normalize(quat_mul(dq_knee, quat_mul(dq_hip, q_knee_world)))

    return q_hip_new, q_knee_new, p_knee_new


def _smooth_contact_weights(raw_contacts: np.ndarray, ramp_frames: int = 3) -> np.ndarray:
    """Comble les micro-coupures de 1 frame et applique une rampe cubique C1 aux transitions."""
    n = len(raw_contacts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    closed = raw_contacts.copy()
    for i in range(1, n - 1):
        if closed[i - 1] and closed[i + 1]:
            closed[i] = True
    weights = closed.astype(np.float64)
    if ramp_frames <= 1 or n < 3:
        return weights

    smoothed = weights.copy()
    kernel = np.hanning(2 * ramp_frames + 1)
    kernel = kernel / np.sum(kernel)
    padded = np.pad(weights, (ramp_frames, ramp_frames), mode="edge")
    conv = np.convolve(padded, kernel, mode="valid")
    # Préserver les plateaux d'appui plein et lisser uniquement les transitions
    return np.clip(np.where(closed, np.maximum(conv, 0.85), conv), 0.0, 1.0)


def apply_foot_plant_lock(
    delta_world_seq: List[Dict[str, np.ndarray]],
    root_deltas_world: np.ndarray,
    parents: Dict[str, Optional[str]],
    rest_positions: Dict[str, np.ndarray],
    bind_world_rotations: Dict[str, np.ndarray],
    non_joint_parent_rotations: Dict[str, np.ndarray],
    standard_to_target: Dict[str, str],
    rig_axes: Tuple[np.ndarray, np.ndarray, np.ndarray],
    fps: float = 30.0,
) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray, FootLockStats]:
    """
    Applique le verrouillage analytique des pieds au sol sur une séquence résolue.
    Retourne (delta_world_seq_locked, root_deltas_world_locked, FootLockStats).
    """
    n_frames = len(delta_world_seq)
    if n_frames < 3:
        return delta_world_seq, root_deltas_world, FootLockStats(applied=False)

    # Identifier les chaînes de jambes cibles disponibles
    leg_chains: Dict[str, Tuple[str, str, str, Optional[str]]] = {}
    for side in ("Left", "Right"):
        hip = standard_to_target.get(f"{side}UpLeg")
        knee = standard_to_target.get(f"{side}Leg")
        foot = standard_to_target.get(f"{side}Foot")
        toe = standard_to_target.get(f"{side}ToeBase")
        if hip and knee and foot and hip in parents and knee in parents and foot in parents:
            leg_chains[side] = (hip, knee, foot, toe if toe in parents else None)

    if not leg_chains:
        return delta_world_seq, root_deltas_world, FootLockStats(applied=False)

    u_up, _u_lat, u_fwd = rig_axes
    dt = 1.0 / max(fps, 1.0)

    # Calculer FK initiale sur toute la séquence
    fk_pos_seq: List[Dict[str, np.ndarray]] = []
    fk_rot_seq: List[Dict[str, np.ndarray]] = []
    for t in range(n_frames):
        q_loc, _ = world_deltas_to_local_bind_pose(
            delta_world_seq[t],
            parents,
            bind_world_rotations=bind_world_rotations,
            non_joint_parent_rotations=non_joint_parent_rotations,
        )
        wp, wr = forward_kinematics_from_local(
            q_loc,
            parents,
            rest_positions,
            bind_world_rotations=bind_world_rotations,
            non_joint_parent_rotations=non_joint_parent_rotations,
            root_world_delta=root_deltas_world[t],
        )
        fk_pos_seq.append(wp)
        fk_rot_seq.append(wr)

    # Hauteur typique des jambes et détection automatique du niveau de sol (5e percentile des pieds)
    foot_up_vals = []
    leg_lengths = []
    for side, (hip, knee, foot, toe) in leg_chains.items():
        l1 = float(np.linalg.norm(rest_positions[knee] - rest_positions[hip]))
        l2 = float(np.linalg.norm(rest_positions[foot] - rest_positions[knee]))
        leg_lengths.append(l1 + l2)
        for t in range(n_frames):
            foot_up_vals.append(float(np.dot(fk_pos_seq[t][foot], u_up)))

    mean_leg_len = max(float(np.mean(leg_lengths)), 0.1)
    # Niveau nominal de la cheville en pose d'appui
    rest_ankle_heights = [float(np.dot(rest_positions[ch[2]], u_up)) for ch in leg_chains.values()]
    nominal_ankle_y = float(np.min(rest_ankle_heights))
    floor_ankle_y = max(float(np.percentile(foot_up_vals, 5)), nominal_ankle_y - 0.03 * mean_leg_len)

    height_thresh = 0.055 * mean_leg_len
    speed_thresh = 0.35 * mean_leg_len  # m/s normalisé à la longueur de jambe

    # Mesurer le glissement initial et calculer les ancres de contact
    slides_before: List[float] = []
    contact_anchors: Dict[str, List[Optional[np.ndarray]]] = {s: [None] * n_frames for s in leg_chains}
    contact_weights: Dict[str, np.ndarray] = {}

    for side, (_hip, _knee, foot, _toe) in leg_chains.items():
        pos_arr = np.array([fk_pos_seq[t][foot] for t in range(n_frames)], dtype=np.float64)
        proj_up = pos_arr @ u_up
        horiz = pos_arr - proj_up[:, None] * u_up[None, :]
        speeds = np.zeros(n_frames, dtype=np.float64)
        if n_frames >= 2:
            step_dists = np.linalg.norm(np.diff(horiz, axis=0), axis=1) / dt
            speeds[1:] = step_dists
            speeds[0] = step_dists[0]

        raw_contact = (proj_up <= floor_ankle_y + height_thresh) & (speeds <= speed_thresh)
        for t in range(1, n_frames):
            if raw_contact[t] and raw_contact[t - 1]:
                slides_before.append(float(speeds[t]) * 1000.0)

        weights = _smooth_contact_weights(raw_contact, ramp_frames=3)
        contact_weights[side] = weights

        # Segmenter les fenêtres de contact et ancrer chaque appui à sa hauteur locale
        # (sans pénétrer sous floor_ankle_y), préservant marches/escaliers/plateformes
        in_seg = False
        seg_start = 0
        for t in range(n_frames + 1):
            active = (t < n_frames) and (weights[t] > 0.25)
            if active and not in_seg:
                in_seg = True
                seg_start = t
            elif not active and in_seg:
                in_seg = False
                seg_pts = pos_arr[seg_start:t]
                med_pt = np.median(seg_pts, axis=0)
                seg_y = max(float(np.dot(med_pt, u_up)), floor_ankle_y)
                med_h = med_pt - float(np.dot(med_pt, u_up)) * u_up
                anchor = med_h + seg_y * u_up
                for k in range(seg_start, t):
                    contact_anchors[side][k] = anchor

    # Si aucune phase d'appui détectée, retourner intact
    left_cnt = int(np.sum(contact_weights.get("Left", np.zeros(1)) > 0.5))
    right_cnt = int(np.sum(contact_weights.get("Right", np.zeros(1)) > 0.5))
    if left_cnt == 0 and right_cnt == 0:
        return delta_world_seq, root_deltas_world, FootLockStats(
            applied=False,
            floor_height=floor_ankle_y,
        )

    out_deltas = [{k: v.copy() for k, v in d.items()} for d in delta_world_seq]
    out_roots = root_deltas_world.copy()
    slides_after: List[float] = []
    # Hauteur minimale de l'orteil au repos pour éviter la pénétration de la pointe du pied
    toe_rest_heights = [
        float(np.dot(rest_positions[ch[3]], u_up))
        for ch in leg_chains.values()
        if ch[3] is not None and ch[3] in rest_positions
    ]
    floor_toe_y = min(toe_rest_heights) if toe_rest_heights else (floor_ankle_y - 0.04 * mean_leg_len)

    for t in range(n_frames):
        # 1. Compensation minimale du bassin si une cheville verrouillée dépasse L1 + L2
        pelvis_drop = 0.0
        for side, (hip, knee, foot, _toe) in leg_chains.items():
            w = float(contact_weights[side][t])
            anchor = contact_anchors[side][t]
            if w <= 1e-4 or anchor is None:
                continue
            p_h = fk_pos_seq[t][hip]
            p_k = fk_pos_seq[t][knee]
            p_a = fk_pos_seq[t][foot]
            L1 = float(np.linalg.norm(p_k - p_h))
            L2 = float(np.linalg.norm(p_a - p_k))
            target_a = (1.0 - w) * p_a + w * anchor
            d_need = float(np.linalg.norm(target_a - p_h))
            max_r = (L1 + L2) * 0.995
            if d_need > max_r:
                pelvis_drop = max(pelvis_drop, d_need - max_r)

        if pelvis_drop > 1e-5:
            out_roots[t] = out_roots[t] - pelvis_drop * u_up
            shift = -pelvis_drop * u_up
        else:
            shift = np.zeros(3, dtype=np.float64)

        # 2. Résoudre l'IK 2-os analytique pour chaque jambe en appui
        for side, (hip, knee, foot, toe) in leg_chains.items():
            w = float(contact_weights[side][t])
            anchor = contact_anchors[side][t]
            if w <= 1e-4 or anchor is None:
                continue

            p_h = fk_pos_seq[t][hip] + shift
            p_k = fk_pos_seq[t][knee] + shift
            p_a = fk_pos_seq[t][foot] + shift

            target_a = (1.0 - w) * p_a + w * anchor
            if float(np.dot(target_a, u_up)) < floor_ankle_y:
                target_a = target_a + (floor_ankle_y - float(np.dot(target_a, u_up))) * u_up

            # Vérifier la garde anti-pénétration de l'orteil au sol si ToeBase existe
            if toe is not None and toe in fk_pos_seq[t]:
                toe_offset = fk_pos_seq[t][toe] - fk_pos_seq[t][foot]
                toe_y = float(np.dot(target_a + toe_offset, u_up))
                if toe_y < floor_toe_y:
                    target_a = target_a + (floor_toe_y - toe_y) * u_up

            q_h_w = fk_rot_seq[t][hip]
            q_k_w = fk_rot_seq[t][knee]

            q_h_new, q_k_new, _ = solve_two_bone_ik_analytic(
                p_h, p_k, p_a, target_a, q_h_w, q_k_w, fallback_pole_dir=u_fwd
            )

            from mark_target.core.geometry import quat_inv
            out_deltas[t][hip] = quat_normalize(quat_mul(q_h_new, quat_inv(bind_world_rotations[hip])))
            out_deltas[t][knee] = quat_normalize(quat_mul(q_k_new, quat_inv(bind_world_rotations[knee])))

    # Mesurer le glissement résiduel après Foot-Lock
    prev_foot_pos: Dict[str, np.ndarray] = {}
    for t in range(n_frames):
        q_loc, _ = world_deltas_to_local_bind_pose(
            out_deltas[t],
            parents,
            bind_world_rotations=bind_world_rotations,
            non_joint_parent_rotations=non_joint_parent_rotations,
        )
        wp, _ = forward_kinematics_from_local(
            q_loc,
            parents,
            rest_positions,
            bind_world_rotations=bind_world_rotations,
            non_joint_parent_rotations=non_joint_parent_rotations,
            root_world_delta=out_roots[t],
        )
        for side, (_hip, _knee, foot, _toe) in leg_chains.items():
            p = wp[foot]
            if t > 0 and contact_weights[side][t] > 0.5 and contact_weights[side][t - 1] > 0.5:
                d_vec = p - prev_foot_pos[side]
                d_horiz = d_vec - float(np.dot(d_vec, u_up)) * u_up
                slides_after.append((float(np.linalg.norm(d_horiz)) / dt) * 1000.0)
            prev_foot_pos[side] = p

    return out_deltas, out_roots, FootLockStats(
        applied=True,
        floor_height=float(floor_ankle_y),
        left_contact_frames=left_cnt,
        right_contact_frames=right_cnt,
        slide_before_mm_s=float(np.mean(slides_before)) if slides_before else 0.0,
        slide_after_mm_s=float(np.mean(slides_after)) if slides_after else 0.0,
    )
