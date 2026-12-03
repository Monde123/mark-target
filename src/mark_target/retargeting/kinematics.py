"""
Module retargeting.kinematics
=====================================
Gestion de la cinématique directe et inverse pour arbres squelettiques génériques:
- Conversion exacte des deltas monde vers les rotations locales en bind pose (world_deltas_to_local_bind_pose)
- Conversion des orientations globales en rotations relatives locales
- Résolution hiérarchique récursive et cinématique directe complète (FK)
- Application de corrections (ex: compensation d'orientation de root)
"""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple
from mark_target.core.geometry import quat_mul, quat_inv, quat_normalize, quat_identity, rotate_vector


def topological_bone_order(parents: Dict[str, Optional[str]]) -> List[str]:
    """Retourne les os triés topologiquement (parents avant enfants) et rejette tout cycle."""
    order: List[str] = []
    state: Dict[str, int] = {}  # 0=non visité, 1=en cours, 2=terminé

    def _visit(bone: str) -> None:
        st = state.get(bone, 0)
        if st == 2:
            return
        if st == 1:
            raise ValueError(f"Cycle parental détecté dans le squelette autour de '{bone}'.")
        state[bone] = 1
        p = parents.get(bone)
        if p is not None and p in parents:
            _visit(p)
        state[bone] = 2
        order.append(bone)

    for b in parents:
        if state.get(b, 0) == 0:
            _visit(b)
    return order


def world_deltas_to_local_bind_pose(
    delta_world: Dict[str, Optional[np.ndarray]],
    parents: Dict[str, Optional[str]],
    bind_world_rotations: Optional[Dict[str, np.ndarray]] = None,
    non_joint_parent_rotations: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Convertit des deltas de rotation monde ΔQ_W(bone) en :
    1) Q_local_anim(bone) : rotations locales exactes prêtes pour glTF / BVH / VRM
    2) Q_world_anim(bone) : orientations mondiales résultantes exactes

    Théorème d'exactitude hiérarchique :
        Q_world_anim(b) = ΔQ_W(b) * Q_bind_W(b)
        Q_local_anim(b) = Q_parent_world_anim(b)^(-1) * Q_world_anim(b)

    Propriétés garanties :
    - Aucune double rotation le long des chaînes (parent soustrait exactement).
    - Les os non mappés héritent de ΔQ_W(parent), préservant Q_local_anim == Q_bind_local.
    - Les nœuds parents non-articulaires (ex: Armature à +90° X) sont pris en compte
      via `non_joint_parent_rotations`, évitant tout basculement du squelette.
    """
    order = topological_bone_order(parents)
    bind_w = bind_world_rotations or {}
    nj_parent = non_joint_parent_rotations or {}

    resolved_delta: Dict[str, np.ndarray] = {}
    Q_world_anim: Dict[str, np.ndarray] = {}
    Q_local_anim: Dict[str, np.ndarray] = {}

    for b in order:
        d_raw = delta_world.get(b)
        parent = parents.get(b)
        if d_raw is not None:
            d_w = quat_normalize(d_raw)
        elif parent is not None and parent in resolved_delta:
            # L'os non animé suit rigidement son parent (zéro flexion locale parasite)
            d_w = resolved_delta[parent].copy()
        else:
            d_w = quat_identity()

        resolved_delta[b] = d_w
        q_bind_w = quat_normalize(bind_w[b]) if (b in bind_w and bind_w[b] is not None) else quat_identity()
        q_w_anim = quat_normalize(quat_mul(d_w, q_bind_w))
        Q_world_anim[b] = q_w_anim

        if parent is not None and parent in Q_world_anim:
            q_parent_w = Q_world_anim[parent]
        elif b in nj_parent and nj_parent[b] is not None:
            q_parent_w = quat_normalize(nj_parent[b])
        else:
            q_parent_w = quat_identity()

        Q_local_anim[b] = quat_normalize(quat_mul(quat_inv(q_parent_w), q_w_anim))

    return Q_local_anim, Q_world_anim


def forward_kinematics_from_local(
    Q_local: Dict[str, np.ndarray],
    parents: Dict[str, Optional[str]],
    rest_positions: Dict[str, np.ndarray],
    bind_world_rotations: Optional[Dict[str, np.ndarray]] = None,
    non_joint_parent_rotations: Optional[Dict[str, np.ndarray]] = None,
    root_world_delta: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Cinématique directe exacte depuis les rotations locales (glTF/rig) et les positions de repos :
    Retourne (world_positions, world_rotations).
    """
    order = topological_bone_order(parents)
    nj_parent = non_joint_parent_rotations or {}
    bind_w = bind_world_rotations or {}

    local_offsets: Dict[str, np.ndarray] = {}
    for b in order:
        p = parents.get(b)
        pos_b = np.asarray(rest_positions.get(b, np.zeros(3)), dtype=np.float64).reshape(3)
        if p is None or p not in rest_positions:
            local_offsets[b] = pos_b
        else:
            pos_p = np.asarray(rest_positions[p], dtype=np.float64).reshape(3)
            q_p_bind = quat_normalize(bind_w[p]) if p in bind_w else quat_identity()
            local_offsets[b] = rotate_vector(quat_inv(q_p_bind), pos_b - pos_p)

    world_pos: Dict[str, np.ndarray] = {}
    world_rot: Dict[str, np.ndarray] = {}
    root_shift = (
        np.asarray(root_world_delta, dtype=np.float64).reshape(3)
        if root_world_delta is not None
        else np.zeros(3, dtype=np.float64)
    )

    for b in order:
        p = parents.get(b)
        q_loc = quat_normalize(Q_local.get(b, quat_identity()))
        if p is not None and p in world_rot:
            world_rot[b] = quat_normalize(quat_mul(world_rot[p], q_loc))
            world_pos[b] = world_pos[p] + rotate_vector(world_rot[p], local_offsets[b])
        else:
            q_arm = quat_normalize(nj_parent[b]) if b in nj_parent else quat_identity()
            world_rot[b] = quat_normalize(quat_mul(q_arm, q_loc))
            world_pos[b] = local_offsets[b] + root_shift

    return world_pos, world_rot


def global_to_local_hierarchy(
    Q_global: Dict[str, np.ndarray],
    parents: Dict[str, Optional[str]],
    rest_global_rotations: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Convertit un dictionnaire de quaternions de rotation monde en quaternions locaux
    exprimés dans les repères parents (ou dans les repères de repos si rest_global_rotations fourni).
    """
    Q_local: Dict[str, np.ndarray] = {}

    for bone, q_glob in Q_global.items():
        if q_glob is None:
            continue

        # Remonter la chaîne des parents jusqu'au premier ancêtre effectivement résolu
        cursor = parents.get(bone)
        visited = {bone}
        ancestor_q = None
        while cursor is not None and cursor not in visited:
            visited.add(cursor)
            if cursor in Q_global and Q_global[cursor] is not None:
                ancestor_q = Q_global[cursor]
                break
            cursor = parents.get(cursor)

        if ancestor_q is None:
            delta_rel = quat_normalize(q_glob)
        else:
            q_parent_inv = quat_inv(ancestor_q)
            delta_rel = quat_normalize(quat_mul(q_parent_inv, q_glob))

        if rest_global_rotations and bone in rest_global_rotations and rest_global_rotations[bone] is not None:
            q_bind = quat_normalize(rest_global_rotations[bone])
            Q_local[bone] = quat_normalize(quat_mul(quat_inv(q_bind), quat_mul(delta_rel, q_bind)))
        else:
            Q_local[bone] = delta_rel

    return Q_local


def local_to_global_hierarchy(
    Q_local: Dict[str, np.ndarray],
    parents: Dict[str, Optional[str]],
    rest_global_rotations: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Reconstitue les rotations globales à partir des rotations locales animées,
    en sautant proprement tout parent intermédiaire absent de Q_local.
    """
    Q_global: Dict[str, np.ndarray] = {}

    def resolve(bone: str, stack: set) -> np.ndarray:
        if bone in Q_global:
            return Q_global[bone]
        if bone in stack:
            return quat_identity()
        stack.add(bone)

        q_loc = quat_normalize(Q_local.get(bone, quat_identity()))
        if rest_global_rotations and bone in rest_global_rotations and rest_global_rotations[bone] is not None:
            q_bind = quat_normalize(rest_global_rotations[bone])
            delta_rel = quat_normalize(quat_mul(q_bind, quat_mul(q_loc, quat_inv(q_bind))))
        else:
            delta_rel = q_loc

        cursor = parents.get(bone)
        visited = {bone}
        parent_glob = None
        while cursor is not None and cursor not in visited:
            visited.add(cursor)
            if cursor in Q_local:
                parent_glob = resolve(cursor, stack)
                break
            cursor = parents.get(cursor)

        if parent_glob is None:
            q_glob = delta_rel
        else:
            q_glob = quat_normalize(quat_mul(parent_glob, delta_rel))

        Q_global[bone] = q_glob
        return q_glob

    for bone in Q_local:
        resolve(bone, set())

    return Q_global


def apply_euler_correction_to_root(
    local_rotations: Dict[str, np.ndarray],
    root_name: str,
    axis: str = "x",
    degrees: float = 0.0,
) -> Dict[str, np.ndarray]:
    """
    Applique une rotation corrective simple (angle en degrés autour de x, y, ou z) au joint racine.
    """
    if root_name not in local_rotations or abs(degrees) < 1e-6:
        return local_rotations

    rad = np.radians(degrees)
    half = rad * 0.5
    s = np.sin(half)
    c = np.cos(half)

    if axis.lower() == "x":
        q_corr = np.array([c, s, 0.0, 0.0], dtype=np.float64)
    elif axis.lower() == "y":
        q_corr = np.array([c, 0.0, s, 0.0], dtype=np.float64)
    elif axis.lower() == "z":
        q_corr = np.array([c, 0.0, 0.0, s], dtype=np.float64)
    else:
        raise ValueError(f"Axe non reconnu: {axis}")

    res = dict(local_rotations)
    res[root_name] = quat_normalize(quat_mul(q_corr, res[root_name]))
    return res
