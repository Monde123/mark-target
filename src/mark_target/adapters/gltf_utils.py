"""Module adapters.gltf_utils
==============================
Utilitaires partagés glTF 2.0 / GLB / VRM :
- Chargement et sauvegarde agnostiques binaire/JSON (.glb, .vrm, .gltf)
- Lecture exacte des transformations locales/mondiales (T, R, S et matrix 4x4)
- Lecture des buffers et accesseurs glTF (GLB binaire, Data URI, bufferView None, sparse)
- Échantillonnage des animations glTF (STEP, LINEAR, CUBICSPLINE)
- Extraction de marqueurs de surface sur maillage(s) skinné(s) multi-peaux (FPS + poids LBS)
  avec repli automatique vers des cages tétraédriques rigides
- Exportation standardisée des pistes d'animation dans le conteneur glTF / GLB / VRM
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from pygltflib import (
    GLTF2,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Accessor,
    Buffer,
    BufferView,
)

from mark_target.core.geometry import (
    matrix_to_quaternion,
    project_to_so3,
    quat_identity,
    quat_mul,
    quat_normalize,
    quaternion_to_matrix,
)
from mark_target.markers.surface_sampling import (
    build_bone_submeshes,
    sample_multi_markers_for_bone,
)
from mark_target.markers.tracker import compute_marker_stability_weights
from mark_target.markers.virtual_cage import VirtualBoneCageGenerator
from mark_target.retargeting.smoothing import quat_slerp

logger = logging.getLogger("mark_target")


_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def load_gltf_any(path: str) -> GLTF2:
    """Charge un fichier .glb, .vrm (GLB binaire) ou .gltf (JSON) en détectant la signature magique."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"glTF":
        return GLTF2.load_binary(path)
    return GLTF2().load(path)


def save_gltf_any(gltf: GLTF2, output_path: str) -> None:
    """Sauvegarde en binaire GLB pour .glb/.vrm ou selon le format de sortie."""
    ext = Path(output_path).suffix.lower()
    if ext in (".glb", ".vrm"):
        gltf.save_binary(output_path)
    else:
        gltf.save(output_path)


def get_buffer_bytes(gltf: GLTF2, buffer_idx: int) -> bytes:
    """Récupère les octets bruts d'un buffer glTF (GLB binaire, Data URI ou URI externe)."""
    buf = gltf.buffers[buffer_idx]
    if buf.uri is None:
        return gltf.binary_blob() or b""
    if buf.uri.startswith("data:"):
        _, b64_part = buf.uri.split(",", 1)
        return base64.b64decode(b64_part)
    data = gltf.get_data_from_buffer_uri(buf.uri)
    return data or b""


def _read_raw_buffer_slice(
    gltf: GLTF2,
    buffer_view_idx: int,
    byte_offset: int,
    count: int,
    dtype: Any,
    n_comp: int,
) -> np.ndarray:
    bv = gltf.bufferViews[buffer_view_idx]
    raw = get_buffer_bytes(gltf, bv.buffer)
    item_size = np.dtype(dtype).itemsize * n_comp
    start = int(bv.byteOffset or 0) + int(byte_offset or 0)
    stride = int(bv.byteStride or 0)

    if stride == 0 or stride == item_size:
        end = start + int(count) * item_size
        return np.frombuffer(raw[start:end], dtype=dtype).reshape(int(count), n_comp).copy()

    arr = np.zeros((int(count), n_comp), dtype=dtype)
    for i in range(int(count)):
        pos = start + i * stride
        arr[i] = np.frombuffer(raw[pos : pos + item_size], dtype=dtype)
    return arr


def read_accessor_array(gltf: GLTF2, accessor_idx: int) -> np.ndarray:
    """Lit un accesseur glTF 2.0 (incluant bufferView=None et accesseurs sparse)."""
    acc = gltf.accessors[accessor_idx]
    dtype = _COMPONENT_DTYPE[acc.componentType]
    n_comp = _TYPE_COUNT[acc.type]
    count = int(acc.count)

    if acc.bufferView is None:
        arr = np.zeros((count, n_comp), dtype=dtype)
    else:
        arr = _read_raw_buffer_slice(
            gltf=gltf,
            buffer_view_idx=int(acc.bufferView),
            byte_offset=int(acc.byteOffset or 0),
            count=count,
            dtype=dtype,
            n_comp=n_comp,
        )

    if getattr(acc, "sparse", None) is not None:
        sp = acc.sparse
        sp_count = int(sp.count)
        if sp_count > 0 and sp.indices is not None and sp.values is not None:
            idx_dtype = _COMPONENT_DTYPE[sp.indices.componentType]
            sp_idx = _read_raw_buffer_slice(
                gltf=gltf,
                buffer_view_idx=int(sp.indices.bufferView),
                byte_offset=int(sp.indices.byteOffset or 0),
                count=sp_count,
                dtype=idx_dtype,
                n_comp=1,
            ).reshape(-1)
            sp_val = _read_raw_buffer_slice(
                gltf=gltf,
                buffer_view_idx=int(sp.values.bufferView),
                byte_offset=int(sp.values.byteOffset or 0),
                count=sp_count,
                dtype=dtype,
                n_comp=n_comp,
            )
            valid = (sp_idx >= 0) & (sp_idx < count)
            arr[sp_idx[valid]] = sp_val[valid]

    out = arr.astype(np.float64 if dtype == np.float32 else dtype)
    if acc.normalized and dtype in (np.int8, np.uint8, np.int16, np.uint16):
        denom = {
            np.int8: 127.0,
            np.uint8: 255.0,
            np.int16: 32767.0,
            np.uint16: 65535.0,
        }[dtype]
        lo = 0.0 if dtype in (np.uint8, np.uint16) else -1.0
        out = np.clip(arr.astype(np.float64) / denom, lo, 1.0)
    return out.squeeze(-1) if n_comp == 1 else out


def decompose_trs_matrix(mat4: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Décompose une matrice affine 4x4 (row-major) en (t, q[w,x,y,z], s)."""
    t = mat4[:3, 3].copy()
    M = mat4[:3, :3].copy()
    sx = float(np.linalg.norm(M[:, 0]))
    sy = float(np.linalg.norm(M[:, 1]))
    sz = float(np.linalg.norm(M[:, 2]))
    if float(np.linalg.det(M)) < 0.0:
        sx = -sx
    s = np.array([sx, sy, sz], dtype=np.float64)
    R = np.column_stack([
        M[:, 0] / (sx if abs(sx) > 1e-12 else 1.0),
        M[:, 1] / (sy if abs(sy) > 1e-12 else 1.0),
        M[:, 2] / (sz if abs(sz) > 1e-12 else 1.0),
    ])
    R = project_to_so3(R)
    q = matrix_to_quaternion(R)
    return t, q, s


def node_local_trs(node: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrait (translation, quat [w,x,y,z], scale) d'un nœud glTF."""
    if getattr(node, "matrix", None) is not None:
        mat = np.asarray(node.matrix, dtype=np.float64).reshape(4, 4).T
        return decompose_trs_matrix(mat)

    t = np.asarray(node.translation, dtype=np.float64) if node.translation is not None else np.zeros(3, dtype=np.float64)
    if node.rotation is not None:
        x, y, z, w = node.rotation
        q = quat_normalize(np.array([w, x, y, z], dtype=np.float64))
    else:
        q = quat_identity()
    s = np.asarray(node.scale, dtype=np.float64) if node.scale is not None else np.ones(3, dtype=np.float64)
    return t, q, s


def trs_to_matrix(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Assemble M = T * R * S (4x4 row-major)."""
    M = np.eye(4, dtype=np.float64)
    R = quaternion_to_matrix(q)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = t
    return M


def compute_scene_world_transforms(
    nodes: List[Any],
    parent_of: Dict[int, int],
    overrides: Optional[Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Calcule les matrices monde 4x4 et quaternions monde [w,x,y,z] pour tous les nœuds,
    en tenant compte des rotations ET échelles hiérarchiques (ex: Armature à 0.01).
    """
    cache_m: Dict[int, np.ndarray] = {}
    cache_q: Dict[int, np.ndarray] = {}

    def _resolve(idx: int, visiting: Optional[set] = None) -> Tuple[np.ndarray, np.ndarray]:
        if idx in cache_m:
            return cache_m[idx], cache_q[idx]
        if visiting is None:
            visiting = set()
        if idx in visiting:
            return np.eye(4, dtype=np.float64), quat_identity()
        visiting.add(idx)

        if overrides and idx in overrides:
            t, q, s = overrides[idx]
        else:
            t, q, s = node_local_trs(nodes[idx])
        M_loc = trs_to_matrix(t, q, s)
        if idx in parent_of:
            M_p, q_p = _resolve(parent_of[idx], visiting)
            M_w = M_p @ M_loc
            q_w = quat_normalize(quat_mul(q_p, q))
        else:
            M_w = M_loc
            q_w = quat_normalize(q)
        cache_m[idx] = M_w
        cache_q[idx] = q_w
        return M_w, q_w

    for i in range(len(nodes)):
        _resolve(i)
    return cache_m, cache_q


def _sample_channel(
    times: np.ndarray,
    values: np.ndarray,
    interpolation: str,
    path: str,
    query_time: float,
) -> np.ndarray:
    """Échantillonne un canal glTF (STEP, LINEAR, CUBICSPLINE) à l'instant query_time."""
    if len(times) == 0:
        return np.zeros(4 if path == "rotation" else 3, dtype=np.float64)
    if len(times) == 1 or query_time <= float(times[0]):
        idx0 = 1 if (interpolation == "CUBICSPLINE" and len(values) >= 3) else 0
        v = values[idx0].copy()
        return quat_normalize([v[3], v[0], v[1], v[2]]) if path == "rotation" else v
    if query_time >= float(times[-1]):
        idx_last = len(values) - 2 if (interpolation == "CUBICSPLINE" and len(values) >= 3) else len(values) - 1
        v = values[idx_last].copy()
        return quat_normalize([v[3], v[0], v[1], v[2]]) if path == "rotation" else v

    k = int(np.searchsorted(times, query_time, side="right")) - 1
    k = max(0, min(k, len(times) - 2))
    t0 = float(times[k])
    t1 = float(times[k + 1])
    dt = max(t1 - t0, 1e-12)
    u = float(np.clip((query_time - t0) / dt, 0.0, 1.0))

    if interpolation == "STEP":
        v = values[k].copy()
        return quat_normalize([v[3], v[0], v[1], v[2]]) if path == "rotation" else v

    if interpolation == "CUBICSPLINE":
        v0 = values[3 * k + 1]
        b0 = values[3 * k + 2]
        a1 = values[3 * (k + 1) + 0]
        v1 = values[3 * (k + 1) + 1]
        u2 = u * u
        u3 = u2 * u
        val = (
            (2.0 * u3 - 3.0 * u2 + 1.0) * v0
            + dt * (u3 - 2.0 * u2 + u) * b0
            + (-2.0 * u3 + 3.0 * u2) * v1
            + dt * (u3 - u2) * a1
        )
        if path == "rotation":
            return quat_normalize([val[3], val[0], val[1], val[2]])
        return val

    v0 = values[k]
    v1 = values[k + 1]
    if path == "rotation":
        q0 = quat_normalize([v0[3], v0[0], v0[1], v0[2]])
        q1 = quat_normalize([v1[3], v1[0], v1[1], v1[2]])
        return quat_slerp(q0, q1, u)
    return (1.0 - u) * v0 + u * v1


def _read_skin_ibms(gltf: GLTF2, skin: Any) -> np.ndarray:
    n_joints = len(skin.joints or [])
    if n_joints == 0:
        return np.zeros((0, 4, 4), dtype=np.float64)
    if skin.inverseBindMatrices is not None:
        ibm_raw = read_accessor_array(gltf, int(skin.inverseBindMatrices)).reshape(n_joints, 4, 4)
        return ibm_raw.transpose(0, 2, 1).copy()
    return np.broadcast_to(np.eye(4, dtype=np.float64), (n_joints, 4, 4)).copy()


def extract_skinned_mesh_data(
    gltf: GLTF2,
    skin_idx: Optional[int] = None,
    preferred_joint_nodes: Optional[Sequence[int]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, int]]]:
    """
    Agrège tous les maillages skinnés associés au personnage (multi-maillages / multi-peaux) :
    Retourne (vertices (V,3), faces (F,3), dense_weights (V, J), ibms (J,4,4), node_to_skin_joint)
    ou None si le glTF ne contient aucun maillage skinné exploitable.
    """
    if not gltf.skins or not gltf.meshes:
        return None

    pref_set = set(int(j) for j in preferred_joint_nodes) if preferred_joint_nodes else None

    if skin_idx is not None:
        candidate_skins = [int(skin_idx)]
    else:
        # Sélectionner les skins chevauchant les joints cibles, ou sinon tous les skins non vides
        candidate_skins = []
        for s_i, s in enumerate(gltf.skins):
            j_list = list(s.joints or [])
            if not j_list:
                continue
            if pref_set is None or not pref_set.isdisjoint(j_list):
                candidate_skins.append(s_i)
        if not candidate_skins:
            best_s = max(range(len(gltf.skins)), key=lambda idx: len(gltf.skins[idx].joints or []))
            candidate_skins = [best_s]

    # Collecter tous les nœuds mesh portant l'un des skins retenus
    skinned_nodes: List[Tuple[Any, int]] = []
    cand_set = set(candidate_skins)
    for n in gltf.nodes:
        if n.mesh is not None and n.skin is not None and int(n.skin) in cand_set:
            skinned_nodes.append((n, int(n.skin)))

    if not skinned_nodes:
        # Fallback si un mesh porte skin=None mais une seule skin existe
        for n in gltf.nodes:
            if n.mesh is not None:
                skinned_nodes.append((n, candidate_skins[0]))

    if not skinned_nodes:
        return None

    # Construire une table globale unifiée des joints et IBM (en privilégiant la skin la plus complète par joint)
    used_skin_ids = sorted({s_i for _, s_i in skinned_nodes})
    skin_ibms_map: Dict[int, np.ndarray] = {}
    node_to_global_col: Dict[int, int] = {}
    global_ibms_list: List[np.ndarray] = []

    # Ordonner les skins par nombre décroissant de joints pour que le squelette principal définisse les IBM en priorité
    for s_i in sorted(used_skin_ids, key=lambda idx: len(gltf.skins[idx].joints or []), reverse=True):
        skin = gltf.skins[s_i]
        ibms_s = _read_skin_ibms(gltf, skin)
        skin_ibms_map[s_i] = ibms_s
        for loc_j, n_idx in enumerate(skin.joints or []):
            n_idx = int(n_idx)
            if n_idx not in node_to_global_col:
                node_to_global_col[n_idx] = len(global_ibms_list)
                global_ibms_list.append(ibms_s[loc_j])

    n_global_joints = len(global_ibms_list)
    if n_global_joints == 0:
        return None
    ibms_unified = np.stack(global_ibms_list, axis=0)

    verts_all: List[np.ndarray] = []
    faces_all: List[np.ndarray] = []
    weights_all: List[np.ndarray] = []
    vert_offset = 0

    for mesh_node, s_i in skinned_nodes:
        skin = gltf.skins[s_i]
        skin_joints = [int(j) for j in (skin.joints or [])]
        if not skin_joints:
            continue
        local_to_global = np.array([node_to_global_col[j] for j in skin_joints], dtype=np.int64)
        mesh = gltf.meshes[int(mesh_node.mesh)]

        for prim in mesh.primitives:
            attrs = prim.attributes
            if getattr(attrs, "POSITION", None) is None:
                continue
            if getattr(attrs, "JOINTS_0", None) is None or getattr(attrs, "WEIGHTS_0", None) is None:
                continue

            pos = read_accessor_array(gltf, int(attrs.POSITION)).astype(np.float64)
            j_idx = read_accessor_array(gltf, int(attrs.JOINTS_0)).astype(np.int64)
            w_val = read_accessor_array(gltf, int(attrs.WEIGHTS_0)).astype(np.float64)
            if pos.ndim != 2 or pos.shape[0] == 0:
                continue

            n_v = pos.shape[0]
            dense_w = np.zeros((n_v, n_global_joints), dtype=np.float64)
            n_skin_j = len(local_to_global)
            for k in range(min(4, j_idx.shape[1])):
                loc_cols = np.clip(j_idx[:, k], 0, n_skin_j - 1)
                glob_cols = local_to_global[loc_cols]
                np.add.at(dense_w, (np.arange(n_v), glob_cols), w_val[:, k])

            row_sum = dense_w.sum(axis=1, keepdims=True)
            dense_w = np.where(row_sum > 1e-12, dense_w / np.maximum(row_sum, 1e-12), dense_w)

            if prim.indices is not None:
                idx_flat = read_accessor_array(gltf, int(prim.indices)).astype(np.int64).reshape(-1)
                idx_arr = idx_flat[: len(idx_flat) - (len(idx_flat) % 3)].reshape(-1, 3)
            else:
                idx_arr = np.arange(n_v - (n_v % 3), dtype=np.int64).reshape(-1, 3)

            verts_all.append(pos)
            faces_all.append(idx_arr + vert_offset)
            weights_all.append(dense_w)
            vert_offset += n_v

    if not verts_all:
        return None

    return (
        np.vstack(verts_all),
        np.vstack(faces_all),
        np.vstack(weights_all),
        ibms_unified,
        node_to_global_col,
    )


def _eval_lbs_positions(
    verts_hom: np.ndarray,
    top4_j: np.ndarray,
    top4_w: np.ndarray,
    ibms: np.ndarray,
    skin_j_to_node: Dict[int, int],
    wm_frame: Dict[int, np.ndarray],
) -> np.ndarray:
    """Évalue la déformation LBS vectorisée pour un ensemble de sommets."""
    n_j = len(ibms)
    skin_mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n_j, 4, 4)).copy()
    for s_idx, n_idx in skin_j_to_node.items():
        if n_idx in wm_frame:
            skin_mats[s_idx] = wm_frame[n_idx] @ ibms[s_idx]
    out = np.zeros((len(verts_hom), 3), dtype=np.float64)
    for k in range(top4_j.shape[1]):
        mats_k = skin_mats[top4_j[:, k]]
        transformed = np.einsum("mij,mj->mi", mats_k, verts_hom)[:, :3]
        out += top4_w[:, k : k + 1] * transformed
    return out


def load_gltf_animation_sequence(
    gltf: GLTF2,
    canonical_name_fn: Callable[[str], str],
    skeleton_parents: Dict[str, Optional[str]],
    skeleton_rest_pos: Dict[str, np.ndarray],
    skeleton_rest_rot: Dict[str, np.ndarray],
    joint_nodes: List[int],
    node_name_of: Dict[int, str],
    parent_of_idx: Dict[int, int],
    root_name: str,
    anim_index: int = 0,
    fps: Optional[float] = None,
    use_surface_markers: bool = True,
    max_markers_per_bone: int = 6,
) -> Dict[str, Any]:
    """
    Échantillonne l'animation glTF / VRM et extrait :
    - Les marqueurs de surface FPS + poids LBS (sur pose mondiale repos exacte, multi-maillages)
    - Avec repli hybride automatique vers des cages tétraédriques rigides 4-points
    """
    if not gltf.animations:
        raise ValueError("Le fichier glTF/GLB/VRM source ne contient aucune piste d'animation.")
    anim = gltf.animations[min(max(anim_index, 0), len(gltf.animations) - 1)]

    channels_data: List[Tuple[int, str, np.ndarray, np.ndarray, str]] = []
    all_times: List[np.ndarray] = []
    for ch in anim.channels:
        if ch.target is None or ch.target.node is None or ch.target.path not in ("translation", "rotation", "scale"):
            continue
        sampler = anim.samplers[ch.sampler]
        times = read_accessor_array(gltf, int(sampler.input)).astype(np.float64).reshape(-1)
        values = read_accessor_array(gltf, int(sampler.output)).astype(np.float64)
        interp = sampler.interpolation or "LINEAR"
        channels_data.append((int(ch.target.node), ch.target.path, times, values, interp))
        if len(times) > 0:
            all_times.append(times)

    if not all_times:
        raise ValueError("L'animation glTF/VRM source ne contient aucun canal exploitable.")

    t_min = min(float(t[0]) for t in all_times)
    t_max = max(float(t[-1]) for t in all_times)
    if fps is None:
        diffs = (
            np.concatenate([np.diff(t) for t in all_times if len(t) >= 2])
            if any(len(t) >= 2 for t in all_times)
            else np.array([1.0 / 30.0])
        )
        diffs = diffs[diffs > 1e-5]
        dt_est = float(np.median(diffs)) if len(diffs) > 0 else (1.0 / 30.0)
        eff_fps = float(np.clip(round(1.0 / dt_est, 2), 15.0, 120.0))
    else:
        eff_fps = max(float(fps), 1.0)

    duration = max(t_max - t_min, 0.0)
    if duration <= 1e-6:
        n_frames = 1
        sample_times = np.array([t_min], dtype=np.float64)
    else:
        n_frames = max(2, int(round(duration * eff_fps)) + 1)
        sample_times = np.linspace(t_min, t_max, n_frames)

    base_trs = {i: node_local_trs(n) for i, n in enumerate(gltf.nodes)}
    by_node: Dict[int, List[Tuple[str, np.ndarray, np.ndarray, str]]] = {}
    for node_idx, path, times, values, interp in channels_data:
        by_node.setdefault(node_idx, []).append((path, times, values, interp))

    joint_rotations_seq: List[Dict[str, np.ndarray]] = []
    joint_positions_seq: List[Dict[str, np.ndarray]] = []
    world_mats_seq: List[Dict[int, np.ndarray]] = []

    for q_t in sample_times:
        overrides: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for node_idx, ch_list in by_node.items():
            t_v, q_v, s_v = base_trs[node_idx]
            t_cur, q_cur, s_cur = t_v.copy(), q_v.copy(), s_v.copy()
            for path, times, values, interp in ch_list:
                sampled = _sample_channel(times, values, interp, path, float(q_t))
                if path == "translation":
                    t_cur = sampled
                elif path == "rotation":
                    q_cur = sampled
                elif path == "scale":
                    s_cur = sampled
            overrides[node_idx] = (t_cur, q_cur, s_cur)

        wm, wq = compute_scene_world_transforms(gltf.nodes, parent_of_idx, overrides=overrides)
        world_mats_seq.append(wm)
        joint_rotations_seq.append({node_name_of[j]: wq[j] for j in joint_nodes})
        joint_positions_seq.append({node_name_of[j]: wm[j][:3, 3].copy() for j in joint_nodes})

    rest_wm, _ = compute_scene_world_transforms(gltf.nodes, parent_of_idx)

    # Extraire les maillages skinnés correspondant aux joints du squelette
    surface_marker_ids: Dict[str, np.ndarray] = {}
    marker_weights: Dict[str, np.ndarray] = {}
    mesh_data = (
        extract_skinned_mesh_data(gltf, skin_idx=None, preferred_joint_nodes=joint_nodes)
        if use_surface_markers
        else None
    )

    if mesh_data is not None:
        rest_verts_raw, faces, dense_w, ibms, node_to_skin_j = mesh_data
        skin_j_to_node = {s_idx: n_idx for n_idx, s_idx in node_to_skin_j.items()}

        # Évaluer les sommets au repos dans le repère MONDE exact avant FPS
        # afin que les échelles Armature (ex: 0.01) et pivots correspondent strictement.
        all_hom = np.column_stack([rest_verts_raw, np.ones(len(rest_verts_raw), dtype=np.float64)])
        k_top = min(4, dense_w.shape[1])
        top_all_j = np.argsort(dense_w, axis=1)[:, -k_top:]
        top_all_w = np.take_along_axis(dense_w, top_all_j, axis=1)
        w_sum_all = np.sum(top_all_w, axis=1, keepdims=True)
        top_all_w = np.where(w_sum_all > 1e-12, top_all_w / np.maximum(w_sum_all, 1e-12), top_all_w)
        rest_verts_world = _eval_lbs_positions(all_hom, top_all_j, top_all_w, ibms, skin_j_to_node, rest_wm)

        bone_to_skin_j = {
            node_name_of[n_idx]: s_idx
            for n_idx, s_idx in node_to_skin_j.items()
            if n_idx in node_name_of
        }
        submeshes = build_bone_submeshes(faces, dense_w, bone_to_skin_j, min_purity=0.80)
        for bone_name, sm in submeshes.items():
            v_ids = sm["vertex_ids"]
            if len(v_ids) < 4:
                continue
            chosen = sample_multi_markers_for_bone(
                rest_verts_world,
                v_ids,
                joint_pivot=skeleton_rest_pos.get(bone_name),
                n_markers=min(max_markers_per_bone, len(v_ids)),
                eps_collinear=5e-3,
            )
            if chosen is not None and len(chosen) >= 3:
                surface_marker_ids[bone_name] = chosen
                marker_weights[bone_name] = compute_marker_stability_weights(
                    dense_w, chosen, bone_to_skin_j[bone_name]
                )

    cage_gen = VirtualBoneCageGenerator()
    rest_cages, frames_cages = cage_gen.generate_bone_cages_sequence(
        parents=skeleton_parents,
        rest_positions=skeleton_rest_pos,
        frames_positions=joint_positions_seq,
        rest_rotations=skeleton_rest_rot,
        joint_rotations=joint_rotations_seq,
    )

    rest_markers: Dict[str, np.ndarray] = {}
    frames_markers: List[Dict[str, np.ndarray]] = [{} for _ in range(len(sample_times))]

    if mesh_data is not None and surface_marker_ids:
        rest_verts_raw, _, dense_w, ibms, node_to_skin_j = mesh_data
        skin_j_to_node = {s_idx: n_idx for n_idx, s_idx in node_to_skin_j.items()}

        all_selected = sorted({int(v) for ids in surface_marker_ids.values() for v in ids})
        sel_arr = np.asarray(all_selected, dtype=np.int64)
        sel_lookup = {v: idx for idx, v in enumerate(all_selected)}
        sel_verts_hom = np.column_stack([rest_verts_raw[sel_arr], np.ones(len(sel_arr), dtype=np.float64)])

        w_sub = dense_w[sel_arr]
        k_top = min(4, dense_w.shape[1])
        top4_j = np.argsort(w_sub, axis=1)[:, -k_top:]
        top4_w = np.take_along_axis(w_sub, top4_j, axis=1)
        w_sum = np.sum(top4_w, axis=1, keepdims=True)
        top4_w = np.where(w_sum > 1e-12, top4_w / np.maximum(w_sum, 1e-12), top4_w)

        rest_pts_eval = _eval_lbs_positions(sel_verts_hom, top4_j, top4_w, ibms, skin_j_to_node, rest_wm)
        for bone_name, v_ids in surface_marker_ids.items():
            idxs = [sel_lookup[int(v)] for v in v_ids]
            pts_r = rest_pts_eval[idxs]
            pts_c = pts_r - pts_r.mean(axis=0)
            s_vals = np.linalg.svd(pts_c, compute_uv=False)
            if len(s_vals) >= 2 and s_vals[0] > 1e-6 and (s_vals[1] / s_vals[0]) >= 5e-3:
                rest_markers[bone_name] = pts_r

        for f_idx, wm_frame in enumerate(world_mats_seq):
            eval_pts = _eval_lbs_positions(sel_verts_hom, top4_j, top4_w, ibms, skin_j_to_node, wm_frame)
            for bone_name in list(rest_markers.keys()):
                v_ids = surface_marker_ids[bone_name]
                idxs = [sel_lookup[int(v)] for v in v_ids]
                frames_markers[f_idx][bone_name] = eval_pts[idxs]

    for bone_name, cage_r in rest_cages.items():
        if bone_name not in rest_markers:
            rest_markers[bone_name] = cage_r
            for f_idx in range(len(sample_times)):
                if bone_name in frames_cages[f_idx]:
                    frames_markers[f_idx][bone_name] = frames_cages[f_idx][bone_name]

    root_rots = [jr[root_name] for jr in joint_rotations_seq] if root_name in joint_rotations_seq[0] else None
    root_trans = (
        np.array([jp[root_name] for jp in joint_positions_seq], dtype=np.float64)
        if root_name in joint_positions_seq[0]
        else None
    )

    source_kind = "surface_mesh_hybrid" if surface_marker_ids else "virtual_cages"
    return {
        "frames_markers": frames_markers,
        "rest_markers": rest_markers,
        "weights": marker_weights if marker_weights else None,
        "root_rotations": root_rots,
        "root_translations": root_trans,
        "joint_rotations": joint_rotations_seq,
        "joint_positions": joint_positions_seq,
        "fps": eff_fps,
        "source_kind": source_kind,
        "surface_bones_count": len(surface_marker_ids),
        "total_bones_count": len(rest_markers),
    }


def _ensure_trs_node(node_obj: Any) -> None:
    """Décompose node.matrix en (translation, rotation, scale) avant ajout de pistes d'animation glTF 2.0."""
    if getattr(node_obj, "matrix", None) is not None:
        t, q, s = node_local_trs(node_obj)
        node_obj.translation = [float(t[0]), float(t[1]), float(t[2])]
        node_obj.rotation = [float(q[1]), float(q[2]), float(q[3]), float(q[0])]
        node_obj.scale = [float(s[0]), float(s[1]), float(s[2])]
        node_obj.matrix = None


def _resolve_bone_node_idx(bone_name: str, skeleton: Any, node_map: Dict[str, int]) -> Optional[int]:
    if getattr(skeleton, "raw_node_indices", None) and bone_name in skeleton.raw_node_indices:
        return int(skeleton.raw_node_indices[bone_name])
    node_idx = node_map.get(bone_name)
    if node_idx is None and getattr(skeleton, "raw_names", None):
        raw_name = skeleton.raw_names.get(bone_name)
        if raw_name:
            node_idx = node_map.get(raw_name)
    return node_idx


def _append_vec_track(
    gltf: GLTF2,
    anim: Animation,
    anim_buf_idx: int,
    blob: bytearray,
    time_acc_idx: int,
    node_idx: int,
    path: str,
    arr_np: np.ndarray,
    vec_type: str,
    n_frames: int,
    include_minmax: bool = False,
) -> None:
    raw_bytes = arr_np.tobytes()
    bv_idx = len(gltf.bufferViews)
    gltf.bufferViews.append(
        BufferView(buffer=anim_buf_idx, byteOffset=len(blob), byteLength=len(raw_bytes))
    )
    blob.extend(raw_bytes)
    pad = (4 - (len(blob) % 4)) % 4
    blob.extend(b"\x00" * pad)

    acc_kwargs: Dict[str, Any] = {
        "bufferView": bv_idx,
        "byteOffset": 0,
        "componentType": 5126,
        "count": n_frames,
        "type": vec_type,
    }
    if include_minmax and len(arr_np) > 0:
        acc_kwargs["min"] = arr_np.min(axis=0).tolist()
        acc_kwargs["max"] = arr_np.max(axis=0).tolist()

    acc_idx = len(gltf.accessors)
    gltf.accessors.append(Accessor(**acc_kwargs))
    sampler_idx = len(anim.samplers)
    anim.samplers.append(
        AnimationSampler(input=time_acc_idx, output=acc_idx, interpolation="LINEAR")
    )
    anim.channels.append(
        AnimationChannel(
            sampler=sampler_idx,
            target=AnimationChannelTarget(node=node_idx, path=path),
        )
    )


def export_gltf_animation(
    gltf: GLTF2,
    output_path: str,
    animation_clip: List[Dict[str, Any]],
    skeleton: Any,
    node_map: Dict[str, int],
    animation_name: str = "marker_animation",
    frame_time: Optional[float] = None,
    replace_existing: bool = True,
) -> None:
    """
    Écrit les pistes d'animation (rotations locales + translations) dans un conteneur
    glTF / GLB / VRM et sauvegarde sur disque dans le format cible approprié.
    """
    if not animation_clip:
        save_gltf_any(gltf, output_path)
        return

    fps = skeleton.fps if (skeleton.fps and skeleton.fps > 0) else 30.0
    if frame_time is not None and frame_time > 0:
        fps = 1.0 / frame_time
    n_frames = len(animation_clip)
    time_array = np.arange(n_frames, dtype=np.float32) / float(fps)

    if not gltf.buffers:
        gltf.buffers.append(Buffer(byteLength=0))

    use_separate_uri_buffer = gltf.buffers[0].uri is not None and Path(output_path).suffix.lower() == ".gltf"
    if use_separate_uri_buffer:
        anim_buf_idx = len(gltf.buffers)
        blob = bytearray()
    else:
        anim_buf_idx = 0
        if gltf.buffers[0].uri is not None:
            raw0 = get_buffer_bytes(gltf, 0)
            blob = bytearray(raw0)
            gltf.buffers[0].uri = None
        else:
            blob = bytearray(gltf.binary_blob() or b"")

    pad = (4 - (len(blob) % 4)) % 4
    blob.extend(b"\x00" * pad)

    time_bytes = time_array.tobytes()
    time_bv_idx = len(gltf.bufferViews)
    gltf.bufferViews.append(
        BufferView(buffer=anim_buf_idx, byteOffset=len(blob), byteLength=len(time_bytes))
    )
    blob.extend(time_bytes)
    pad = (4 - (len(blob) % 4)) % 4
    blob.extend(b"\x00" * pad)

    time_acc_idx = len(gltf.accessors)
    gltf.accessors.append(
        Accessor(
            bufferView=time_bv_idx,
            byteOffset=0,
            componentType=5126,
            count=n_frames,
            type="SCALAR",
            min=[float(time_array[0])],
            max=[float(time_array[-1])],
        )
    )

    anim = Animation(name=animation_name)

    all_bones = set()
    for f in animation_clip:
        all_bones.update(f.get("bones", {}).keys())

    for bone_name in sorted(all_bones):
        node_idx = _resolve_bone_node_idx(bone_name, skeleton, node_map)
        if node_idx is None:
            continue

        node_obj = gltf.nodes[node_idx]
        _ensure_trs_node(node_obj)
        if node_obj.rotation is not None:
            r = node_obj.rotation
            bind_q = np.array([r[3], r[0], r[1], r[2]], dtype=np.float64)
        elif skeleton.bind_local_rotations and bone_name in skeleton.bind_local_rotations:
            bind_q = skeleton.bind_local_rotations[bone_name]
        else:
            bind_q = quat_identity()

        quats_xyzw = []
        for f in animation_clip:
            q = f["bones"].get(bone_name)
            if q is None:
                q = bind_q
            quats_xyzw.append([q[1], q[2], q[3], q[0]])

        _append_vec_track(
            gltf, anim, anim_buf_idx, blob, time_acc_idx, node_idx,
            "rotation", np.array(quats_xyzw, dtype=np.float32), "VEC4", n_frames,
        )

    root_node_idx = _resolve_bone_node_idx(skeleton.root_name, skeleton, node_map)
    if root_node_idx is not None:
        has_world_delta = any("root_world_delta" in f for f in animation_clip)
        has_legacy_root = any(
            any(abs(float(v)) > 1e-4 for v in f.get("root", [0.0, 0.0, 0.0]))
            for f in animation_clip
        )

        if has_world_delta or has_legacy_root:
            _ensure_trs_node(gltf.nodes[root_node_idx])
            bind_loc_t = (
                skeleton.bind_local_translations.get(skeleton.root_name)
                if skeleton.bind_local_translations
                else None
            )
            if bind_loc_t is None:
                n_r = gltf.nodes[root_node_idx]
                bind_loc_t = np.asarray(n_r.translation, dtype=np.float64) if n_r.translation else np.zeros(3)

            M_parent_inv = np.eye(3, dtype=np.float64)
            if skeleton.non_joint_parent_matrices and skeleton.root_name in skeleton.non_joint_parent_matrices:
                M_parent = skeleton.non_joint_parent_matrices[skeleton.root_name][:3, :3]
                if abs(float(np.linalg.det(M_parent))) > 1e-12:
                    M_parent_inv = np.linalg.inv(M_parent)

            trans_list = []
            for f in animation_clip:
                if "root_world_delta" in f:
                    delta_w = np.asarray(f["root_world_delta"], dtype=np.float64).reshape(3)
                    t_local = bind_loc_t + (M_parent_inv @ delta_w)
                else:
                    raw_r = np.asarray(f.get("root", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                    t_local = bind_loc_t + (M_parent_inv @ raw_r)
                trans_list.append(t_local)

            trans_np = np.array(trans_list, dtype=np.float32)
            if float(np.ptp(trans_np, axis=0).max()) > 1e-5 or has_world_delta:
                _append_vec_track(
                    gltf, anim, anim_buf_idx, blob, time_acc_idx, root_node_idx,
                    "translation", trans_np, "VEC3", n_frames, include_minmax=True,
                )

    detached_bones = set()
    for f in animation_clip:
        detached_bones.update(f.get("detached_world_positions", {}).keys())

    for bone_name in sorted(detached_bones):
        if bone_name == skeleton.root_name:
            continue
        node_idx = _resolve_bone_node_idx(bone_name, skeleton, node_map)
        if node_idx is None:
            continue
        _ensure_trs_node(gltf.nodes[node_idx])
        M_parent_inv = np.eye(3, dtype=np.float64)
        p_offset = np.zeros(3, dtype=np.float64)
        if skeleton.non_joint_parent_matrices and bone_name in skeleton.non_joint_parent_matrices:
            M_p4 = skeleton.non_joint_parent_matrices[bone_name]
            p_offset = M_p4[:3, 3]
            if abs(float(np.linalg.det(M_p4[:3, :3]))) > 1e-12:
                M_parent_inv = np.linalg.inv(M_p4[:3, :3])

        trans_list = []
        for f in animation_clip:
            pos_w = f.get("detached_world_positions", {}).get(bone_name)
            if pos_w is None:
                pos_w = (skeleton.rest_positions or {}).get(bone_name, np.zeros(3))
            t_local = M_parent_inv @ (np.asarray(pos_w, dtype=np.float64).reshape(3) - p_offset)
            trans_list.append(t_local)
        trans_np = np.array(trans_list, dtype=np.float32)
        if float(np.ptp(trans_np, axis=0).max()) > 1e-5:
            _append_vec_track(
                gltf, anim, anim_buf_idx, blob, time_acc_idx, node_idx,
                "translation", trans_np, "VEC3", n_frames, include_minmax=True,
            )

    if anim.channels:
        if replace_existing:
            gltf.animations = [anim]
        else:
            gltf.animations.append(anim)

    if use_separate_uri_buffer:
        b64 = base64.b64encode(bytes(blob)).decode("ascii")
        gltf.buffers.append(
            Buffer(uri=f"data:application/octet-stream;base64,{b64}", byteLength=len(blob))
        )
    else:
        gltf.buffers[0].byteLength = len(blob)
        gltf.set_binary_blob(bytes(blob))

    save_gltf_any(gltf, output_path)
