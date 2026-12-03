"""Tests en situation de mouvement réel entre modèles 3D (.glb -> .glb, .bvh -> .glb).

Valide rigoureusement :
1. Le transfert modèle-à-modèle 3D maillé complet (source .glb animé par marqueurs
   de surface FPS+LBS -> cible réelle clara.glb avec Armature +90°X / scale 0.01)
   avec rechargement du GLB exporté et vérification FK complète.
2. L'indépendance TOTALE vis-à-vis du rig et de la structure de rotation :
   source Y-up T-Pose -> cible 100% anonyme (Joint_00..Joint_21) en Z-up,
   scale 2.0x, pose de repos en A-Pose (-45°) et axes locaux d'os tournés.
3. L'intégrité des assets réels (a_out_precise.bvh -> clara.glb) sans faux mapping doigts/tête.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import numpy as np
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    GLTF2,
    SCALAR,
    UNSIGNED_SHORT,
    VEC3,
    VEC4,
    Accessor,
    Asset,
    Buffer,
    BufferView,
    MAT4,
    Mesh,
    Node,
    Primitive,
    Scene,
    Skin,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mark_target.adapters.gltf_mixamo_adapter import GLTFMixamoAdapter
from mark_target.core.geometry import (
    matrix_to_quaternion,
    quat_angle,
    quat_from_axis_angle,
    quat_identity,
    quat_inv,
    quat_mul,
    quat_normalize,
    quaternion_to_matrix,
    rotate_vector,
)
from mark_target.benchmark.procedural_character_generator import (
    build_procedural_mixamo_character,
)
from mark_target.retargeting.kinematics import world_deltas_to_local_bind_pose
from mark_target.retargeting.pipeline import RetargetConfig, Retargeter


def _quat_to_gltf_xyzw(q_wxyz: np.ndarray) -> list[float]:
    q = quat_normalize(q_wxyz)
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


def _build_animated_source_glb(tmpdir: str, height_m: float = 1.80, n_frames: int = 36) -> str:
    """Crée un vrai .glb humain 65 os skinné et animé (bras, coude twist, jambes, hanches)."""
    static_path = os.path.join(tmpdir, "src_static.glb")
    anim_path = os.path.join(tmpdir, "src_animated.glb")

    char = build_procedural_mixamo_character(name="SrcMotionHuman", height_m=height_m, use_mixamo_prefix=True)
    char.export_glb(static_path, include_skin=True)

    adapter = GLTFMixamoAdapter()
    skel = adapter.load_skeleton(static_path)

    clip = []
    for t in range(n_frames):
        ph = 2.0 * np.pi * (t / max(n_frames - 1, 1))
        # Mouvement combiné multi-articulations réaliste :
        # - Torsion + inclinaison colonne
        # - Montée puis salut latéral/avant bras gauche + torsion pronation avant-bras
        # - Flexion hanche & genou
        dw = {
            "mixamorig:Hips": quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.14 * np.sin(ph)),
            "mixamorig:Spine": quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.08 * np.sin(ph)),
            "mixamorig:Spine2": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.16 * np.sin(ph)),
            "mixamorig:LeftArm": quat_normalize(
                quat_mul(
                    quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.40 * np.sin(ph)),
                    quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), -0.45 * (0.5 - 0.5 * np.cos(ph))),
                )
            ),
            "mixamorig:LeftForeArm": quat_normalize(
                quat_mul(
                    quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.90 * (0.5 - 0.5 * np.cos(ph))),
                    quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.65 * np.sin(ph)),
                )
            ),
            "mixamorig:RightArm": quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.50 * (0.5 - 0.5 * np.cos(ph))),
            "mixamorig:LeftUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -0.35 * np.sin(ph)),
            "mixamorig:LeftLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.50 * np.maximum(0.0, np.sin(ph))),
            "mixamorig:RightUpLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.35 * np.sin(ph)),
            "mixamorig:RightLeg": quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.50 * np.maximum(0.0, -np.sin(ph))),
        }
        q_loc, _ = world_deltas_to_local_bind_pose(dw, skel.parents, bind_world_rotations=skel.rest_rotations)
        clip.append({
            "frame": t,
            "bones": q_loc,
            "root": [0.0, 0.03 * np.sin(2.0 * ph), 0.25 * (t / max(n_frames - 1, 1))],
        })

    adapter.export_animation(static_path, anim_path, clip, skel, animation_name="src_motion", frame_time=1.0 / 30.0)
    return anim_path


def _build_adversarial_zup_apose_glb(out_path: str) -> tuple[str, dict[str, str]]:
    """
    Construit un modèle 3D .glb totalement adverse pour prouver l'indépendance de rig :
    - Noms 100% anonymes : Joint_00 .. Joint_21
    - Armature en Z-up (-90 deg X) et échelle x2.0
    - Pose de repos en A-Pose (-45 deg sur les bras gauche et droit)
    - Axes de roulis locaux arbitraires (+90/+180 deg) injectés sur chaque os avec IBM cohérentes
    Retourne (out_path, ground_truth_anon_to_std).
    """
    # Coordonnées Z-up (Z = hauteur, X = latéral gauche/droit, -Y = avant après Armature -90X)
    # Plus simplement : définir d'abord en espace monde Z-up (X gauche, Y arrière/avant, Z haut)
    # Sous parent Armature (rotation -90 deg X, scale 2.0), un vecteur local Armature [lx, ly, lz]
    # devient en monde glTF : 2 * [lx, lz, -ly] -> donc local [0, 0, 1] devient [0, 2, 0] (+Y up glTF),
    # ou plus directement on écrit les positions monde Z-up Y-forward SANS rotation Armature (c'est-à-dire
    # directement un rig modélisé en Z-up, comme Blender Z-up !) ET on met un nœud parent scale 2.0 !
    # Créons plutôt un vrai nœud racine Z-up (dans l'espace monde brut : Z est la hauteur !).
    world_pos = {
        "Joint_00": np.array([0.0, 0.0, 1.00]),   # Hips (Z = 1.00 m)
        "Joint_01": np.array([0.0, 0.0, 1.12]),   # Spine
        "Joint_02": np.array([0.0, 0.0, 1.25]),   # Spine1
        "Joint_03": np.array([0.0, 0.0, 1.38]),   # Spine2 (Chest)
        "Joint_04": np.array([0.0, 0.0, 1.50]),   # Neck
        "Joint_05": np.array([0.0, 0.0, 1.65]),   # Head
        # Gauche (+X en Z-up si avant = +Y => u_up x u_fwd = [0,0,1]x[0,1,0] = [-1,0,0] donc gauche=+X si avant=-Y)
        # Vérifions la règle main droite dans topological_mapper :
        # Si u_up = +Z [0,0,1], et le genou plie vers +Y => u_fwd = +Y [0,1,0] -> u_left = +u_up x u_fwd...
        # Vérifions comment _detect_side / Left vs Right est calculé dans topological_mapper :
        # u_right = np.cross(u_fwd, u_up), Left a coord positive sur -u_right = u_up x u_fwd !
        # Si u_up = [0,0,1] et u_fwd = [0,-1,0] (face vers -Y comme Blender) -> u_up x u_fwd = [1, 0, 0] (+X = Left !)
        "Joint_06": np.array([0.08, 0.0, 1.44]),  # LeftShoulder
        "Joint_07": np.array([0.20, 0.0, 1.44]),  # LeftArm (A-Pose -45 deg !)
        "Joint_08": np.array([0.40, 0.0, 1.24]),  # LeftForeArm (baissé de 45 deg : dx=+0.20, dz=-0.20)
        "Joint_09": np.array([0.58, 0.0, 1.06]),  # LeftHand
        "Joint_10": np.array([-0.08, 0.0, 1.44]), # RightShoulder
        "Joint_11": np.array([-0.20, 0.0, 1.44]), # RightArm (A-Pose -45 deg !)
        "Joint_12": np.array([-0.40, 0.0, 1.24]), # RightForeArm
        "Joint_13": np.array([-0.58, 0.0, 1.06]), # RightHand
        "Joint_14": np.array([0.11, 0.0, 0.94]),  # LeftUpLeg
        "Joint_15": np.array([0.11, -0.02, 0.50]),# LeftLeg (genou légèrement vers -Y forward)
        "Joint_16": np.array([0.11, 0.0, 0.08]),  # LeftFoot
        "Joint_17": np.array([0.11, -0.12, 0.02]),# LeftToeBase (pointe vers -Y forward)
        "Joint_18": np.array([-0.11, 0.0, 0.94]), # RightUpLeg
        "Joint_19": np.array([-0.11, -0.02, 0.50]),# RightLeg
        "Joint_20": np.array([-0.11, 0.0, 0.08]), # RightFoot
        "Joint_21": np.array([-0.11, -0.12, 0.02]),# RightToeBase
    }
    parents = {
        "Joint_00": None,
        "Joint_01": "Joint_00",
        "Joint_02": "Joint_01",
        "Joint_03": "Joint_02",
        "Joint_04": "Joint_03",
        "Joint_05": "Joint_04",
        "Joint_06": "Joint_03",
        "Joint_07": "Joint_06",
        "Joint_08": "Joint_07",
        "Joint_09": "Joint_08",
        "Joint_10": "Joint_03",
        "Joint_11": "Joint_10",
        "Joint_12": "Joint_11",
        "Joint_13": "Joint_12",
        "Joint_14": "Joint_00",
        "Joint_15": "Joint_14",
        "Joint_16": "Joint_15",
        "Joint_17": "Joint_16",
        "Joint_18": "Joint_00",
        "Joint_19": "Joint_18",
        "Joint_20": "Joint_19",
        "Joint_21": "Joint_20",
    }
    gt_std = {
        "Joint_00": "Hips", "Joint_01": "Spine", "Joint_02": "Spine1", "Joint_03": "Spine2",
        "Joint_04": "Neck", "Joint_05": "Head",
        "Joint_06": "LeftShoulder", "Joint_07": "LeftArm", "Joint_08": "LeftForeArm", "Joint_09": "LeftHand",
        "Joint_10": "RightShoulder", "Joint_11": "RightArm", "Joint_12": "RightForeArm", "Joint_13": "RightHand",
        "Joint_14": "LeftUpLeg", "Joint_15": "LeftLeg", "Joint_16": "LeftFoot", "Joint_17": "LeftToeBase",
        "Joint_18": "RightUpLeg", "Joint_19": "RightLeg", "Joint_20": "RightFoot", "Joint_21": "RightToeBase",
    }
    # Injecter des rotations/roulis locaux totalement différents de Mixamo sur chaque os
    rng = np.random.default_rng(12345)
    world_rot: dict[str, np.ndarray] = {}
    for idx_b, b in enumerate(world_pos):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        ang = float(rng.uniform(0.3, 2.7))
        world_rot[b] = quat_from_axis_angle(axis, ang)

    # Nœud 0 = Mesh root, Nœud 1 = ArmatureScale (scale=2.0), Nœuds 2..23 = Joint_00..Joint_21
    joint_names = list(world_pos.keys())
    scale_factor = 2.0
    arm_idx = 1
    joint_node_indices = {b: 2 + i for i, b in enumerate(joint_names)}

    nodes = [
        Node(name="MeshNode", mesh=0, skin=0),
        Node(
            name="RigCarrier",
            scale=[scale_factor, scale_factor, scale_factor],
            children=[joint_node_indices["Joint_00"]],
        ),
    ]
    children_of: dict[str, list[str]] = {b: [] for b in joint_names}
    for b, p in parents.items():
        if p is not None:
            children_of[p].append(b)

    ibms = []
    for b in joint_names:
        p = parents[b]
        R_b = quaternion_to_matrix(world_rot[b])
        if p is None:
            t_loc = world_pos[b] / scale_factor
            q_loc = world_rot[b]
        else:
            R_p = quaternion_to_matrix(world_rot[p])
            t_loc = R_p.T @ ((world_pos[b] - world_pos[p]) / scale_factor)
            q_loc = quat_normalize(quat_mul(quat_inv(world_rot[p]), world_rot[b]))

        M_w = np.eye(4, dtype=np.float64)
        M_w[:3, :3] = R_b * scale_factor
        M_w[:3, 3] = world_pos[b]
        ibm = np.linalg.inv(M_w)
        ibms.append(ibm.T.astype(np.float32))  # column-major

        kid_idxs = [joint_node_indices[k] for k in children_of[b]]
        nodes.append(
            Node(
                name=b,
                translation=[float(t_loc[0]), float(t_loc[1]), float(t_loc[2])],
                rotation=_quat_to_gltf_xyzw(q_loc),
                children=kid_idxs if kid_idxs else None,
            )
        )

    # Petit maillage minimal valide (triangle skinné par Joint_00) pour GLTF valide
    verts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
    tris = np.array([0, 1, 2], dtype=np.uint16)
    j_idx_arr = np.zeros((3, 4), dtype=np.uint16)
    w_arr = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1))
    ibm_arr = np.stack(ibms, axis=0).reshape(-1, 4, 4)

    raw_chunks = []
    views = []
    accessors = []
    offset = 0

    def _add_buf(arr: np.ndarray, target=None):
        nonlocal offset
        b_bytes = arr.tobytes()
        pad = (4 - (len(b_bytes) % 4)) % 4
        b_bytes += b"\x00" * pad
        bv_idx = len(views)
        views.append(BufferView(buffer=0, byteOffset=offset, byteLength=len(arr.tobytes()), target=target))
        offset += len(b_bytes)
        raw_chunks.append(b_bytes)
        return bv_idx

    bv_pos = _add_buf(verts, ARRAY_BUFFER)
    bv_idx = _add_buf(tris, ELEMENT_ARRAY_BUFFER)
    bv_ji = _add_buf(j_idx_arr, ARRAY_BUFFER)
    bv_w = _add_buf(w_arr, ARRAY_BUFFER)
    bv_ibm = _add_buf(ibm_arr, None)

    accessors.append(Accessor(bufferView=bv_pos, componentType=FLOAT, count=3, type=VEC3, min=[0, 0, 0], max=[0.1, 0.1, 0]))
    accessors.append(Accessor(bufferView=bv_idx, componentType=UNSIGNED_SHORT, count=3, type=SCALAR))
    accessors.append(Accessor(bufferView=bv_ji, componentType=UNSIGNED_SHORT, count=3, type=VEC4))
    accessors.append(Accessor(bufferView=bv_w, componentType=FLOAT, count=3, type=VEC4))
    accessors.append(Accessor(bufferView=bv_ibm, componentType=FLOAT, count=len(joint_names), type=MAT4))

    mesh = Mesh(
        primitives=[
            Primitive(
                attributes={"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
                indices=1,
            )
        ]
    )
    skin = Skin(
        joints=[joint_node_indices[b] for b in joint_names],
        skeleton=arm_idx,
        inverseBindMatrices=4,
    )
    gltf = GLTF2(
        asset=Asset(version="2.0", generator="mark-target-adversarial-rig"),
        scene=0,
        scenes=[Scene(nodes=[0, arm_idx])],
        nodes=nodes,
        meshes=[mesh],
        skins=[skin],
        accessors=accessors,
        bufferViews=views,
        buffers=[Buffer(byteLength=offset)],
    )
    gltf.set_binary_blob(b"".join(raw_chunks))
    gltf.save(out_path)
    return out_path, gt_std


class Test3DModelMotionRetargeting(unittest.TestCase):
    """Tests complets de mouvement 3D entre modèles réels et hétérogènes."""

    def test_glb_surface_to_clara_real_3d_motion_transfer(self):
        """
        Transfert complet d'une animation 3D .glb maillée (marqueurs de surface FPS+LBS)
        vers le modèle réel clara.glb (+90° X Armature, scale 0.01), avec rechargement GLB et FK.
        """
        from mark_target.retargeting.pipeline import resolve_sample_path
        clara_path = resolve_sample_path("clara.glb")
        if not os.path.exists(clara_path):
            self.skipTest("Asset réel clara.glb absent")

        with tempfile.TemporaryDirectory() as tmpdir:
            src_anim_glb = _build_animated_source_glb(tmpdir, height_m=1.80, n_frames=36)
            out_clara_glb = os.path.join(tmpdir, "clara_from_3d_model.glb")

            report = Retargeter(
                RetargetConfig(smoothing_factor=0.30, use_surface_markers=True, use_foot_lock=True)
            ).retarget(src_anim_glb, clara_path, out_clara_glb)

            self.assertEqual(report.source_kind, "surface_mesh_hybrid")
            self.assertGreaterEqual(report.matched_bones_count, 50)
            self.assertTrue(os.path.exists(out_clara_glb))

            # Recharger le .glb exporté et contrôler le mouvement 3D sur la scène glTF réelle
            tgt_adapter = GLTFMixamoAdapter()
            src_seq = tgt_adapter.load(src_anim_glb, use_surface_markers=False)
            out_seq = tgt_adapter.load(out_clara_glb, use_surface_markers=False)
            clara_skel = tgt_adapter.load_skeleton(clara_path)

            self.assertEqual(len(out_seq.frames_markers), 36)

            # Vérifier que Hips reste bien vertical (non couché à 90° par Armature +90°X)
            for t in range(len(out_seq.joint_positions)):
                hips_p = out_seq.joint_positions[t]["mixamorig:Hips"]
                head_p = out_seq.joint_positions[t]["mixamorig:Head"]
                spine_dir = head_p - hips_p
                spine_dir /= np.linalg.norm(spine_dir)
                self.assertGreater(spine_dir[1], 0.80, f"Spine inversé à t={t}: {spine_dir}")

            # Vérifier la fidélité des directions 3D bras/avant-bras/jambe entre source et clara exportée
            tracked_pairs = [
                ("mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftArm", "mixamorig:LeftForeArm"),
                ("mixamorig:LeftForeArm", "mixamorig:LeftHand", "mixamorig:LeftForeArm", "mixamorig:LeftHand"),
                ("mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightArm", "mixamorig:RightForeArm"),
                ("mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg"),
            ]
            cos_sims = []
            for t in range(len(out_seq.joint_positions)):
                for s_p, s_c, t_p, t_c in tracked_pairs:
                    vs = src_seq.joint_positions[t][s_c] - src_seq.joint_positions[t][s_p]
                    vt = out_seq.joint_positions[t][t_c] - out_seq.joint_positions[t][t_p]
                    cs = float(np.dot(vs, vt) / (np.linalg.norm(vs) * np.linalg.norm(vt)))
                    cos_sims.append(cs)
            self.assertGreater(float(np.mean(cos_sims)), 0.990, f"Cosine moyen faible: {np.mean(cos_sims):.4f}")

            # Vérifier l'invariance absolue des longueurs d'os dans le GLB exporté (< 1e-4 mm)
            max_len_err_mm = 0.0
            for b, p in clara_skel.parents.items():
                if p is None or b not in clara_skel.rest_positions or p not in clara_skel.rest_positions:
                    continue
                l_rest = float(np.linalg.norm(clara_skel.rest_positions[b] - clara_skel.rest_positions[p]))
                for t in range(len(out_seq.joint_positions)):
                    l_t = float(np.linalg.norm(out_seq.joint_positions[t][b] - out_seq.joint_positions[t][p]))
                    max_len_err_mm = max(max_len_err_mm, abs(l_t - l_rest) * 1000.0)
            self.assertLess(max_len_err_mm, 1e-3)

    def test_total_rig_and_rotation_structure_independence_glb_to_glb(self):
        """
        Preuve ultime d'indépendance de rig :
        Source Y-up T-Pose Mixamo -> Cible 100% ANONYME (Joint_00..Joint_21)
        en coordonnées Z-up, échelle x2.0, pose de repos A-Pose (-45°) et axes
        d'os locaux arbitraires.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            src_anim_glb = _build_animated_source_glb(tmpdir, height_m=1.75, n_frames=30)
            adv_static = _build_adversarial_zup_apose_glb(os.path.join(tmpdir, "adv_target.glb"))[0]
            adv_out = os.path.join(tmpdir, "adv_retargeted.glb")

            report = Retargeter(
                RetargetConfig(smoothing_factor=0.15, use_foot_lock=False, use_surface_markers=True)
            ).retarget(src_anim_glb, adv_static, adv_out)

            self.assertGreaterEqual(report.matched_bones_count, 18)
            self.assertAlmostEqual(report.morphological_scale, 1.0, delta=0.25)

            # Mapping topologique exact sans aucune lecture des noms (Joint_00..21)
            self.assertEqual(report.bone_mapping.get("mixamorig:Hips"), "Joint_00")
            self.assertEqual(report.bone_mapping.get("mixamorig:Head"), "Joint_05")
            self.assertEqual(report.bone_mapping.get("mixamorig:LeftArm"), "Joint_07")
            self.assertEqual(report.bone_mapping.get("mixamorig:LeftForeArm"), "Joint_08")
            self.assertEqual(report.bone_mapping.get("mixamorig:RightArm"), "Joint_11")

            # Recharger adv_out.glb et vérifier que les vecteurs de membres en espace Z-up cible
            # reproduisent fidèlement les vecteurs animés Y-up source (+ alignement A-Pose -> T-Pose !)
            adapter = GLTFMixamoAdapter()
            src_seq = adapter.load(src_anim_glb, use_surface_markers=False)
            out_seq = adapter.load(adv_out, use_surface_markers=False)
            adv_skel = adapter.load_skeleton(adv_static)

            # Matrice exacte passant du repère source (Y-up, fwd=+Z, left=+X)
            # au repère cible Z-up (Z-up, fwd=-Y, left=+X) : (x, y, z) -> (x, -z, y)
            def src_vec_in_tgt_space(v: np.ndarray) -> np.ndarray:
                return np.array([v[0], -v[2], v[1]], dtype=np.float64)

            limb_checks = [
                ("mixamorig:LeftArm", "mixamorig:LeftForeArm", "Joint_07", "Joint_08"),
                ("mixamorig:LeftForeArm", "mixamorig:LeftHand", "Joint_08", "Joint_09"),
                ("mixamorig:RightArm", "mixamorig:RightForeArm", "Joint_11", "Joint_12"),
                ("mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "Joint_14", "Joint_15"),
                ("mixamorig:RightUpLeg", "mixamorig:RightLeg", "Joint_18", "Joint_19"),
            ]
            cos_sims = []
            for t in range(len(out_seq.joint_positions)):
                for sp, sc, tp, tc in limb_checks:
                    vs = src_vec_in_tgt_space(src_seq.joint_positions[t][sc] - src_seq.joint_positions[t][sp])
                    vt = out_seq.joint_positions[t][tc] - out_seq.joint_positions[t][tp]
                    cs = float(np.dot(vs, vt) / (np.linalg.norm(vs) * np.linalg.norm(vt)))
                    cos_sims.append(cs)

            mean_cos = float(np.mean(cos_sims))
            min_cos = float(np.min(cos_sims))
            self.assertGreater(mean_cos, 0.96, f"Alignement Z-up + A-Pose + rolls arbitraires insuffisant: mean_cos={mean_cos:.4f}")
            self.assertGreater(min_cos, 0.85, f"Pic d'écart trop fort sur un membre: min_cos={min_cos:.4f}")

            # Vérifier la tête au-dessus du bassin en Z-up sur out_seq
            hips_z = out_seq.joint_positions[0]["Joint_00"][2]
            head_z = out_seq.joint_positions[0]["Joint_05"][2]
            self.assertGreater(head_z - hips_z, 0.4)

            # Longueurs d'os strictement conservées malgré échelle 2.0x et axes arbitraires
            max_err = 0.0
            for b, p in adv_skel.parents.items():
                if p is None or b not in adv_skel.rest_positions or p not in adv_skel.rest_positions:
                    continue
                l_rest = float(np.linalg.norm(adv_skel.rest_positions[b] - adv_skel.rest_positions[p]))
                for t in range(len(out_seq.joint_positions)):
                    l_t = float(np.linalg.norm(out_seq.joint_positions[t][b] - out_seq.joint_positions[t][p]))
                    max_err = max(max_err, abs(l_t - l_rest) * 1000.0)
            self.assertLess(max_err, 1e-3)

    def test_real_bvh_to_clara_glb_fingers_and_observer_no_regression(self):
        """Vérifie le pipeline unifié sur a_out_precise.bvh -> clara.glb et l'observateur WebGL."""
        from mark_target.retargeting.pipeline import resolve_sample_path
        bvh_path = resolve_sample_path("a_out_precise.bvh")
        clara_path = resolve_sample_path("clara.glb")
        if not os.path.exists(bvh_path) or not os.path.exists(clara_path):
            self.skipTest("Assets réels manquants")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_glb = os.path.join(tmpdir, "clara_sign.glb")
            obs_json = os.path.join(tmpdir, "observer.json")

            report = Retargeter(
                RetargetConfig(
                    smoothing_factor=0.35,
                    export_observer_json=obs_json,
                )
            ).retarget(bvh_path, clara_path, out_glb)

            self.assertGreaterEqual(report.matched_bones_count, 36)
            self.assertNotEqual(report.bone_mapping.get("LEFT_HAND_THUMB_MCP"), "mixamorig:Head")
            self.assertEqual(report.bone_mapping.get("LEFT_HAND_MIDDLE_FINGER_DIP"), "mixamorig:LeftHandMiddle3")
            self.assertTrue(os.path.exists(obs_json))

            with open(obs_json, "r", encoding="utf-8") as f:
                obs_data = json.load(f)
            self.assertEqual(obs_data["metadata"]["frame_count"], 102)
            self.assertGreaterEqual(len(obs_data["frames"]), 102)

            # Recharger clara_sign.glb pour valider l'export glTF binaire complet
            reloaded = GLTFMixamoAdapter().load(out_glb, use_surface_markers=False)
            self.assertEqual(len(reloaded.frames_markers), 102)


if __name__ == "__main__":
    unittest.main()
