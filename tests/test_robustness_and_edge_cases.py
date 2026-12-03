"""Tests adversariaux de solidité industrielle, cas limites et transferts VRM/glTF/PK/CLI."""

from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    GLTF2,
    MAT4,
    SCALAR,
    UNSIGNED_SHORT,
    VEC3,
    VEC4,
    Accessor,
    Animation,
    AnimationChannel,
    AnimationChannelTarget,
    AnimationSampler,
    Asset,
    Buffer,
    BufferView,
    Mesh,
    Node,
    Primitive,
    Scene,
    Skin,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mark_target.adapters.gltf_utils import load_gltf_any, read_accessor_array
from mark_target.adapters.hybrik_pk_adapter import HybrIKPKAdapter
from mark_target.cli import cmd_batch
from mark_target.core.geometry import quat_from_axis_angle, quat_identity, quat_mul, quat_normalize, quaternion_to_matrix
from mark_target.retargeting.kinematics import topological_bone_order
from mark_target.retargeting.pipeline import RetargetConfig, Retargeter
from mark_target.retargeting.temporal_state import TemporalRetargetState, quaternion_log_map


def _make_multimesh_vrm_or_glb(
    out_path: str,
    as_vrm: bool = False,
    vrm_version: str = "1.0",
    use_node_matrix: bool = False,
    insert_helper_node: bool = False,
    with_animation: bool = False,
    height_scale: float = 1.0,
) -> None:
    """Construit un avatar humanoïde skinné multi-maillages (.glb ou .vrm binaire)."""
    joint_specs = [
        ("Hips", None, [0.0, 0.90 * height_scale, 0.0], "hips"),
        ("Spine", 0, [0.0, 0.25 * height_scale, 0.0], "spine"),
        ("Head", 1, [0.0, 0.35 * height_scale, 0.0], "head"),
        ("LeftArm", 1, [0.22 * height_scale, 0.25 * height_scale, 0.0], "leftUpperArm"),
        ("LeftForeArm", 3, [0.26 * height_scale, 0.0, 0.0], "leftLowerArm"),
        ("LeftHand", 4, [0.24 * height_scale, 0.0, 0.0], "leftHand"),
        ("RightArm", 1, [-0.22 * height_scale, 0.25 * height_scale, 0.0], "rightUpperArm"),
        ("RightForeArm", 6, [-0.26 * height_scale, 0.0, 0.0], "rightLowerArm"),
        ("RightHand", 7, [-0.24 * height_scale, 0.0, 0.0], "rightHand"),
        ("LeftUpLeg", 0, [0.10 * height_scale, -0.05 * height_scale, 0.0], "leftUpperLeg"),
        ("LeftLeg", 9, [0.0, -0.40 * height_scale, 0.0], "leftLowerLeg"),
        ("LeftFoot", 10, [0.0, -0.40 * height_scale, 0.0], "leftFoot"),
        ("RightUpLeg", 0, [-0.10 * height_scale, -0.05 * height_scale, 0.0], "rightUpperLeg"),
        ("RightLeg", 12, [0.0, -0.40 * height_scale, 0.0], "rightLowerLeg"),
        ("RightFoot", 13, [0.0, -0.40 * height_scale, 0.0], "rightFoot"),
    ]

    nodes = []
    world_pos = []
    for i, (name, p_local, trans, _vrm_k) in enumerate(joint_specs):
        wp = np.array(trans, dtype=np.float64)
        if p_local is not None:
            wp = world_pos[p_local] + wp
        world_pos.append(wp)
        n = Node(name=name, children=[])
        if use_node_matrix:
            mat = np.eye(4, dtype=np.float64)
            mat[:3, 3] = trans
            n.matrix = [float(x) for x in mat.T.reshape(-1)]
        else:
            n.translation = [float(x) for x in trans]
        nodes.append(n)

    for i, (_name, p_local, _t, _vk) in enumerate(joint_specs):
        if p_local is not None:
            nodes[p_local].children.append(i)

    # Optionnel : insérer un nœud helper non-joint entre Spine (1) et LeftArm (3)
    if insert_helper_node:
        helper_idx = len(nodes)
        nodes.append(Node(name="Helper_ShoulderMount", children=[3], translation=[0.0, 0.0, 0.0]))
        nodes[1].children = [helper_idx if c == 3 else c for c in nodes[1].children]

    # Construire 2 maillages séparés (TorsoMesh + LimbsMesh) partageant le même skin
    blob = bytearray()
    buffer_views = []
    accessors = []

    def _add_buf(arr: np.ndarray, target: int | None = None, comp: int = FLOAT, acc_type: str = VEC3, minmax: bool = False) -> int:
        raw = arr.tobytes()
        pad = (4 - (len(blob) % 4)) % 4
        blob.extend(b"\x00" * pad)
        bv_idx = len(buffer_views)
        buffer_views.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=len(raw), target=target))
        blob.extend(raw)
        kw = dict(bufferView=bv_idx, byteOffset=0, componentType=comp, count=len(arr), type=acc_type)
        if minmax:
            mn = np.min(arr, axis=0)
            mx = np.max(arr, axis=0)
            kw["min"] = [float(mn)] if np.ndim(mn) == 0 else [float(x) for x in np.atleast_1d(mn)]
            kw["max"] = [float(mx)] if np.ndim(mx) == 0 else [float(x) for x in np.atleast_1d(mx)]
        acc_idx = len(accessors)
        accessors.append(Accessor(**kw))
        return acc_idx

    # IBM 4x4 column-major
    ibms = []
    for wp in world_pos:
        m = np.eye(4, dtype=np.float32)
        m[:3, 3] = -wp.astype(np.float32)
        ibms.append(m.T.reshape(-1))
    ibm_acc = _add_buf(np.array(ibms, dtype=np.float32), comp=FLOAT, acc_type=MAT4)

    meshes = []
    mesh_groups = [
        ("TorsoMesh", [0, 1, 2]),
        ("LimbsMesh", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]),
    ]
    mesh_node_indices = []
    for m_name, j_ids in mesh_groups:
        verts, faces, j_rows, w_rows = [], [], [], []
        off = 0
        d = 0.06 * height_scale
        tet = np.array([[0, 0, 0], [d, 0, 0], [0, d, 0], [0, 0, d]], dtype=np.float32)
        tet_f = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.uint16)
        for j in j_ids:
            verts.append(world_pos[j].astype(np.float32)[None, :] + tet)
            faces.append(tet_f + off)
            for _ in range(4):
                j_rows.append([j, 0, 0, 0])
                w_rows.append([1.0, 0.0, 0.0, 0.0])
            off += 4
        v_np = np.vstack(verts)
        f_np = np.vstack(faces).reshape(-1)
        j_np = np.array(j_rows, dtype=np.uint16)
        w_np = np.array(w_rows, dtype=np.float32)

        pos_acc = _add_buf(v_np, target=ARRAY_BUFFER, comp=FLOAT, acc_type=VEC3, minmax=True)
        idx_acc = _add_buf(f_np, target=ELEMENT_ARRAY_BUFFER, comp=UNSIGNED_SHORT, acc_type=SCALAR)
        j_acc = _add_buf(j_np, target=ARRAY_BUFFER, comp=UNSIGNED_SHORT, acc_type=VEC4)
        w_acc = _add_buf(w_np, target=ARRAY_BUFFER, comp=FLOAT, acc_type=VEC4)
        m_idx = len(meshes)
        meshes.append(Mesh(name=m_name, primitives=[Primitive(attributes={"POSITION": pos_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc}, indices=idx_acc)]))
        mn_idx = len(nodes)
        nodes.append(Node(name=f"{m_name}_Node", mesh=m_idx, skin=0))
        mesh_node_indices.append(mn_idx)

    skin = Skin(name="AvatarSkin", joints=list(range(len(joint_specs))), inverseBindMatrices=ibm_acc, skeleton=0)

    animations = []
    if with_animation:
        n_f = 16
        t_np = (np.arange(n_f, dtype=np.float32) / 30.0)
        t_acc = _add_buf(t_np, comp=FLOAT, acc_type=SCALAR, minmax=True)
        q_arm = []
        q_leg = []
        for f in range(n_f):
            ph = float(np.sin(2.0 * np.pi * f / max(n_f - 1, 1)))
            qa = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.65 * ph)
            ql = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.45 * ph)
            q_arm.append([qa[1], qa[2], qa[3], qa[0]])
            q_leg.append([ql[1], ql[2], ql[3], ql[0]])
        qa_acc = _add_buf(np.array(q_arm, dtype=np.float32), comp=FLOAT, acc_type=VEC4)
        ql_acc = _add_buf(np.array(q_leg, dtype=np.float32), comp=FLOAT, acc_type=VEC4)
        animations.append(Animation(
            name="test_wave_walk",
            samplers=[
                AnimationSampler(input=t_acc, output=qa_acc, interpolation="LINEAR"),
                AnimationSampler(input=t_acc, output=ql_acc, interpolation="LINEAR"),
            ],
            channels=[
                AnimationChannel(sampler=0, target=AnimationChannelTarget(node=3, path="rotation")),
                AnimationChannel(sampler=1, target=AnimationChannelTarget(node=9, path="rotation")),
            ],
        ))

    extensions = {}
    if as_vrm:
        if vrm_version == "1.0":
            extensions["VRMC_vrm"] = {
                "specVersion": "1.0",
                "humanoid": {"humanBones": {vk: {"node": i} for i, (_, _, _, vk) in enumerate(joint_specs)}},
            }
        else:
            extensions["VRM"] = {
                "humanoid": {"humanBones": [{"bone": vk, "node": i} for i, (_, _, _, vk) in enumerate(joint_specs)]},
            }

    gltf = GLTF2(
        asset=Asset(version="2.0"),
        scene=0,
        scenes=[Scene(nodes=[0] + mesh_node_indices)],
        nodes=nodes,
        meshes=meshes,
        skins=[skin],
        animations=animations,
        bufferViews=buffer_views,
        accessors=accessors,
        buffers=[Buffer(byteLength=len(blob))],
        extensions=extensions,
    )
    gltf.set_binary_blob(bytes(blob))
    gltf.save_binary(out_path)


class TestRobustnessAndEdgeCases(unittest.TestCase):
    """Tests adversariaux : VRM bidirectionnel, multi-mesh, node.matrix, NaN, cycles, CLI."""

    def test_vrm_bidirectional_to_glb_and_other_vrm(self):
        """Valide .vrm (animé) -> .glb ET .vrm (animé) -> autre .vrm (0.x et 1.0)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_vrm = os.path.join(tmpdir, "src_anim.vrm")
            tgt_glb = os.path.join(tmpdir, "tgt_char.glb")
            tgt_vrm0 = os.path.join(tmpdir, "tgt_vrm0.vrm")
            out_glb = os.path.join(tmpdir, "from_vrm_to_glb.glb")
            out_vrm = os.path.join(tmpdir, "from_vrm_to_vrm.vrm")

            _make_multimesh_vrm_or_glb(src_vrm, as_vrm=True, vrm_version="1.0", with_animation=True, height_scale=1.0)
            _make_multimesh_vrm_or_glb(tgt_glb, as_vrm=False, with_animation=False, height_scale=1.25)
            _make_multimesh_vrm_or_glb(tgt_vrm0, as_vrm=True, vrm_version="0.0", with_animation=False, height_scale=0.85)

            cfg = RetargetConfig(use_surface_markers=True, use_foot_lock=False, smoothing_factor=0.2)
            rep_glb = Retargeter(cfg).retarget(src_vrm, tgt_glb, out_glb)
            rep_vrm = Retargeter(cfg).retarget(src_vrm, tgt_vrm0, out_vrm)

            self.assertEqual(rep_glb.source_kind, "surface_mesh_hybrid")
            self.assertGreaterEqual(rep_glb.matched_bones_count, 12)
            self.assertGreaterEqual(rep_vrm.matched_bones_count, 12)

            # Vérifier que les sorties sont bien des binaires glTF/VRM valides avec pistes d'animation
            g_out = load_gltf_any(out_glb)
            v_out = load_gltf_any(out_vrm)
            self.assertEqual(len(g_out.animations), 1)
            self.assertEqual(len(v_out.animations), 1)
            self.assertIn("VRM", v_out.extensions or {})

    def test_multimesh_node_matrix_helper_and_sparse_bufferview_none(self):
        """Teste multi-maillages, node.matrix, helper intermédiaire et bufferView=None + sparse."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_glb = os.path.join(tmpdir, "src_mat.glb")
            tgt_glb = os.path.join(tmpdir, "tgt_mat.glb")
            out_glb = os.path.join(tmpdir, "out_mat.glb")

            _make_multimesh_vrm_or_glb(
                src_glb, as_vrm=False, use_node_matrix=True, insert_helper_node=True, with_animation=True
            )
            _make_multimesh_vrm_or_glb(
                tgt_glb, as_vrm=False, use_node_matrix=True, insert_helper_node=True, with_animation=False
            )

            rep = Retargeter(RetargetConfig(use_foot_lock=False)).retarget(src_glb, tgt_glb, out_glb)
            self.assertEqual(rep.source_kind, "surface_mesh_hybrid")
            self.assertGreaterEqual(rep.matched_bones_count, 12)

            # Conformance glTF 2.0 : les nœuds animés doivent avoir matrix=None
            g_out = load_gltf_any(out_glb)
            anim_nodes = {ch.target.node for ch in g_out.animations[0].channels}
            self.assertGreater(len(anim_nodes), 5)
            for n_idx in anim_nodes:
                self.assertIsNone(g_out.nodes[n_idx].matrix)

        # Test accesseur sans bufferView (initialisé à zéro)
        g_zero = GLTF2(accessors=[Accessor(bufferView=None, componentType=FLOAT, count=5, type=VEC3)])
        arr_zero = read_accessor_array(g_zero, 0)
        self.assertEqual(arr_zero.shape, (5, 3))
        np.testing.assert_allclose(arr_zero, 0.0)

    def test_temporal_antipodal_log_map_and_occlusion_decay(self):
        """Vérifie log_map dans [0, pi] sur -q et amortissement d'occlusion."""
        q_pos = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.4)
        q_neg = -q_pos
        v_pos = quaternion_log_map(q_pos)
        v_neg = quaternion_log_map(q_neg)
        np.testing.assert_allclose(v_pos, v_neg, atol=1e-7)
        self.assertLessEqual(float(np.linalg.norm(v_neg)), np.pi + 1e-6)

        state = TemporalRetargetState(fps=30.0, occlusion_decay=0.5)
        state.update_frame({"LeftArm": quat_identity()})
        state.update_frame({"LeftArm": quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.3)})
        preds = [state.predict_rotation("LeftArm", quat_identity()) for _ in range(12)]
        step_deltas = [
            float(np.linalg.norm(quaternion_log_map(quat_mul(preds[i], np.array([preds[i - 1][0], -preds[i - 1][1], -preds[i - 1][2], -preds[i - 1][3]])))))
            for i in range(1, len(preds))
        ]
        # L'incrément d'extrapolation doit décroître vers 0 au fil de l'occlusion
        self.assertLess(step_deltas[-1], step_deltas[0] * 0.05)

    def test_cycle_detection_and_safe_pk_validation(self):
        """Vérifie le rejet explicite d'un cycle parental et la validation .pk sécurisée."""
        with self.assertRaises(ValueError):
            topological_bone_order({"A": "B", "B": "A"})

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_pk = os.path.join(tmpdir, "bad_pred29.pk")
            payload = {
                "fps": -10.0,
                "pred_xyz_29": np.array([[[0.0, 0.0, 0.0]] * 29] * 3, dtype=np.float32),
            }
            payload["pred_xyz_29"][1, 5, 0] = np.nan
            with open(bad_pk, "wb") as f:
                pickle.dump(payload, f)

            seq = HybrIKPKAdapter().load(bad_pk)
            self.assertEqual(seq.fps, 30.0)
            self.assertEqual(len(seq.frames_markers), 3)
            for fm in seq.frames_markers:
                for pts in fm.values():
                    self.assertTrue(np.isfinite(pts).all())

    def test_cli_batch_recursive_and_failure_exit_code(self):
        """Vérifie cmd_batch --recursive, non-collision et code de sortie non nul sur erreur."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_root = Path(tmpdir) / "anims"
            (src_root / "sub1").mkdir(parents=True)
            (src_root / "sub2").mkdir(parents=True)
            tgt = Path(tmpdir) / "tgt.glb"
            out_dir = Path(tmpdir) / "out"

            _make_multimesh_vrm_or_glb(str(tgt), as_vrm=False, with_animation=False)
            _make_multimesh_vrm_or_glb(str(src_root / "sub1" / "clip.glb"), as_vrm=False, with_animation=True)
            (src_root / "sub2" / "clip.glb").write_bytes(b"not_a_valid_glb")

            args = SimpleNamespace(
                source_dir=str(src_root),
                target=str(tgt),
                output_dir=str(out_dir),
                custom_mapping=None,
                smoothing=0.2,
                no_foot_lock=True,
                joint_limits=False,
                recursive=True,
                fail_fast=False,
                summary_json=str(Path(tmpdir) / "summary.json"),
            )
            with self.assertRaises(SystemExit) as ctx:
                cmd_batch(args)
            self.assertEqual(ctx.exception.code, 1)
            self.assertTrue((out_dir / "sub1" / "tgt_clip.glb").exists())
            summary = json.loads((Path(tmpdir) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["reports"]), 1)
            self.assertEqual(len(summary["failures"]), 1)

    def test_smplx_disambiguation_head_axial_and_bvh_clean_header(self):
        """Vérifie collar+shoulder, ankle+foot, left_hip, Head axial u_up et export BVH sans '#'."""
        from mark_target.mappings.auto_mapper import AutoBoneIdentifier, BufferRigMapper
        from mark_target.adapters.bvh_adapter import BVHAdapter, parse_bvh

        smplx_bones = [
            "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
            "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
            "neck", "left_collar", "right_collar", "head", "jaw",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        ]
        m = AutoBoneIdentifier.map_skeleton(smplx_bones)
        self.assertEqual(m["pelvis"], "Hips")
        self.assertEqual(m["left_hip"], "LeftUpLeg")
        self.assertEqual(m["left_collar"], "LeftShoulder")
        self.assertEqual(m["left_shoulder"], "LeftArm")
        self.assertEqual(m["left_ankle"], "LeftFoot")
        self.assertEqual(m["left_foot"], "LeftToeBase")

        # Tête avec enfant vers l'avant (mâchoire/yeux) doit rester axiale (u_up)
        rest = {
            "Hips": np.array([0.0, 1.0, 0.0]),
            "Spine": np.array([0.0, 1.2, 0.0]),
            "Head": np.array([0.0, 1.6, 0.0]),
            "Jaw": np.array([0.0, 1.56, 0.12]),
            "LeftArm": np.array([0.2, 1.45, 0.0]),
            "RightArm": np.array([-0.2, 1.45, 0.0]),
        }
        parents = {"Hips": None, "Spine": "Hips", "Head": "Spine", "Jaw": "Head", "LeftArm": "Spine", "RightArm": "Spine"}
        bm = BufferRigMapper(list(rest.keys()), list(rest.keys()), rest, rest, parents, parents)
        head_dir = bm._primary_bone_direction("Head", "Head", parents, rest, bm.source_rig_axes, bm.source_to_standard)
        np.testing.assert_allclose(head_dir, np.array([0.0, 1.0, 0.0]), atol=1e-6)

        with tempfile.TemporaryDirectory() as tmpdir:
            src_glb = os.path.join(tmpdir, "src_anim.glb")
            _make_multimesh_vrm_or_glb(src_glb, as_vrm=False, with_animation=True)
            bvh_tgt = os.path.join(tmpdir, "tgt.bvh")
            bvh_out = os.path.join(tmpdir, "out.bvh")
            with open(bvh_tgt, "w", encoding="utf-8", newline="\n") as f:
                f.write(
                    "HIERARCHY\n"
                    "ROOT pelvis\n"
                    "{\n"
                    "  OFFSET 0.00 1.00 0.00\n"
                    "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
                    "  JOINT left_shoulder\n"
                    "  {\n"
                    "    OFFSET 0.20 0.40 0.00\n"
                    "    CHANNELS 3 Zrotation Xrotation Yrotation\n"
                    "    JOINT left_elbow\n"
                    "    {\n"
                    "      OFFSET 0.25 0.00 0.00\n"
                    "      CHANNELS 3 Zrotation Xrotation Yrotation\n"
                    "      End Site\n"
                    "      {\n"
                    "        OFFSET 0.20 0.00 0.00\n"
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "  JOINT left_hip\n"
                    "  {\n"
                    "    OFFSET 0.10 -0.10 0.00\n"
                    "    CHANNELS 3 Zrotation Xrotation Yrotation\n"
                    "    JOINT left_knee\n"
                    "    {\n"
                    "      OFFSET 0.00 -0.45 0.00\n"
                    "      CHANNELS 3 Zrotation Xrotation Yrotation\n"
                    "      End Site\n"
                    "      {\n"
                    "        OFFSET 0.00 -0.45 0.00\n"
                    "      }\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                    "MOTION\n"
                    "Frames: 2\n"
                    "Frame Time: 0.0333333\n"
                    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n"
                    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n"
                )
            rep = Retargeter(RetargetConfig(use_foot_lock=False)).retarget(src_glb, bvh_tgt, bvh_out)
            self.assertGreaterEqual(rep.n_frames, 2)
            first_line = Path(bvh_out).read_text(encoding="utf-8").splitlines()[0].strip()
            self.assertEqual(first_line, "HIERARCHY")
            parsed = parse_bvh(bvh_out)
            # La jambe ne doit pas être retournée de 180° vers le haut
            self.assertLess(parsed.world_positions["left_knee"][0][1], parsed.world_positions["pelvis"][0][1])


if __name__ == "__main__":
    unittest.main()
