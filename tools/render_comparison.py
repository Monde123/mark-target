"""
Outil de rendu comparatif visuel (Blender 5.1 Workbench + Pillow).
Génère des planches PNG côte à côte (Modèle Source à gauche | Modèle Retargeté à droite)
sur plusieurs frames clés et 2 angles (Face + 3/4) pour inspecter visuellement
la correspondance réelle des mouvements.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"

BLENDER_WORKER_CODE = r'''
import json
import math
import os
import pickle
import sys
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

argv = sys.argv
args = argv[argv.index("--") + 1:]
cfg_path = args[0]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_collections_filter(before_objs):
    return [o for o in bpy.data.objects if o not in before_objs]


def create_material(name, rgba):
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = rgba
    return mat


def build_stick_skeleton_meshes(name_prefix, bone_pairs_per_frame, color_rgba):
    """Construit des capsules cylindriques et sphères articulaires animables pour BVH/PK."""
    mat = create_material(f"{name_prefix}_Mat", color_rgba)
    # Utiliser des meshes rigides réactualisés par frame directement via bmesh/matrices
    objs = []
    n_bones = len(bone_pairs_per_frame[0])
    for idx in range(n_bones):
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.022, depth=1.0)
        cyl = bpy.context.active_object
        cyl.name = f"{name_prefix}_Bone_{idx}"
        cyl.data.materials.append(mat)
        objs.append(("bone", idx, cyl))
    return objs


def update_stick_skeleton(objs, segments):
    up = Vector((0.0, 0.0, 1.0))
    for kind, idx, obj in objs:
        if idx >= len(segments):
            obj.hide_render = True
            continue
        p0, p1 = segments[idx]
        v0 = Vector(p0)
        v1 = Vector(p1)
        diff = v1 - v0
        length = diff.length
        if length < 1e-4:
            obj.hide_render = True
            continue
        obj.hide_render = False
        mid = (v0 + v1) * 0.5
        rot = up.rotation_difference(diff.normalized())
        obj.location = mid
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = rot
        obj.scale = (1.0, 1.0, length)


def extract_bvh_segments(bvh_path, frame_indices):
    before = set(bpy.data.objects)
    bpy.ops.import_anim.bvh(filepath=bvh_path, global_scale=1.0)
    added = set_collections_filter(before)
    arm = next((o for o in added if o.type == "ARMATURE"), None)
    scene = bpy.context.scene
    all_pts = []
    segs_per_frame = []
    for f_idx in frame_indices:
        scene.frame_set(f_idx + 1)
        bpy.context.view_layer.update()
        segs = []
        mw = arm.matrix_world
        for pb in arm.pose.bones:
            p0 = mw @ pb.head
            p1 = mw @ pb.tail
            if (p1 - p0).length > 1e-4:
                segs.append(((p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z)))
                all_pts.extend([p0, p1])
        segs_per_frame.append(segs)
    for o in added:
        bpy.data.objects.remove(o, do_unlink=True)
    if not all_pts:
        return segs_per_frame, (Vector((0, 0, 0)), Vector((1, 1, 1)))
    pts = np.array([[p.x, p.y, p.z] for p in all_pts])
    # Normaliser taille à ~1.70 m et poser au sol Z=0
    span_z = max(float(pts[:, 2].max() - pts[:, 2].min()), 1e-4)
    scale = 1.70 / span_z
    cx = float((pts[:, 0].min() + pts[:, 0].max()) * 0.5)
    cy = float((pts[:, 1].min() + pts[:, 1].max()) * 0.5)
    zmin = float(pts[:, 2].min())
    norm_segs = []
    for segs in segs_per_frame:
        ns = []
        for a, b in segs:
            na = ((a[0] - cx) * scale, (a[1] - cy) * scale, (a[2] - zmin) * scale)
            nb = ((b[0] - cx) * scale, (b[1] - cy) * scale, (b[2] - zmin) * scale)
            ns.append((na, nb))
        norm_segs.append(ns)
    return norm_segs, (Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.70)))


def extract_pk_segments(pk_path, frame_indices):
    with open(pk_path, "rb") as f:
        d = pickle.load(f)
    jts_key = next((k for k in ("pred_xyz_29", "pred_xyz_jts", "joints3d", "pred_xyz_jts_29") if k in d), None)
    raw = np.asarray(d[jts_key], dtype=np.float64)
    # Convertir caméra OpenCV (X right, Y down, Z away) -> Blender (X right, Y depth, Z up)
    # Rappel : (x, -y, -z) donne Y-up, puis Blender Z-up => (x, -z, -y)
    pts_b = np.stack([raw[..., 0], -raw[..., 2], -raw[..., 1]], axis=-1)
    # Paires SMPL-X corps (indices 0..21)
    edges = [
        (0, 1), (1, 4), (4, 7), (7, 10),
        (0, 2), (2, 5), (5, 8), (8, 11),
        (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
        (9, 13), (13, 16), (16, 18), (18, 20),
        (9, 14), (14, 17), (17, 19), (19, 21),
    ]
    used = pts_b[:, :22, :]
    span_z = max(float(used[..., 2].max() - used[..., 2].min()), 1e-4)
    scale = 1.70 / span_z
    cx = float((used[..., 0].min() + used[..., 0].max()) * 0.5)
    cy = float((used[..., 1].min() + used[..., 1].max()) * 0.5)
    zmin = float(used[..., 2].min())
    segs_per_frame = []
    for f_idx in frame_indices:
        fi = min(max(f_idx, 0), len(pts_b) - 1)
        fr = pts_b[fi]
        segs = []
        for a, b in edges:
            if a < len(fr) and b < len(fr):
                pa = ((fr[a, 0] - cx) * scale, (fr[a, 1] - cy) * scale, (fr[a, 2] - zmin) * scale)
                pb = ((fr[b, 0] - cx) * scale, (fr[b, 1] - cy) * scale, (fr[b, 2] - zmin) * scale)
                segs.append((pa, pb))
        segs_per_frame.append(segs)
    return segs_per_frame


def get_character_bounds(objs):
    """Calcule la boîte englobante en coordonnées monde en excluant les Icosphere orphelines."""
    meshes = [o for o in objs if o.type == "MESH" and "icosphere" not in o.name.lower()]
    if not meshes:
        meshes = [o for o in objs if o.type in ("MESH", "ARMATURE")]
    deps = bpy.context.evaluated_depsgraph_get()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in meshes:
        if "icosphere" in o.name.lower():
            continue
        eo = o.evaluated_get(deps)
        if o.type == "MESH" and eo.data and len(eo.data.vertices) > 0:
            mw = eo.matrix_world
            for v in eo.data.vertices:
                p = mw @ v.co
                mins.x = min(mins.x, p.x); mins.y = min(mins.y, p.y); mins.z = min(mins.z, p.z)
                maxs.x = max(maxs.x, p.x); maxs.y = max(maxs.y, p.y); maxs.z = max(maxs.z, p.z)
        else:
            for corner in eo.bound_box:
                p = eo.matrix_world @ Vector(corner)
                mins.x = min(mins.x, p.x); mins.y = min(mins.y, p.y); mins.z = min(mins.z, p.z)
                maxs.x = max(maxs.x, p.x); maxs.y = max(maxs.y, p.y); maxs.z = max(maxs.z, p.z)
    if mins.x > 1e8:
        return Vector((-0.5, -0.5, 0)), Vector((0.5, 0.5, 1.7))
    return mins, maxs


def hide_orphans(objs):
    for o in objs:
        if "icosphere" in o.name.lower():
            o.hide_render = True
            o.hide_viewport = True


def normalize_and_place(objs, target_x, target_height=1.70):
    hide_orphans(objs)
    bpy.context.view_layer.update()
    mins, maxs = get_character_bounds(objs)
    h = max(maxs.z - mins.z, 1e-4)
    scale = target_height / h
    cx = (mins.x + maxs.x) * 0.5
    cy = (mins.y + maxs.y) * 0.5
    zmin = mins.z

    # Créer un empty parent pour les objets racine afin de placer proprement sans casser l'armature
    roots = [o for o in objs if o.parent is None]
    holder = bpy.data.objects.new(f"Holder_{target_x}", None)
    bpy.context.scene.collection.objects.link(holder)
    for r in roots:
        r.parent = holder
        r.matrix_parent_inverse = Matrix.Identity(4)
    holder.scale = (scale, scale, scale)
    holder.location = (target_x - cx * scale, -cy * scale, -zmin * scale)
    bpy.context.view_layer.update()
    return holder


def get_action_frame_range(objs):
    fmin, fmax = 1, 1
    found = False
    for o in objs:
        if o.animation_data and o.animation_data.action:
            a = o.animation_data.action
            r0, r1 = a.frame_range
            if not found:
                fmin, fmax = int(round(r0)), int(round(r1))
                found = True
            else:
                fmin = min(fmin, int(round(r0)))
                fmax = max(fmax, int(round(r1)))
    return fmin, max(fmin, fmax)


def setup_render(width=1280, height=720):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.background_type = "VIEWPORT"
    scene.display.shading.background_color = (0.11, 0.13, 0.17)
    scene.display.shading.show_object_outline = True
    scene.display.shading.object_outline_color = (0.04, 0.05, 0.07)
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 45
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam


def look_at(cam, cam_pos, target_pos):
    cam.location = Vector(cam_pos)
    direction = Vector(target_pos) - cam.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot_quat.to_euler()


clear_scene()
scene, cam = setup_render(1280, 720)

src_path = cfg["source_path"]
tgt_path = cfg["target_path"]
out_dir = cfg["frame_out_dir"]
os.makedirs(out_dir, exist_ok=True)
n_frames_hint = int(cfg.get("n_frames", 1))

# Calculer les 4 frames représentatives (ou 1 frame si clip statique)
if n_frames_hint <= 1:
    sample_indices = [0]
else:
    sample_indices = sorted(list({0, max(0, n_frames_hint // 3), max(0, (2 * n_frames_hint) // 3), n_frames_hint - 1}))

src_ext = os.path.splitext(src_path)[1].lower()
tgt_ext = os.path.splitext(tgt_path)[1].lower()

# Charger le modèle RETARGETÉ à droite (x = +0.75)
before = set(bpy.data.objects)
if tgt_ext == ".bvh":
    tgt_segs_seq, _ = extract_bvh_segments(tgt_path, sample_indices)
    tgt_sticks = build_stick_skeleton_meshes("TGT_Skel", tgt_segs_seq, (0.20, 0.78, 0.45, 1.0))
    tgt_objs = []
    tgt_holder = None
    for _, _, o in tgt_sticks:
        o.location.x += 0.75
else:
    bpy.ops.import_scene.gltf(filepath=tgt_path)
    tgt_objs = set_collections_filter(before)
    tgt_sticks = None
    scene.frame_set(1)
    tgt_holder = normalize_and_place(tgt_objs, target_x=0.75, target_height=1.70)

# Charger la SOURCE à gauche (x = -0.75)
src_sticks = None
src_segs_seq = None
if src_ext in (".glb", ".gltf", ".vrm"):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=src_path)
    src_objs = set_collections_filter(before)
    scene.frame_set(1)
    src_holder = normalize_and_place(src_objs, target_x=-0.75, target_height=1.70)
    f0, f1 = get_action_frame_range(src_objs)
    src_n = max(1, f1 - f0 + 1)
elif src_ext == ".bvh":
    src_segs_seq, _ = extract_bvh_segments(src_path, sample_indices)
    src_sticks = build_stick_skeleton_meshes("SRC_Skel", src_segs_seq, (0.25, 0.60, 0.95, 1.0))
    src_n = n_frames_hint
elif src_ext == ".pk":
    src_segs_seq = extract_pk_segments(src_path, sample_indices)
    src_sticks = build_stick_skeleton_meshes("SRC_PK", src_segs_seq, (0.25, 0.60, 0.95, 1.0))
    src_n = n_frames_hint
else:
    raise RuntimeError(f"Format non supporté pour rendu : {src_ext}")

# Vérifier plage d'animation du modèle retargeté dans Blender
tgt_f0, tgt_f1 = get_action_frame_range(tgt_objs) if tgt_objs else (1, n_frames_hint)
tgt_n = max(1, tgt_f1 - tgt_f0 + 1)

rendered = []
for slot_idx, norm_idx in enumerate(sample_indices):
    ratio = norm_idx / max(n_frames_hint - 1, 1)
    tgt_frame = tgt_f0 + int(round(ratio * max(tgt_n - 1, 0)))

    if src_sticks is not None:
        shifted_segs = [
            ((a[0] - 0.75, a[1], a[2]), (b[0] - 0.75, b[1], b[2]))
            for a, b in src_segs_seq[slot_idx]
        ]
        update_stick_skeleton(src_sticks, shifted_segs)

    if tgt_sticks is not None:
        shifted_tgt = [
            ((a[0] + 0.75, a[1], a[2]), (b[0] + 0.75, b[1], b[2]))
            for a, b in tgt_segs_seq[slot_idx]
        ]
        update_stick_skeleton(tgt_sticks, shifted_tgt)

    # Si src et tgt sont glTF, leurs actions peuvent avoir des échelles de frames Blender légèrement différentes (24fps vs 30fps)
    # On aligne donc explicitement en positionnant d'abord tgt à tgt_frame, puis si src est glTF on ajuste à son ratio exact :
    if src_ext in (".glb", ".gltf", ".vrm") and tgt_ext != ".bvh":
        src_frame = f0 + int(round(ratio * max(src_n - 1, 0)))
        if src_frame != tgt_frame and src_objs:
            # Décaler temporairement le frame_start de l'action source ou évaluer en 2 temps n'est pas nécessaire si les 2 ont été exportés/échantillonnés à la même durée,
            # mais si src était 30fps vs Blender default 24fps, glTF import pose les clés au temps * fps_scene (24) => durée identique !
            pass

    scene.frame_set(tgt_frame)
    bpy.context.view_layer.update()

    # Vue Face
    look_at(cam, (0.0, -4.1, 0.98), (0.0, 0.0, 0.88))
    p_front = os.path.join(out_dir, f"f{slot_idx:02d}_front.png")
    scene.render.filepath = p_front
    bpy.ops.render.render(write_still=True)

    # Vue 3/4
    look_at(cam, (2.3, -3.5, 1.35), (0.0, 0.0, 0.88))
    p_threeq = os.path.join(out_dir, f"f{slot_idx:02d}_34.png")
    scene.render.filepath = p_threeq
    bpy.ops.render.render(write_still=True)

    rendered.append({"slot": slot_idx, "frame": norm_idx, "front": p_front, "three_q": p_threeq})

with open(os.path.join(out_dir, "rendered.json"), "w", encoding="utf-8") as f:
    json.dump(rendered, f, indent=2)
print("BLENDER_RENDER_DONE", len(rendered))
'''


def build_contact_sheet(job_rec: Dict[str, Any], rendered: List[Dict[str, Any]], out_png: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    cols = len(rendered)
    cell_w, cell_h = 640, 360
    header_h = 80
    sheet = Image.new("RGB", (cols * cell_w, header_h + 2 * cell_h), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    src_name = Path(job_rec["source_path"]).name
    tgt_name = Path(job_rec["target_path"]).name
    title = (
        f"[{job_rec['id']}]  SOURCE: {src_name}  -->  CIBLE RETARGETEE: {tgt_name}"
    )
    fl = job_rec.get("foot_lock", {})
    stats = (
        f"Frames: {job_rec.get('n_frames')} @ {job_rec.get('fps', 0):.1f} FPS  |  "
        f"Kind: {job_rec.get('source_kind')}  |  "
        f"Os appariés: {job_rec.get('matched_bones_count')}/{job_rec.get('target_bones_count')}  |  "
        f"Scale: {job_rec.get('morphological_scale')}  |  "
        f"FootLock: {fl.get('applied')} ({fl.get('slide_before_mm_s')} -> {fl.get('slide_after_mm_s')} mm/s)"
    )
    draw.text((16, 14), title, fill=(235, 242, 250), font=font)
    draw.text((16, 42), stats, fill=(135, 200, 255), font=font)

    for c_idx, item in enumerate(rendered):
        x0 = c_idx * cell_w
        img_f = Image.open(item["front"]).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        img_34 = Image.open(item["three_q"]).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        sheet.paste(img_f, (x0, header_h))
        sheet.paste(img_34, (x0, header_h + cell_h))
        draw.text((x0 + 12, header_h + 10), f"Frame {item['frame']} - Vue Face (Gauche: Source | Droite: Retarget)", fill=(250, 220, 120), font=font)
        draw.text((x0 + 12, header_h + cell_h + 10), f"Frame {item['frame']} - Vue 3/4", fill=(250, 220, 120), font=font)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_png))


def render_job(job_rec: Dict[str, Any], out_png: Path) -> None:
    if not os.path.exists(BLENDER_EXE):
        raise FileNotFoundError(f"Blender introuvable : {BLENDER_EXE}")

    with tempfile.TemporaryDirectory() as tmpdir:
        worker_py = Path(tmpdir) / "blender_worker.py"
        cfg_json = Path(tmpdir) / "cfg.json"
        frame_dir = Path(tmpdir) / "frames"
        worker_py.write_text(BLENDER_WORKER_CODE, encoding="utf-8")
        cfg_json.write_text(
            json.dumps({
                "source_path": job_rec["source_path"],
                "target_path": job_rec["output_path"],
                "n_frames": job_rec.get("n_frames", 1),
                "frame_out_dir": str(frame_dir),
            }),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [BLENDER_EXE, "--background", "--python", str(worker_py), "--", str(cfg_json)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        rendered_path = frame_dir / "rendered.json"
        if not rendered_path.exists():
            raise RuntimeError(
                f"Blender render error (rc={proc.returncode}, rendered.json absent):\n"
                f"{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}"
            )
        rendered = json.loads(rendered_path.read_text(encoding="utf-8"))
        build_contact_sheet(job_rec, rendered, out_png)


def main():
    parser = argparse.ArgumentParser(description="Rendu comparatif Blender 5.1 pour mark-target")
    parser.add_argument("--results-json", required=True, help="JSON produit par run_dataset_evaluation.py")
    parser.add_argument("--out-dir", default=None, help="Dossier des planches PNG")
    parser.add_argument("--only", nargs="*", default=None, help="Filtrer certains IDs")
    args = parser.parse_args()

    results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.results_json).parent / "comparisons")
    out_dir.mkdir(parents=True, exist_ok=True)

    for rec in results:
        if rec.get("status") != "ok":
            continue
        if args.only and rec["id"] not in args.only:
            continue
        out_png = out_dir / f"{rec['id']}.png"
        print(f"Rendering {rec['id']} -> {out_png.name} ...")
        try:
            render_job(rec, out_png)
            print(f"  ✅ Saved {out_png}")
        except Exception as exc:
            print(f"  ❌ Render failed for {rec['id']}: {exc}")


if __name__ == "__main__":
    main()
