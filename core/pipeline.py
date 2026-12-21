"""
Reusable bot pipeline runner for Blender 4.5+ / 5.x.

Usage:
  blender --background --factory-startup --python-exit-code 1 \
    --python core/pipeline.py -- --bot explorer_bot --render-refs

Optional flags:
  --skip-render   Skip Cycles renders (fast build + validate + FBX export)
  --skip-fbx      Skip Unity FBX export
  --no-rig        Build geometry only without humanoid rig or validation
  --test-pose     Apply test pose for renders (auto-reset before FBX export)
  --res 1024      Square render resolution
  --samples 24    Cycles samples
  --device GPU    Use GPU backend if available (falls back to CPU)
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import rig_humanoid

IS_BLENDER_5_PLUS = bpy.app.version >= (5, 0, 0)

VIEW_CONFIGS = {
    "front": {
        "cam_dir": Vector((0.0, -1.0, 0.0)),
        "plane_normal": Vector((0.0, -1.0, 0.0)),
        "plane_offset": Vector((0.0, 1.0, 0.0)),
    },
    "back": {
        "cam_dir": Vector((0.0, 1.0, 0.0)),
        "plane_normal": Vector((0.0, 1.0, 0.0)),
        "plane_offset": Vector((0.0, -1.0, 0.0)),
    },
    "side_left": {
        "cam_dir": Vector((1.0, 0.0, 0.0)),
        "plane_normal": Vector((1.0, 0.0, 0.0)),
        "plane_offset": Vector((-1.0, 0.0, 0.0)),
    },
    "side_right": {
        "cam_dir": Vector((-1.0, 0.0, 0.0)),
        "plane_normal": Vector((-1.0, 0.0, 0.0)),
        "plane_offset": Vector((1.0, 0.0, 0.0)),
    },
}

VIEW_ALIASES = {
    "side": "side_left",
    "left": "side_left",
    "right": "side_right",
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build, rig, validate, render, and export a bot.")
    parser.add_argument("--bot", type=str, required=True, help="Folder name inside bots/.")
    parser.add_argument("--res", type=int, default=1024, help="Square render resolution in pixels.")
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples per render.")
    parser.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    parser.add_argument("--render-refs", action="store_true", help="Overlay reference planes in ortho renders.")
    parser.add_argument("--skip-render", action="store_true", help="Skip Cycles verification renders.")
    parser.add_argument("--skip-fbx", action="store_true", help="Skip Unity FBX export.")
    parser.add_argument("--no-rig", action="store_true", help="Build mesh only (skip rigging & validation).")
    parser.add_argument("--test-pose", action="store_true", help="Render with test pose (reset before FBX).")
    return parser.parse_args(argv)


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


def clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.materials,
        bpy.data.images,
    ):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def get_or_create_collection(name: str) -> bpy.types.Collection:
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def normalize_view_name(raw: str) -> str:
    name = VIEW_ALIASES.get(raw.strip().lower(), raw.strip().lower())
    if name not in VIEW_CONFIGS:
        raise ValueError(
            f"Unknown panel view '{raw}'. Valid names: {sorted(VIEW_CONFIGS)} "
            f"or aliases {sorted(VIEW_ALIASES)}."
        )
    return name


def load_bot_module(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"Bot model script not found: {model_path}")
    module_spec = importlib.util.spec_from_file_location("active_bot_model", str(model_path))
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Could not load Python module from: {model_path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not callable(getattr(module, "build", None)):
        raise AttributeError(f"{model_path} must define build(spec, coll).")
    return module


def slice_turnaround_sheet(sheet_path: Path, panel_names: list[str], crop_dir: Path) -> dict[str, Path]:
    if not sheet_path.is_file():
        raise FileNotFoundError(f"Turnaround sheet not found: {sheet_path}")

    crop_dir.mkdir(parents=True, exist_ok=True)
    src = bpy.data.images.load(str(sheet_path.resolve()))
    width, height = src.size[0], src.size[1]
    channels = 4

    buf = np.empty(width * height * channels, dtype=np.float32)
    src.pixels.foreach_get(buf)
    arr = buf.reshape((height, width, channels))
    bpy.data.images.remove(src)

    count = len(panel_names)
    saved: dict[str, Path] = {}
    for i, view_name in enumerate(panel_names):
        x0 = int(round(i * width / count))
        x1 = int(round((i + 1) * width / count))
        crop = np.ascontiguousarray(arr[:, x0:x1, :])
        crop_h, crop_w = crop.shape[0], crop.shape[1]

        out_path = crop_dir / f"{view_name}.png"
        dst = bpy.data.images.new(name=f"crop_{view_name}", width=crop_w, height=crop_h, alpha=True)
        dst.pixels.foreach_set(crop.ravel())
        dst.file_format = "PNG"
        dst.filepath_raw = str(out_path.resolve())
        dst.save()
        bpy.data.images.remove(dst)
        saved[view_name] = out_path

    return saved


def resolve_reference_paths(spec: dict, bot_dir: Path, out_dir: Path, allow_missing: bool) -> dict[str, Path]:
    if "refs" in spec and isinstance(spec["refs"], dict):
        refs: dict[str, Path] = {}
        for raw_view, rel_path in spec["refs"].items():
            view = normalize_view_name(raw_view)
            p = Path(rel_path)
            p = p if p.is_absolute() else (bot_dir / p).resolve()
            if not p.is_file():
                if allow_missing:
                    continue
                raise FileNotFoundError(f"Reference image not found for {view}: {p}")
            refs[view] = p
        return refs

    sheet_path = Path(spec.get("turnaround", "turnaround.png"))
    sheet_path = sheet_path if sheet_path.is_absolute() else (bot_dir / sheet_path).resolve()
    if not sheet_path.is_file():
        if allow_missing:
            print(f"[WARN] Turnaround sheet not found (skipping refs): {sheet_path}")
            return {}
        raise FileNotFoundError(f"Turnaround sheet not found: {sheet_path}")

    panels_raw = spec.get("panels", "front,side_right,side_left,back")
    panels = [normalize_view_name(p) for p in panels_raw.split(",") if p.strip()]
    return slice_turnaround_sheet(sheet_path, panels, out_dir / "refs_cropped")


def create_ref_empty(
    view_name: str,
    image: bpy.types.Image,
    height: float,
    offset: float,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    cfg = VIEW_CONFIGS[view_name]
    w, h = image.size[0], image.size[1]
    plane_w = height * (w / h)
    display_size = plane_w if w >= h else height

    obj = bpy.data.objects.new(f"REF_EMPTY_{view_name}", None)
    obj.empty_display_type = "IMAGE"
    obj.data = image
    obj.empty_display_size = display_size
    obj.empty_image_depth = "BACK"
    obj.empty_image_side = "FRONT"
    obj.show_empty_image_orthographic = True
    obj.show_empty_image_perspective = False
    obj.use_empty_image_alpha = True
    obj.color = (1.0, 1.0, 1.0, 0.45)
    obj.hide_render = True

    obj.location = cfg["plane_offset"] * offset + Vector((0.0, 0.0, height * 0.5))
    obj.rotation_euler = cfg["plane_normal"].to_track_quat("Z", "Y").to_euler()
    coll.objects.link(obj)
    return obj


def create_ref_emission_plane(
    view_name: str,
    image: bpy.types.Image,
    height: float,
    offset: float,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    cfg = VIEW_CONFIGS[view_name]
    w, h = image.size[0], image.size[1]
    hw = (height * (w / h)) * 0.5
    hh = height * 0.5

    mesh = bpy.data.meshes.new(f"REF_PLANE_MESH_{view_name}")
    verts = [(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for idx, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        uv_layer.data[idx].uv = uv

    mat = bpy.data.materials.new(f"REF_MAT_{view_name}")
    if not IS_BLENDER_5_PLUS:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = "CLIP"

    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0

    transparent = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    output = nodes.new("ShaderNodeOutputMaterial")

    links.new(tex.outputs["Color"], emission.inputs["Color"])
    links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    links.new(transparent.outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])

    mesh.materials.append(mat)

    obj = bpy.data.objects.new(f"REF_PLANE_{view_name}", mesh)
    obj.location = cfg["plane_offset"] * offset + Vector((0.0, 0.0, height * 0.5))
    obj.rotation_euler = cfg["plane_normal"].to_track_quat("Z", "Y").to_euler()
    obj.visible_camera = True
    obj.visible_diffuse = False
    obj.visible_glossy = False
    obj.visible_transmission = False
    obj.visible_volume_scatter = False
    obj.visible_shadow = False
    obj.hide_render = True
    coll.objects.link(obj)
    return obj


def add_studio_lighting(height: float, coll: bpy.types.Collection) -> None:
    target = Vector((0.0, 0.0, height * 0.5))
    world = bpy.context.scene.world or bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    if not IS_BLENDER_5_PLUS:
        world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.90, 0.91, 0.93, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    rig = [
        ("Key_Light", Vector((2.6, -2.8, height * 1.4)), 220.0, 1.8),
        ("Fill_Light", Vector((-2.8, -2.0, height * 0.9)), 90.0, 2.5),
        ("Rim_Light", Vector((0.4, 3.0, height * 1.5)), 140.0, 2.0),
    ]
    for name, loc, energy, size in rig:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.size = size
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        light_obj.location = loc
        light_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(light_obj)


def create_verification_cameras(
    height: float,
    ortho_views: list[str],
    coll: bpy.types.Collection,
) -> dict[str, bpy.types.Object]:
    target = Vector((0.0, 0.0, height * 0.5))
    ortho_scale = height * 1.18
    ortho_dist = height * 3.0
    cameras: dict[str, bpy.types.Object] = {}

    for view_name in ortho_views:
        cfg = VIEW_CONFIGS[view_name]
        cam_data = bpy.data.cameras.new(f"CAM_{view_name}")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
        cam_data.clip_start = 0.05
        cam_data.clip_end = 100.0

        cam_obj = bpy.data.objects.new(f"CAM_{view_name}", cam_data)
        cam_loc = target + cfg["cam_dir"] * ortho_dist
        cam_obj.location = cam_loc
        cam_obj.rotation_euler = (target - cam_loc).to_track_quat("-Z", "Y").to_euler()
        coll.objects.link(cam_obj)
        cameras[view_name] = cam_obj

    az = math.radians(35.0)
    el = math.radians(12.0)
    lens_mm = 50.0
    sensor_mm = 36.0
    margin = 1.32
    persp_dist = (height * margin * 0.5) / ((sensor_mm * 0.5) / lens_mm)

    cam_34_data = bpy.data.cameras.new("CAM_three_quarter")
    cam_34_data.type = "PERSP"
    cam_34_data.lens = lens_mm
    cam_34_data.sensor_width = sensor_mm

    cam_34_obj = bpy.data.objects.new("CAM_three_quarter", cam_34_data)
    cam_34_loc = target + Vector((
        persp_dist * math.sin(az) * math.cos(el),
        -persp_dist * math.cos(az) * math.cos(el),
        persp_dist * math.sin(el),
    ))
    cam_34_obj.location = cam_34_loc
    cam_34_obj.rotation_euler = (target - cam_34_loc).to_track_quat("-Z", "Y").to_euler()
    coll.objects.link(cam_34_obj)
    cameras["three_quarter"] = cam_34_obj
    return cameras


def configure_render(res: int, samples: int, device: str) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_file_extension = True

    img_settings = scene.render.image_settings
    if hasattr(img_settings, "media_type"):
        img_settings.media_type = "IMAGE"
    img_settings.file_format = "PNG"
    img_settings.color_mode = "RGBA"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    cycles = scene.cycles
    cycles.samples = samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.05
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.device = "CPU"

    if device == "GPU":
        cycles_prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                cycles_prefs.compute_device_type = backend
                cycles_prefs.get_devices()
                if any(d.type == backend for d in cycles_prefs.devices):
                    for d in cycles_prefs.devices:
                        d.use = d.type == backend
                    cycles.device = "GPU"
                    print(f"[INFO] Cycles GPU enabled ({backend})")
                    break
            except Exception:
                continue
        if cycles.device != "GPU":
            print("[WARN] No supported GPU backend found; falling back to CPU.")


def export_unity_fbx(
    coll: bpy.types.Collection,
    out_path: Path,
    reset_pose: bool = True,
) -> Path:
    """Export only Armature + Mesh objects in `coll` as a Unity-ready FBX."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    export_objs = [o for o in coll.objects if o.type in {"ARMATURE", "MESH"}]
    if not export_objs:
        raise ValueError(f"No Armature or Mesh objects found in collection '{coll.name}'.")

    if reset_pose:
        for obj in export_objs:
            if obj.type == "ARMATURE" and obj.pose:
                for pb in obj.pose.bones:
                    pb.location = (0.0, 0.0, 0.0)
                    pb.rotation_euler = (0.0, 0.0, 0.0)
                    pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                    pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    for obj in export_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = next(
        (o for o in export_objs if o.type == "ARMATURE"),
        export_objs[0],
    )

    bpy.ops.export_scene.fbx(
        filepath=str(out_path),
        check_existing=False,
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Z",
        axis_up="Y",
        bake_space_transform=False,
        use_mesh_modifiers=True,
        mesh_smooth_type="FACE",
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        add_leaf_bones=False,
        bake_anim=False,
        path_mode="COPY",
        embed_textures=True,
    )
    print(f"[EXPORTED FBX] {out_path}")
    return out_path


def main() -> None:
    args = parse_args()
    bot_dir = ROOT_DIR / "bots" / args.bot
    spec_path = bot_dir / "spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Bot spec not found: {spec_path}")

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    bot_name = spec.get("name", args.bot)
    height = float(spec["height"])
    offset = float(spec.get("offset", 1.5))

    renders_dir = resolve_path(spec.get("renders_out", f"renders/{bot_name}"))
    blend_path = resolve_path(spec.get("blend_out", f"out/{bot_name}.blend"))
    fbx_path = resolve_path(spec.get("export_fbx", f"out/{bot_name}.fbx"))
    renders_dir.mkdir(parents=True, exist_ok=True)

    clear_scene()
    refs_coll = get_or_create_collection("References")
    char_coll = get_or_create_collection("Character")
    rig_coll = get_or_create_collection("VerificationRig")

    ref_paths = resolve_reference_paths(spec, bot_dir, renders_dir, allow_missing=args.skip_render)
    ref_planes: dict[str, bpy.types.Object] = {}
    for view_name, path in ref_paths.items():
        img = bpy.data.images.load(str(path.resolve()))
        img.pack()
        create_ref_empty(view_name, img, height, offset, refs_coll)
        if args.render_refs and not args.skip_render:
            ref_planes[view_name] = create_ref_emission_plane(view_name, img, height, offset, refs_coll)

    # Dynamically load and build the bot geometry
    model_mod = load_bot_module(bot_dir / "model.py")
    model_mod.build(spec, char_coll)

    # Rig via obj['bone'] and validate (fails with exit code 1 on errors)
    if not args.no_rig:
        rig_humanoid.build_humanoid_rig(spec, char_coll, test_pose=args.test_pose)

    ortho_views = list(ref_paths.keys()) or ["front", "side_right", "side_left", "back"]
    add_studio_lighting(height, rig_coll)
    cameras = create_verification_cameras(height, ortho_views, rig_coll)

    if not args.skip_render:
        configure_render(args.res, args.samples, args.device)
        scene = bpy.context.scene
        for view_name, cam_obj in cameras.items():
            for plane_view, plane_obj in ref_planes.items():
                plane_obj.hide_render = plane_view != view_name
            scene.camera = cam_obj
            out_file = renders_dir / f"{view_name}.png"
            scene.render.filepath = str(out_file)
            bpy.ops.render.render(write_still=True)
            print(f"[RENDERED] {out_file}")

    for plane_obj in ref_planes.values():
        mesh_data = plane_obj.data
        bpy.data.objects.remove(plane_obj, do_unlink=True)
        if mesh_data and mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)

    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[SAVED] {blend_path}")

    if not args.skip_fbx:
        export_unity_fbx(char_coll, fbx_path, reset_pose=True)


if __name__ == "__main__":
    main()