"""Procedural Blender geometry builder for the Iron Giant (4.5.1 LTS / 5.x safe).

World conventions (Blender Z-up):
  - Feet soles strictly at Z = 0.0, dorsal head fin apex at Z = spec["height"].
  - Faces -Y (front), +Y is back, +X is robot LEFT (.L), -X is robot RIGHT (.R).
  - Entry point: build(spec, coll) -> list[bpy.types.Object]
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import bmesh
import bpy
from mathutils import Matrix, Vector

# Adjust only here if core/rig_humanoid.py uses a different bone naming scheme.
BONE_NAMES = {
    "hips": "hips",
    "spine": "spine",
    "chest": "chest",
    "neck": "neck",
    "head": "head",
    "shoulder.L": "shoulder.L",
    "shoulder.R": "shoulder.R",
    "upper_arm.L": "upper_arm.L",
    "upper_arm.R": "upper_arm.R",
    "forearm.L": "forearm.L",
    "forearm.R": "forearm.R",
    "hand.L": "hand.L",
    "hand.R": "hand.R",
    "thigh.L": "thigh.L",
    "thigh.R": "thigh.R",
    "shin.L": "shin.L",
    "shin.R": "shin.R",
    "foot.L": "foot.L",
    "foot.R": "foot.R",
    "toe.L": "foot.L",
    "toe.R": "foot.R",
}


# ---------------------------------------------------------------------------
# Materials (Blender 4.5.1 LTS & 5.x forward-compatible)
# ---------------------------------------------------------------------------

def _make_material(
    name: str,
    rgb: Sequence[float],
    metallic: float = 0.72,
    roughness: float = 0.44,
    specular_ior: float = 0.5,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)

    # Guard avoids the Blender 5.2+ deprecation warning while supporting 4.5 LTS.
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (0, 0)

    out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None:
        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (300, 0)

    rgba = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior

    if emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    elif "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.0

    if not out.inputs["Surface"].is_linked:
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return mat


def _build_palette_materials(spec: dict) -> dict[str, bpy.types.Material]:
    prefix = spec.get("material_prefix", "IronGiant")
    pal = spec["palette"]
    return {
        "primary": _make_material(f"{prefix}_primary", pal["primary"], metallic=0.68, roughness=0.46),
        "secondary": _make_material(f"{prefix}_secondary", pal["secondary"], metallic=0.72, roughness=0.42),
        "joint": _make_material(f"{prefix}_joint", pal["joint"], metallic=0.62, roughness=0.52),
        "trim": _make_material(f"{prefix}_trim", pal["trim"], metallic=0.80, roughness=0.36),
        "accent": _make_material(f"{prefix}_accent", pal["accent"], metallic=0.50, roughness=0.58),
        "visor": _make_material(f"{prefix}_visor", pal["visor"], metallic=0.15, roughness=0.30),
        "eye_glow": _make_material(
            f"{prefix}_eye_glow",
            pal["eye_glow"],
            metallic=0.0,
            roughness=0.12,
            emission_strength=6.5,
        ),
    }


# ---------------------------------------------------------------------------
# Pure bmesh Geometry Helpers (normalized 0..1 space, scaled on finalize)
# ---------------------------------------------------------------------------

def _finalize(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    bone_key: str,
    height: float,
    smooth: bool = False,
) -> bpy.types.Object:
    bmesh.ops.scale(bm, vec=(height, height, height), verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    poly_count = len(mesh.polygons)
    if poly_count:
        mesh.polygons.foreach_set("use_smooth", [bool(smooth)] * poly_count)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    obj["bone"] = BONE_NAMES[bone_key]
    coll.objects.link(obj)
    return obj


def _add_loft(
    bm: bmesh.types.BMesh,
    rings: Sequence[Sequence[tuple[float, float, float]]],
    cap_start: bool = True,
    cap_end: bool = True,
) -> None:
    if len(rings) < 2:
        return
    n = len(rings[0])
    bm_rings = [[bm.verts.new(p) for p in ring] for ring in rings]
    for r_idx in range(len(bm_rings) - 1):
        r0 = bm_rings[r_idx]
        r1 = bm_rings[r_idx + 1]
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    if cap_start and n >= 3:
        bm.faces.new(list(reversed(bm_rings[0])))
    if cap_end and n >= 3:
        bm.faces.new(bm_rings[-1])


def _superellipse_ring(
    cx: float,
    cy: float,
    z: float,
    rx: float,
    ry: float,
    segs: int = 16,
    p: float = 2.0,
    phase: float = 0.0,
) -> list[tuple[float, float, float]]:
    exp = 2.0 / p
    pts: list[tuple[float, float, float]] = []
    for i in range(segs):
        a = phase + (2.0 * math.pi * i) / segs
        ca = math.cos(a)
        sa = math.sin(a)
        x = cx + math.copysign(abs(ca) ** exp, ca) * rx
        y = cy + math.copysign(abs(sa) ** exp, sa) * ry
        pts.append((x, y, z))
    return pts


def _axis_basis(d: Vector) -> tuple[Vector, Vector]:
    ref = Vector((0.0, 1.0, 0.0)) if abs(d.z) > 0.85 else Vector((0.0, 0.0, 1.0))
    u = d.cross(ref).normalized()
    v = d.cross(u).normalized()
    return u, v


def _add_cylinder_along(
    bm: bmesh.types.BMesh,
    p0: Sequence[float],
    p1: Sequence[float],
    r0: float,
    r1: float,
    segs: int = 16,
    cap_start: bool = True,
    cap_end: bool = True,
    phase: float = 0.0,
) -> None:
    v0 = Vector(p0)
    v1 = Vector(p1)
    axis = v1 - v0
    if axis.length < 1e-6:
        return
    d = axis.normalized()
    u, v = _axis_basis(d)

    ring0 = []
    ring1 = []
    for i in range(segs):
        a = phase + (2.0 * math.pi * i) / segs
        dir_vec = u * math.cos(a) + v * math.sin(a)
        ring0.append(tuple(v0 + dir_vec * r0))
        ring1.append(tuple(v1 + dir_vec * r1))
    _add_loft(bm, (ring0, ring1), cap_start=cap_start, cap_end=cap_end)


def _add_loft_along(
    bm: bmesh.types.BMesh,
    p0: Sequence[float],
    p1: Sequence[float],
    stations: Sequence[tuple[float, float, float]],
    segs: int = 8,
    phase: float = 0.0,
    cap_start: bool = True,
    cap_end: bool = True,
) -> None:
    v0 = Vector(p0)
    v1 = Vector(p1)
    axis = v1 - v0
    if axis.length < 1e-6:
        return
    u, v = _axis_basis(axis.normalized())

    rings = []
    for t, rx, ry in stations:
        c = v0 + axis * t
        ring = []
        for i in range(segs):
            a = phase + (2.0 * math.pi * i) / segs
            offset = u * (math.cos(a) * rx) + v * (math.sin(a) * ry)
            ring.append(tuple(c + offset))
        rings.append(ring)
    _add_loft(bm, rings, cap_start=cap_start, cap_end=cap_end)


def _add_box(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    sx: float,
    sy: float,
    sz: float,
    rot_euler: tuple[float, float, float] | None = None,
    bevel: float = 0.0,
    bevel_segs: int = 1,
) -> None:
    mat = Matrix.Translation(Vector(center))
    if rot_euler is not None:
        rx, ry, rz = rot_euler
        mat = mat @ Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X")
    mat = mat @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    if bevel > 0.0:
        edges = list({e for v in ret["verts"] for e in v.link_edges})
        bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel,
            segments=bevel_segs,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )


def _add_uvsphere(
    bm: bmesh.types.BMesh,
    center: Sequence[float],
    rx: float,
    ry: float,
    rz: float,
    u_segs: int = 16,
    v_segs: int = 10,
) -> None:
    mat = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((rx, ry, rz, 1.0))
    bmesh.ops.create_uvsphere(bm, u_segments=u_segs, v_segments=v_segs, radius=1.0, matrix=mat)


def _add_rivet(
    bm: bmesh.types.BMesh,
    pos: Sequence[float],
    normal: Sequence[float],
    radius: float = 0.0026,
    height: float = 0.0022,
    segs: int = 8,
) -> None:
    p = Vector(pos)
    n = Vector(normal).normalized()
    _add_cylinder_along(bm, p - n * 0.0008, p + n * height, radius, radius * 0.58, segs=segs)


# ---------------------------------------------------------------------------
# Body Modules
# ---------------------------------------------------------------------------

def _build_head_and_neck(spec: dict, mats: dict, coll: bpy.types.Collection, out: list) -> None:
    h = float(spec["height"])
    j = spec["joints"]
    neck_z = j["neck_z"]
    head_base_z = j["head_base_z"]

    # Collar rim & ribbed cylindrical neck
    bm_collar = bmesh.new()
    _add_cylinder_along(bm_collar, (0.0, 0.003, neck_z - 0.010), (0.0, 0.003, neck_z + 0.004), 0.036, 0.033, segs=20)
    out.append(_finalize("Neck_Collar", bm_collar, mats["secondary"], coll, "neck", h, smooth=True))

    bm_neck = bmesh.new()
    neck_rings = []
    n_ribs = 4
    z0 = neck_z + 0.002
    z1 = head_base_z + 0.008
    steps = n_ribs * 2 + 1
    for i in range(steps):
        t = i / (steps - 1)
        z = z0 + (z1 - z0) * t
        r = 0.031 if i % 2 == 1 else 0.0255
        neck_rings.append(_superellipse_ring(0.0, 0.004, z, r, r * 0.96, segs=20, p=2.0))
    _add_loft(bm_neck, neck_rings)
    out.append(_finalize("Neck_Rings", bm_neck, mats["joint"], coll, "neck", h, smooth=True))

    # Head cranium dome (flattened front face plane facing -Y)
    bm_dome = bmesh.new()
    dome_levels = [
        (0.908, 0.041, 0.049, 0.002, 2.3),
        (0.922, 0.043, 0.052, 0.002, 2.3),
        (0.942, 0.042, 0.052, 0.002, 2.2),
        (0.958, 0.039, 0.048, 0.003, 2.1),
        (0.971, 0.032, 0.039, 0.004, 2.0),
        (0.981, 0.020, 0.025, 0.004, 2.0),
        (0.988, 0.005, 0.006, 0.004, 2.0),
    ]
    dome_rings = []
    for z, rx, ry, cy, p in dome_levels:
        ring = _superellipse_ring(0.0, cy, z, rx, ry, segs=24, p=p)
        # Flatten the lower vertical face plane for crisp recessed eye mounting.
        clamped = []
        front_limit = -0.050 if z <= 0.958 else -0.050 + (z - 0.958) * 1.4
        for x, y, rz in ring:
            clamped.append((x, max(y, front_limit) if y < 0.0 else y, rz))
        dome_rings.append(clamped)
    _add_loft(bm_dome, dome_rings)
    out.append(_finalize("Head_Cranium", bm_dome, mats["primary"], coll, "head", h, smooth=True))

    # Articulated blocky jaw / chin
    bm_jaw = bmesh.new()
    jaw_rings = [
        # (z, front_w, mid_w, back_w, y_front, y_back)
        (head_base_z, 0.025, 0.036, 0.031, -0.049, 0.034),
        (0.892, 0.028, 0.040, 0.035, -0.052, 0.041),
        (0.916, 0.031, 0.042, 0.038, -0.051, 0.044),
    ]
    pts_rings = []
    for z, fw, mw, bw, yf, yb in jaw_rings:
        pts_rings.append([
            (-fw, yf, z),
            (fw, yf, z),
            (mw, -0.015, z),
            (mw, 0.012, z),
            (bw, yb, z),
            (-bw, yb, z),
            (-mw, 0.012, z),
            (-mw, -0.015, z),
        ])
    _add_loft(bm_jaw, pts_rings)
    out.append(_finalize("Head_Jaw", bm_jaw, mats["primary"], coll, "head", h, smooth=False))

    # Jaw hinge seam accent strips (classic vertical break line on cheeks)
    bm_seam = bmesh.new()
    _add_box(bm_seam, (0.0, -0.0415, 0.909), 0.068, 0.024, 0.0028)
    for sx in (-1.0, 1.0):
        _add_box(bm_seam, (sx * 0.0425, -0.008, 0.899), 0.0030, 0.0030, 0.032)
    out.append(_finalize("Head_JawSeam", bm_seam, mats["accent"], coll, "head", h, smooth=False))

    # Circular side ear hinges / bolts
    bm_ear = bmesh.new()
    bm_ear_cap = bmesh.new()
    for sx in (-1.0, 1.0):
        _add_cylinder_along(
            bm_ear,
            (sx * 0.038, 0.007, 0.908),
            (sx * 0.045, 0.007, 0.908),
            0.0155,
            0.0145,
            segs=20,
        )
        _add_cylinder_along(
            bm_ear_cap,
            (sx * 0.044, 0.007, 0.908),
            (sx * 0.048, 0.007, 0.908),
            0.0085,
            0.0072,
            segs=16,
        )
    out.append(_finalize("Head_Ears", bm_ear, mats["secondary"], coll, "head", h, smooth=True))
    out.append(_finalize("Head_EarCaps", bm_ear_cap, mats["trim"], coll, "head", h, smooth=True))

    # Central dorsal fin crest (peaks cleanly at head_top_z = 1.000)
    bm_fin = bmesh.new()
    fin_stations = [
        (0.036, 0.916, 0.058, 0.918, 0.0042, 0.0014),
        (0.038, 0.946, 0.060, 0.955, 0.0046, 0.0014),
        (0.024, 0.972, 0.049, 0.986, 0.0046, 0.0013),
        (0.004, 0.980, 0.004, j["head_top_z"], 0.0046, 0.0012),
        (-0.020, 0.973, -0.027, 0.990, 0.0042, 0.0012),
        (-0.039, 0.953, -0.053, 0.958, 0.0034, 0.0011),
    ]
    fin_rings = []
    for iy, iz, oy, oz, bhw, thw in fin_stations:
        fin_rings.append([
            (-bhw, iy, iz),
            (bhw, iy, iz),
            (thw, oy, oz),
            (-thw, oy, oz),
        ])
    _add_loft(bm_fin, fin_rings)
    out.append(_finalize("Head_Fin", bm_fin, mats["secondary"], coll, "head", h, smooth=False))

    # Recessed eye socket bezels + glowing cream-yellow ocular lenses
    bm_bezel = bmesh.new()
    bm_eyes = bmesh.new()
    for sx in (-1.0, 1.0):
        ex = sx * 0.0185
        ez = 0.937
        _add_uvsphere(bm_bezel, (ex, -0.0495, ez), 0.0112, 0.0032, 0.0092, u_segs=20, v_segs=12)
        _add_uvsphere(bm_eyes, (ex, -0.0516, ez), 0.0092, 0.0028, 0.0072, u_segs=20, v_segs=12)
    out.append(_finalize("Head_EyeBezels", bm_bezel, mats["visor"], coll, "head", h, smooth=True))
    out.append(_finalize("Head_Eyes", bm_eyes, mats["eye_glow"], coll, "head", h, smooth=True))


def _chest_ring(
    z: float,
    rx: float,
    y_fc: float,
    y_fm: float,
    y_fs: float,
    y_bs: float,
    y_bm: float,
    y_bc: float,
) -> list[tuple[float, float, float]]:
    return [
        (0.0, -y_fc, z),
        (0.48 * rx, -y_fm, z),
        (0.84 * rx, -y_fs, z),
        (rx, -0.022, z),
        (rx, 0.024, z),
        (0.82 * rx, y_bs, z),
        (0.40 * rx, y_bm, z),
        (0.0, y_bc, z),
        (-0.40 * rx, y_bm, z),
        (-0.82 * rx, y_bs, z),
        (-rx, 0.024, z),
        (-rx, -0.022, z),
        (-0.84 * rx, -y_fs, z),
        (-0.48 * rx, -y_fm, z),
    ]


def _build_torso(spec: dict, mats: dict, coll: bpy.types.Collection, out: list) -> None:
    h = float(spec["height"])
    j = spec["joints"]
    hips_z = j["hips_z"]
    spine_z = j["spine_z"]
    chest_z = j["chest_z"]

    # --- HIPS / PELVIS ---
    bm_axle = bmesh.new()
    _add_cylinder_along(bm_axle, (-0.086, 0.0, hips_z), (0.086, 0.0, hips_z), 0.031, 0.031, segs=20)
    # Ribbed grooves across center differential housing
    for gx in (-0.034, -0.022, -0.010, 0.010, 0.022, 0.034):
        _add_cylinder_along(bm_axle, (gx - 0.003, 0.0, hips_z), (gx + 0.003, 0.0, hips_z), 0.035, 0.035, segs=20)
    # Vertical waist stem connecting axle to lower spine funnel
    _add_cylinder_along(bm_axle, (0.0, 0.0, hips_z + 0.012), (0.0, 0.0, spine_z - 0.022), 0.036, 0.036, segs=18)
    out.append(_finalize("Hips_Axle", bm_axle, mats["secondary"], coll, "hips", h, smooth=True))

    bm_brackets = bmesh.new()
    bm_hip_rivets = bmesh.new()
    for sx in (-1.0, 1.0):
        # Twin arched cheek brackets framing thigh-hip pivot
        bx = sx * 0.086
        _add_cylinder_along(bm_brackets, (bx - 0.016, 0.0, hips_z), (bx + 0.016, 0.0, hips_z), 0.044, 0.044, segs=20)
        # Tapered lower cheek plate extending down along upper thigh
        _add_box(bm_brackets, (bx + sx * 0.006, 0.0, hips_z - 0.032), 0.024, 0.048, 0.068, bevel=0.004)
        # Raised outer curved arch flange facing outward
        for ang_deg in range(-55, 65, 28):
            a = math.radians(ang_deg)
            ry = math.sin(a) * 0.040
            rz = hips_z + math.cos(a) * 0.040
            _add_rivet(bm_hip_rivets, (bx + sx * 0.015, ry, rz), (sx, 0.0, 0.0), radius=0.0024, height=0.0022)
        # Inner differential studs on vertical center faces
        for ang_deg in (-35, 0, 35, 145, 180, 215):
            a = math.radians(ang_deg)
            _add_rivet(
                bm_hip_rivets,
                (sx * 0.056, math.sin(a) * 0.026, hips_z + math.cos(a) * 0.026),
                (sx, 0.0, 0.0),
                radius=0.0022,
                height=0.0020,
            )
    out.append(_finalize("Hips_Brackets", bm_brackets, mats["primary"], coll, "hips", h, smooth=False))
    out.append(_finalize("Hips_Rivets", bm_hip_rivets, mats["trim"], coll, "hips", h, smooth=True))

    # --- SPINE / WAIST FUNNEL, STUDDED BELT & BELLOWS ---
    bm_waist = bmesh.new()
    # Dark flared lower funnel
    funnel_rings = [
        _superellipse_ring(0.0, 0.0, spine_z - 0.030, 0.042, 0.038, segs=24, p=2.0),
        _superellipse_ring(0.0, 0.0, spine_z - 0.010, 0.068, 0.056, segs=24, p=2.0),
        _superellipse_ring(0.0, 0.0, spine_z + 0.002, 0.078, 0.064, segs=24, p=2.0),
    ]
    _add_loft(bm_waist, funnel_rings)
    # Thick studded belt ring
    belt_rings = [
        _superellipse_ring(0.0, 0.0, spine_z + 0.002, 0.098, 0.081, segs=28, p=2.2),
        _superellipse_ring(0.0, 0.0, spine_z + 0.030, 0.098, 0.081, segs=28, p=2.2),
        _superellipse_ring(0.0, 0.0, spine_z + 0.034, 0.088, 0.073, segs=28, p=2.2),
    ]
    _add_loft(bm_waist, belt_rings)
    # Ribbed accordion abdomen (4 rounded bellows)
    bellow_rings = []
    bz0 = spine_z + 0.034
    bz1 = chest_z + 0.008
    steps = 9
    for i in range(steps):
        t = i / (steps - 1)
        z = bz0 + (bz1 - bz0) * t
        rx = 0.086 if i % 2 == 1 else 0.074
        ry = 0.072 if i % 2 == 1 else 0.062
        bellow_rings.append(_superellipse_ring(0.0, 0.0, z, rx, ry, segs=24, p=2.1))
    _add_loft(bm_waist, bellow_rings)
    out.append(_finalize("Spine_WaistBellows", bm_waist, mats["joint"], coll, "spine", h, smooth=True))

    # Stud bolts ringing the waist belt perimeter
    bm_belt_studs = bmesh.new()
    for i in range(16):
        a = (2.0 * math.pi * i) / 16.0
        px = math.cos(a) * 0.097
        py = math.sin(a) * 0.080
        _add_rivet(
            bm_belt_studs,
            (px, py, spine_z + 0.016),
            (math.cos(a), math.sin(a), 0.0),
            radius=0.0040,
            height=0.0042,
            segs=8,
        )
    out.append(_finalize("Spine_BeltStuds", bm_belt_studs, mats["trim"], coll, "spine", h, smooth=False))

    # --- CHEST BARREL ARMOR ---
    bm_chest = bmesh.new()
    chest_levels = [
        # (z, rx, y_fc, y_fm, y_fs, y_bs, y_bm, y_bc)
        (chest_z, 0.106, 0.066, 0.068, 0.056, 0.062, 0.074, 0.066),
        (0.678, 0.118, 0.086, 0.085, 0.068, 0.076, 0.092, 0.080),
        (0.728, 0.132, 0.105, 0.100, 0.076, 0.082, 0.105, 0.092),
        (0.778, 0.138, 0.094, 0.090, 0.070, 0.076, 0.096, 0.084),
        (0.818, 0.132, 0.068, 0.068, 0.056, 0.062, 0.074, 0.066),
        (0.832, 0.122, 0.058, 0.058, 0.048, 0.052, 0.062, 0.056),
    ]
    _add_loft(bm_chest, [_chest_ring(*lvl) for lvl in chest_levels])
    out.append(_finalize("Chest_Hull", bm_chest, mats["primary"], coll, "chest", h, smooth=False))

    # Front pectoral bevel plate & back twin wing plates (raised subtly for crisp panel breaks)
    bm_plates = bmesh.new()
    _add_box(bm_plates, (0.0, -0.098, 0.752), 0.175, 0.012, 0.056, rot_euler=(-0.22, 0.0, 0.0), bevel=0.004)
    for sx in (-1.0, 1.0):
        _add_box(
            bm_plates,
            (sx * 0.054, 0.099, 0.752),
            0.094,
            0.012,
            0.068,
            rot_euler=(0.18, 0.0, sx * -0.10),
            bevel=0.004,
        )
    out.append(_finalize("Chest_Plates", bm_plates, mats["primary"], coll, "chest", h, smooth=False))

    # Recessed front throat grille (dark backing + 6 crisp vertical steel slats)
    bm_grille_bg = bmesh.new()
    _add_box(bm_grille_bg, (0.0, -0.068, 0.822), 0.072, 0.012, 0.022)
    out.append(_finalize("Chest_GrilleBack", bm_grille_bg, mats["accent"], coll, "chest", h, smooth=False))

    bm_grille = bmesh.new()
    for i in range(6):
        gx = -0.0275 + i * 0.011
        _add_box(bm_grille, (gx, -0.073, 0.822), 0.0055, 0.008, 0.022)
    # Upper deck hinge bolts flanking the collar cutout
    for gx in (-0.095, -0.070, -0.048, 0.048, 0.070, 0.095):
        _add_box(bm_grille, (gx, -0.052, 0.834), 0.011, 0.012, 0.006)
        _add_box(bm_grille, (gx, 0.052, 0.834), 0.011, 0.012, 0.006)
    out.append(_finalize("Chest_GrilleBars", bm_grille, mats["secondary"], coll, "chest", h, smooth=False))

    # Signature rows of chest & back panel rivets
    bm_rivets = bmesh.new()
    for i in range(9):
        t = i / 8.0
        rx = -0.088 + t * 0.176
        # Upper front pectoral seam
        _add_rivet(bm_rivets, (rx, -0.095, 0.785), (0.0, -0.96, 0.25), radius=0.0024, height=0.0022)
        # Lower front chevron seam
        z_chev = 0.715 - abs(rx) * 0.38
        _add_rivet(bm_rivets, (rx, -0.104 + abs(rx) * 0.14, z_chev), (0.0, -0.98, -0.20), radius=0.0024, height=0.0022)
        # Bottom belly lip rivets
        _add_rivet(bm_rivets, (rx * 0.90, -0.071 + abs(rx) * 0.12, 0.654), (0.0, -0.92, -0.35), radius=0.0022, height=0.0020)
        # Upper back shoulder-blade seam
        _add_rivet(bm_rivets, (rx, 0.098 - abs(rx) * 0.10, 0.786), (0.0, 0.96, 0.25), radius=0.0024, height=0.0022)
        # Lower back seam
        _add_rivet(bm_rivets, (rx, 0.098 - abs(rx) * 0.10, 0.706 + abs(rx) * 0.15), (0.0, 0.96, -0.22), radius=0.0024, height=0.0022)
    out.append(_finalize("Chest_Rivets", bm_rivets, mats["trim"], coll, "chest", h, smooth=True))


def _build_arms(spec: dict, mats: dict, coll: bpy.types.Collection, out: list) -> None:
    h = float(spec["height"])
    j = spec["joints"]

    for side, sx in (("L", 1.0), ("R", -1.0)):
        sr = (j["shoulder_root"][0] * sx, j["shoulder_root"][1], j["shoulder_root"][2])
        sh = (j["shoulder"][0] * sx, j["shoulder"][1], j["shoulder"][2])
        el = (j["elbow"][0] * sx, j["elbow"][1], j["elbow"][2])
        wr = (j["wrist"][0] * sx, j["wrist"][1], j["wrist"][2])

        # --- SHOULDER SOCKET & FLARED WINGED PAULDRON ---
        bm_sh_drum = bmesh.new()
        _add_cylinder_along(bm_sh_drum, sr, (sh[0] + sx * 0.016, sh[1], sh[2]), 0.036, 0.033, segs=22)
        _add_uvsphere(bm_sh_drum, sh, 0.030, 0.032, 0.030, u_segs=20, v_segs=12)
        out.append(_finalize(f"Shoulder_Drum.{side}", bm_sh_drum, mats["secondary"], coll, f"shoulder.{side}", h, smooth=True))

        # Flared sharp-edged Iron Giant pauldron wing cap
        bm_pauldron = bmesh.new()
        pauldron_rings = [
            # Inner vertical lip against torso shoulder
            [
                (sr[0] + sx * 0.004, -0.044, 0.728),
                (sr[0] + sx * 0.004, 0.044, 0.728),
                (sr[0] + sx * 0.004, 0.048, 0.830),
                (sr[0] + sx * 0.004, -0.048, 0.830),
            ],
            # Mid arched hood over shoulder drum
            [
                (sh[0], -0.040, 0.742),
                (sh[0], 0.040, 0.742),
                (sh[0], 0.044, 0.832),
                (sh[0], -0.044, 0.832),
            ],
            # Outer flared triangular wing tip
            [
                (sh[0] + sx * 0.037, -0.022, 0.768),
                (sh[0] + sx * 0.037, 0.022, 0.768),
                (sh[0] + sx * 0.041, 0.028, 0.828),
                (sh[0] + sx * 0.041, -0.028, 0.828),
            ],
        ]
        _add_loft(bm_pauldron, pauldron_rings)
        # Inner curved cowl ring framing shoulder drum on side profiles
        _add_cylinder_along(
            bm_pauldron,
            (sr[0] + sx * 0.006, 0.0, 0.768),
            (sr[0] + sx * 0.022, 0.0, 0.768),
            0.050,
            0.046,
            segs=24,
        )
        out.append(_finalize(f"Shoulder_Pauldron.{side}", bm_pauldron, mats["primary"], coll, f"shoulder.{side}", h, smooth=False))

        # --- UPPER ARM & EXPOSED DARK ELBOW SHAFT ---
        arm_vec = Vector(el) - Vector(sh)
        cuff_top = tuple(Vector(sh) + arm_vec * 0.78)
        cuff_bot = tuple(Vector(sh) + arm_vec * 0.82)

        bm_ua = bmesh.new()
        _add_cylinder_along(bm_ua, sh, cuff_top, 0.024, 0.020, segs=16)
        _add_cylinder_along(bm_ua, cuff_top, cuff_bot, 0.023, 0.022, segs=16)
        out.append(_finalize(f"UpperArm.{side}", bm_ua, mats["primary"], coll, f"upper_arm.{side}", h, smooth=True))

        bm_el = bmesh.new()
        _add_cylinder_along(bm_el, cuff_bot, el, 0.0145, 0.0145, segs=14)
        _add_uvsphere(bm_el, el, 0.0145, 0.0145, 0.0145, u_segs=14, v_segs=10)
        out.append(_finalize(f"UpperArm_ElbowRod.{side}", bm_el, mats["joint"], coll, f"upper_arm.{side}", h, smooth=True))

        # --- FOREARM CHUNKY FACETED TEARDROP GAUNTLET ---
        bm_fa = bmesh.new()
        fa_stations = [
            (0.00, 0.017, 0.017),
            (0.14, 0.025, 0.024),
            (0.56, 0.040, 0.038),
            (0.74, 0.044, 0.042),
            (0.95, 0.026, 0.025),
            (1.00, 0.022, 0.021),
        ]
        _add_loft_along(bm_fa, el, wr, fa_stations, segs=8, phase=0.0)
        out.append(_finalize(f"Forearm_Gauntlet.{side}", bm_fa, mats["primary"], coll, f"forearm.{side}", h, smooth=False))

        # --- HAND (PALM, 4 CURLED FINGERS FANNED ALONG Y, THUMB AT -Y) ---
        bm_wrist = bmesh.new()
        _add_uvsphere(bm_wrist, wr, 0.016, 0.016, 0.016, u_segs=14, v_segs=10)
        out.append(_finalize(f"Hand_WristBall.{side}", bm_wrist, mats["joint"], coll, f"hand.{side}", h, smooth=True))

        bm_hand = bmesh.new()
        palm_center = (wr[0] - sx * 0.003, wr[1], wr[2] - 0.025)
        _add_box(bm_hand, palm_center, 0.019, 0.034, 0.040, rot_euler=(0.0, sx * -0.10, 0.0), bevel=0.004)

        # Fingers aligned front-to-back along Y, curving gently inward toward X = 0
        finger_specs = [
            (-0.012, 0.056, 0.0056),  # Index (front)
            (-0.004, 0.062, 0.0058),  # Middle (reaches ~hand_tip_offset)
            (0.004, 0.058, 0.0055),   # Ring
            (0.012, 0.048, 0.0050),   # Pinky (back)
        ]
        for dy, flen, frad in finger_specs:
            p0 = Vector((wr[0] - sx * 0.004, wr[1] + dy, wr[2] - 0.044))
            p1 = p0 + Vector((-sx * 0.002, 0.0, -flen * 0.36))
            p2 = p1 + Vector((-sx * 0.006, 0.0, -flen * 0.34))
            p3 = p2 + Vector((-sx * 0.010, 0.0, -flen * 0.30))
            _add_cylinder_along(bm_hand, p0, p1, frad, frad * 0.92, segs=10)
            _add_cylinder_along(bm_hand, p1, p2, frad * 0.90, frad * 0.80, segs=10)
            _add_cylinder_along(bm_hand, p2, p3, frad * 0.78, frad * 0.65, segs=10)
            _add_uvsphere(bm_hand, p1, frad * 0.95, frad * 0.95, frad * 0.95, u_segs=10, v_segs=6)
            _add_uvsphere(bm_hand, p2, frad * 0.85, frad * 0.85, frad * 0.85, u_segs=10, v_segs=6)

        # Opposable thumb projecting forward toward -Y and inward
        t0 = Vector((wr[0] - sx * 0.006, wr[1] - 0.015, wr[2] - 0.022))
        t1 = t0 + Vector((-sx * 0.011, -0.013, -0.018))
        t2 = t1 + Vector((-sx * 0.010, -0.009, -0.019))
        _add_cylinder_along(bm_hand, t0, t1, 0.0065, 0.0058, segs=10)
        _add_cylinder_along(bm_hand, t1, t2, 0.0056, 0.0046, segs=10)
        _add_uvsphere(bm_hand, t1, 0.0060, 0.0060, 0.0060, u_segs=10, v_segs=6)

        out.append(_finalize(f"Hand_Fingers.{side}", bm_hand, mats["primary"], coll, f"hand.{side}", h, smooth=True))


def _shin_ring(cx: float, cy: float, z: float, rx: float, ry: float) -> list[tuple[float, float, float]]:
    # Flat-fronted beveled octagon matching panel 1/2/3/4 shin planes
    return [
        (cx + 0.36 * rx, cy - ry, z),
        (cx + rx, cy - 0.34 * ry, z),
        (cx + rx, cy + 0.34 * ry, z),
        (cx + 0.42 * rx, cy + ry, z),
        (cx - 0.42 * rx, cy + ry, z),
        (cx - rx, cy + 0.34 * ry, z),
        (cx - rx, cy - 0.34 * ry, z),
        (cx - 0.36 * rx, cy - ry, z),
    ]


def _build_legs(spec: dict, mats: dict, coll: bpy.types.Collection, out: list) -> None:
    h = float(spec["height"])
    j = spec["joints"]

    for side, sx in (("L", 1.0), ("R", -1.0)):
        hip = (j["hip"][0] * sx, j["hip"][1], j["hip"][2])
        knee = (j["knee"][0] * sx, j["knee"][1], j["knee"][2])
        ankle = (j["ankle"][0] * sx, j["ankle"][1], j["ankle"][2])
        toe = (j["toe"][0] * sx, j["toe"][1], j["toe"][2])

        # --- THIGH (upper steel collar + slender dark lower shaft) ---
        mid_thigh_z = knee[2] + (hip[2] - knee[2]) * 0.52
        bm_th_up = bmesh.new()
        _add_cylinder_along(bm_th_up, hip, (hip[0], knee[1], mid_thigh_z), 0.020, 0.019, segs=16)
        _add_cylinder_along(
            bm_th_up,
            (hip[0], knee[1], mid_thigh_z + 0.008),
            (hip[0], knee[1], mid_thigh_z - 0.006),
            0.023,
            0.022,
            segs=16,
        )
        out.append(_finalize(f"Thigh_UpperSleeve.{side}", bm_th_up, mats["primary"], coll, f"thigh.{side}", h, smooth=True))

        bm_th_rod = bmesh.new()
        _add_cylinder_along(bm_th_rod, (hip[0], knee[1], mid_thigh_z), knee, 0.0145, 0.0145, segs=14)
        # Knee hinge axle pin
        _add_cylinder_along(
            bm_th_rod,
            (knee[0] - 0.022, knee[1], knee[2]),
            (knee[0] + 0.022, knee[1], knee[2]),
            0.017,
            0.017,
            segs=16,
        )
        out.append(_finalize(f"Thigh_LowerRod.{side}", bm_th_rod, mats["joint"], coll, f"thigh.{side}", h, smooth=True))

        # --- SHIN (iconic flared bowling-pin faceted armor) ---
        bm_shin = bmesh.new()
        shin_levels = [
            (ankle[2] + 0.026, ankle[1] + 0.004, 0.026, 0.028),
            (0.145, ankle[1] + 0.005, 0.031, 0.034),
            (0.242, ankle[1] + 0.005, 0.041, 0.048),  # iconic lower-mid flare
            (0.285, ankle[1] + 0.004, 0.038, 0.044),
            (0.326, knee[1] + 0.002, 0.026, 0.030),
            (knee[2] + 0.012, knee[1] - 0.002, 0.017, 0.020),
        ]
        _add_loft(bm_shin, [_shin_ring(ankle[0], cy, z, rx, ry) for z, cy, rx, ry in shin_levels])

        # Vertical ankle yoke struts clamping onto ankle drum
        for ox in (-0.019, 0.019):
            _add_box(bm_shin, (ankle[0] + ox, ankle[1], ankle[2] + 0.024), 0.012, 0.036, 0.048, bevel=0.003)
        out.append(_finalize(f"Shin_Armor.{side}", bm_shin, mats["primary"], coll, f"shin.{side}", h, smooth=False))

        # Recessed vertical ankle slot details (front & back of lower shin)
        bm_shin_slot = bmesh.new()
        _add_box(bm_shin_slot, (ankle[0], ankle[1] - 0.028, 0.118), 0.011, 0.006, 0.044)
        _add_box(bm_shin_slot, (ankle[0], ankle[1] + 0.030, 0.118), 0.011, 0.006, 0.044)
        _add_box(
            bm_shin_slot,
            (ankle[0], ankle[1] + 0.036, 0.118),
            0.011,
            0.006,
            0.044,
            rot_euler=(-0.09, 0.0, 0.0),
        )
        out.append(_finalize(f"Shin_AnkleSlots.{side}", bm_shin_slot, mats["accent"], coll, f"shin.{side}", h, smooth=False))

        # --- FOOT / HEEL & ANKLE HINGE DRUM ---
        bm_ankle = bmesh.new()
        _add_cylinder_along(
            bm_ankle,
            (ankle[0] - 0.029, ankle[1], ankle[2]),
            (ankle[0] + 0.029, ankle[1], ankle[2]),
            0.021,
            0.021,
            segs=20,
        )
        out.append(_finalize(f"Foot_AnkleDrum.{side}", bm_ankle, mats["secondary"], coll, f"foot.{side}", h, smooth=True))

        bm_foot = bmesh.new()
        # Solid rear heel block above sole tread
        _add_box(bm_foot, (ankle[0], ankle[1] + 0.012, 0.031), 0.072, 0.088, 0.038, bevel=0.005)
        # Side ankle circular cheek guards
        for ox in (-0.033, 0.033):
            _add_cylinder_along(
                bm_foot,
                (ankle[0] + ox - 0.004, ankle[1], ankle[2]),
                (ankle[0] + ox + 0.004, ankle[1], ankle[2]),
                0.018,
                0.018,
                segs=18,
            )
        # Flat rear sole plate down to tread top (Z = 0.008)
        _add_box(bm_foot, (ankle[0], ankle[1] + 0.012, 0.015), 0.078, 0.092, 0.014, bevel=0.002)
        out.append(_finalize(f"Foot_HeelBlock.{side}", bm_foot, mats["primary"], coll, f"foot.{side}", h, smooth=False))

        # Rear sole treads strictly grounded at Z = 0.000
        bm_foot_tread = bmesh.new()
        for ty in (0.046, 0.024, 0.002):
            _add_box(bm_foot_tread, (ankle[0], ty, 0.004), 0.076, 0.016, 0.008)
        out.append(_finalize(f"Foot_Treads.{side}", bm_foot_tread, mats["joint"], coll, f"foot.{side}", h, smooth=False))

        # --- TOE BOX (sloped front boot armor + grounded treads) ---
        bm_toe = bmesh.new()
        toe_rings = [
            # Rear of toe box overlapping heel block
            [
                (ankle[0] - 0.039, -0.020, 0.008),
                (ankle[0] + 0.039, -0.020, 0.008),
                (ankle[0] + 0.036, -0.020, 0.048),
                (ankle[0] - 0.036, -0.020, 0.048),
            ],
            # Mid-foot arch break
            [
                (ankle[0] - 0.038, -0.072, 0.008),
                (ankle[0] + 0.038, -0.072, 0.008),
                (ankle[0] + 0.034, -0.072, 0.038),
                (ankle[0] - 0.034, -0.072, 0.038),
            ],
            # Rounded armored toe bumper
            [
                (toe[0] - 0.033, toe[1] - 0.008, 0.008),
                (toe[0] + 0.033, toe[1] - 0.008, 0.008),
                (toe[0] + 0.028, toe[1] - 0.004, 0.024),
                (toe[0] - 0.028, toe[1] - 0.004, 0.024),
            ],
        ]
        _add_loft(bm_toe, toe_rings)
        out.append(_finalize(f"Toe_BootCap.{side}", bm_toe, mats["primary"], coll, f"toe.{side}", h, smooth=False))

        bm_toe_tread = bmesh.new()
        for ty in (-0.028, -0.052, -0.076, -0.100):
            _add_box(bm_toe_tread, (toe[0], ty, 0.004), 0.072, 0.017, 0.008)
        out.append(_finalize(f"Toe_Treads.{side}", bm_toe_tread, mats["joint"], coll, f"toe.{side}", h, smooth=False))

        # Subtle toe side rivet studs
        bm_toe_rivets = bmesh.new()
        for ry in (-0.045, -0.068):
            for ox in (-1.0, 1.0):
                _add_rivet(bm_toe_rivets, (ankle[0] + ox * 0.037, ry, 0.021), (ox, 0.0, 0.0), radius=0.0020, height=0.0018)
        out.append(_finalize(f"Toe_Rivets.{side}", bm_toe_rivets, mats["trim"], coll, f"toe.{side}", h, smooth=True))


# ---------------------------------------------------------------------------
# Pipeline Entry Point
# ---------------------------------------------------------------------------

def build(spec: dict, coll: bpy.types.Collection | None = None) -> list[bpy.types.Object]:
    """Build all Iron Giant mesh parts into `coll` and return the created objects."""
    if coll is None:
        coll = bpy.context.scene.collection

    mats = _build_palette_materials(spec)
    created: list[bpy.types.Object] = []

    _build_torso(spec, mats, coll, created)
    _build_head_and_neck(spec, mats, coll, created)
    _build_arms(spec, mats, coll, created)
    _build_legs(spec, mats, coll, created)

    return created


if __name__ == "__main__":
    spec_path = Path(__file__).with_name("spec.json")
    if spec_path.exists():
        loaded_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        build(loaded_spec, bpy.context.scene.collection)