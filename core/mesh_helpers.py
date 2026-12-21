"""
Shared bmesh geometry, material, and bone-tagging helpers (Blender 4.5+ / 5.x).
"""

import math
import bpy
import bmesh
from mathutils import Vector


def side_vec(xyz: list[float] | tuple[float, float, float], sign: float, scale: float) -> Vector:
    """Mirror a normalized [x, y, z] coordinate by sign (+1.0 for .L, -1.0 for .R)."""
    return Vector((sign * xyz[0] * scale, xyz[1] * scale, xyz[2] * scale))


def _set_input(node, name: str, value) -> None:
    if name in node.inputs:
        node.inputs[name].default_value = value


def make_material(
    name: str,
    color: tuple[float, float, float],
    roughness: float = 0.4,
    metallic: float = 0.0,
    coat: float = 0.0,
    coat_roughness: float = 0.12,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    _set_input(bsdf, "Base Color", (*color, 1.0))
    _set_input(bsdf, "Roughness", roughness)
    _set_input(bsdf, "Metallic", metallic)
    _set_input(bsdf, "Coat Weight", coat)
    _set_input(bsdf, "Coat Roughness", coat_roughness)
    if emission_color is not None and emission_strength > 0.0:
        _set_input(bsdf, "Emission Color", (*emission_color, 1.0))
        _set_input(bsdf, "Emission Strength", emission_strength)
    return mat


def tag_bone(
    obj: bpy.types.Object,
    bone_name: str,
    reserved_bone_names: set[str] | None = None,
) -> bpy.types.Object:
    """
    Tag a mesh with its target bone name via obj['bone'] and guard against
    mesh/bone name collisions that break Unity's Humanoid Avatar builder.
    """
    if reserved_bone_names:
        reserved_lower = {b.lower() for b in reserved_bone_names}
        if obj.name.lower() in reserved_lower:
            old_name = obj.name
            obj.name = f"{old_name}_mesh"
            print(f"[TAG] Renamed colliding mesh '{old_name}' -> '{obj.name}'")
    obj["bone"] = bone_name
    return obj


def finish_mesh_obj(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material | None,
    coll: bpy.types.Collection,
    smooth: bool = True,
    subsurf: int = 0,
    solidify: float = 0.0,
    solidify_offset: float = 1.0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    if mat is not None:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    coll.objects.link(obj)

    if solidify > 0.0:
        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = solidify
        sol.offset = solidify_offset

    if subsurf > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = subsurf
        sub.render_levels = max(subsurf, 2)

    return obj


def super_xy(theta: float, rx: float, ry: float, p: float) -> tuple[float, float]:
    """Superellipse point where theta=0 faces -Y (Blender front view)."""
    sx = math.sin(theta)
    cy = -math.cos(theta)
    exp = 2.0 / p
    return (
        math.copysign(abs(sx) ** exp, sx) * rx,
        math.copysign(abs(cy) ** exp, cy) * ry,
    )


def create_super_loft(
    name: str,
    sections: list[tuple[float, float, float, float, float, float]],
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    segments: int = 32,
    cap_ends: bool = True,
    subsurf: int = 1,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """
    Build a smooth loft from horizontal cross-section tuples:
    (cx, cy, cz, rx, ry, p), where p=2.0 is an ellipse and p=3.0-5.0 is a rounded box.
    """
    bm = bmesh.new()
    rings = []
    for cx, cy, cz, rx, ry, p in sections:
        ring = []
        for i in range(segments):
            theta = (2.0 * math.pi * i) / segments
            x, y = super_xy(theta, rx, ry, p)
            ring.append(bm.verts.new((cx + x, cy + y, cz)))
        rings.append(ring)

    for r0, r1 in zip(rings, rings[1:]):
        for i in range(segments):
            j = (i + 1) % segments
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))

    if cap_ends:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    return finish_mesh_obj(
        name, bm, mat, coll, smooth=True, subsurf=subsurf, location=location, rotation=rotation
    )


def create_limb_segment(
    name: str,
    p_start: Vector,
    p_end: Vector,
    profile: list[tuple[float, float, float, float]],
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    segments: int = 24,
    subsurf: int = 1,
) -> bpy.types.Object:
    """
    Create a tapered armor segment aligned between p_start and p_end.
    profile entries: (t in 0..1, rx, ry, p_shape).
    """
    delta = p_end - p_start
    length = delta.length
    mid = (p_start + p_end) * 0.5
    rot = delta.to_track_quat("Z", "Y").to_euler()
    sections = [(0.0, 0.0, (t - 0.5) * length, rx, ry, p) for t, rx, ry, p in profile]
    return create_super_loft(
        name,
        sections,
        mat,
        coll,
        segments=segments,
        cap_ends=True,
        subsurf=subsurf,
        location=tuple(mid),
        rotation=tuple(rot),
    )


def create_sphere(
    name: str,
    center: Vector,
    radii: tuple[float, float, float],
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    u_seg: int = 28,
    v_seg: int = 18,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subsurf: int = 1,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=1.0)
    rx, ry, rz = radii
    for v in bm.verts:
        v.co.x *= rx
        v.co.y *= ry
        v.co.z *= rz
    return finish_mesh_obj(
        name, bm, mat, coll, smooth=True, subsurf=subsurf, location=tuple(center), rotation=rotation
    )


def create_cylinder(
    name: str,
    center: Vector,
    radius: float,
    depth: float,
    axis_vec: Vector,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
    segments: int = 24,
    bevel_end: bool = True,
) -> bpy.types.Object:
    rot = axis_vec.normalized().to_track_quat("Z", "Y").to_euler()
    hh = depth * 0.5
    if bevel_end:
        e = min(depth * 0.12, radius * 0.25)
        r_in = radius * 0.88
        sections = [
            (0.0, 0.0, -hh, r_in, r_in, 2.0),
            (0.0, 0.0, -hh + e, radius, radius, 2.0),
            (0.0, 0.0, hh - e, radius, radius, 2.0),
            (0.0, 0.0, hh, r_in, r_in, 2.0),
        ]
    else:
        sections = [
            (0.0, 0.0, -hh, radius, radius, 2.0),
            (0.0, 0.0, hh, radius, radius, 2.0),
        ]
    return create_super_loft(
        name,
        sections,
        mat,
        coll,
        segments=segments,
        cap_ends=True,
        subsurf=1,
        location=tuple(center),
        rotation=tuple(rot),
    )


def create_curved_strap(
    name: str,
    points: list[Vector],
    half_width: float,
    half_thick: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
) -> bpy.types.Object:
    bm = bmesh.new()
    rings = []
    side_axis = Vector((1.0, 0.0, 0.0))
    for i, pt in enumerate(points):
        if i == 0:
            tan = (points[1] - points[0]).normalized()
        elif i == len(points) - 1:
            tan = (points[-1] - points[-2]).normalized()
        else:
            tan = (points[i + 1] - points[i - 1]).normalized()
        normal = tan.cross(side_axis).normalized()
        rings.append([
            bm.verts.new(pt - side_axis * half_width - normal * half_thick),
            bm.verts.new(pt + side_axis * half_width - normal * half_thick),
            bm.verts.new(pt + side_axis * half_width + normal * half_thick),
            bm.verts.new(pt - side_axis * half_width + normal * half_thick),
        ])

    for r0, r1 in zip(rings, rings[1:]):
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    return finish_mesh_obj(name, bm, mat, coll, smooth=True, subsurf=1)