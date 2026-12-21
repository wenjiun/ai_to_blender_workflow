"""
Procedural skeleton warrior builder for Blender 4.5.1 LTS / 5.x.
Self-contained bmesh geometry generator (no bpy.ops mode switches,
no removed 3.x/4.0 APIs, all data-block names kept under 63 bytes).

World rules:
  - Z-up, centered on X=0, Y=0, flat sabaton soles strictly on Z=0.0
  - Faces -Y (front); +Y is back
  - +X is character's LEFT (.L); -X is character's RIGHT (.R)
  - Helmet dome crown crest hits Z = height (1.000 normalized)
  - Curved ivory horns extend naturally to Z ~ 1.083 normalized (head bone)

Angle convention used by all shell loops:
  theta =  0       -> +X (Left)
  theta = +pi / 2  -> +Y (Back)
  theta =  pi      -> -X (Right)
  theta = -pi / 2  -> -Y (Front)
"""

import math
import bpy
import bmesh
from mathutils import Vector, Matrix

# Remap these strings if core/rig_humanoid.py uses different bone identifiers.
BONE_MAP = {
    "hips": "hips",
    "spine": "spine",
    "chest": "chest",
    "neck": "neck",
    "head": "head",
    "shoulder.L": "shoulder.L",
    "shoulder.R": "shoulder.R",
    "upper_arm.L": "upper_arm.L",
    "upper_arm.R": "upper_arm.R",
    "lower_arm.L": "forearm.L",
    "lower_arm.R": "forearm.R",
    "hand.L": "hand.L",
    "hand.R": "hand.R",
    "upper_leg.L": "thigh.L",
    "upper_leg.R": "thigh.R",
    "lower_leg.L": "shin.L",
    "lower_leg.R": "shin.R",
    "foot.L": "foot.L",
    "foot.R": "foot.R",
}


# ---------------------------------------------------------------------------
# Shader / Material Builders (Blender 4.5 LTS & 5.x safe)
# ---------------------------------------------------------------------------

def _mix_rgba(nodes, links, fac_out, col_a, col_b):
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    rgba_in = [s for s in mix.inputs if s.type == "RGBA"]
    rgba_out = [s for s in mix.outputs if s.type == "RGBA"][0]
    links.new(fac_out, mix.inputs[0])
    rgba_in[0].default_value = (*col_a, 1.0)
    rgba_in[1].default_value = (*col_b, 1.0)
    return rgba_out


def _reset_material(name):
    short_name = name[:60]
    mat = bpy.data.materials.get(short_name) or bpy.data.materials.new(short_name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt.nodes, nt.links, bsdf


def _set_input(node, name, val):
    if name in node.inputs:
        node.inputs[name].default_value = val


def _build_materials(prefix, pal):
    mats = {}

    # 1. Weathered dark-iron armor with procedural rust patches & micro-bump
    m, nodes, links, bsdf = _reset_material(f"{prefix}_Armor")
    tex_coord = nodes.new("ShaderNodeTexCoord")

    noise_rust = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_rust, "Scale", 14.0)
    _set_input(noise_rust, "Detail", 7.0)
    _set_input(noise_rust, "Roughness", 0.65)
    links.new(tex_coord.outputs["Object"], noise_rust.inputs["Vector"])

    ramp_rust = nodes.new("ShaderNodeValToRGB")
    ramp_rust.color_ramp.elements[0].position = 0.56
    ramp_rust.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_rust.color_ramp.elements[1].position = 0.72
    ramp_rust.color_ramp.elements[1].color = (0.85, 0.85, 0.85, 1.0)
    links.new(noise_rust.outputs["Fac"], ramp_rust.inputs["Fac"])

    rust_col = (0.205, 0.072, 0.025)
    col_out = _mix_rgba(nodes, links, ramp_rust.outputs["Color"], pal["primary"], rust_col)
    links.new(col_out, bsdf.inputs["Base Color"])

    map_metal = nodes.new("ShaderNodeMapRange")
    map_metal.inputs["From Min"].default_value = 0.0
    map_metal.inputs["From Max"].default_value = 1.0
    map_metal.inputs["To Min"].default_value = 0.84
    map_metal.inputs["To Max"].default_value = 0.18
    links.new(ramp_rust.outputs["Color"], map_metal.inputs["Value"])
    links.new(map_metal.outputs["Result"], bsdf.inputs["Metallic"])

    map_rough = nodes.new("ShaderNodeMapRange")
    map_rough.inputs["From Min"].default_value = 0.0
    map_rough.inputs["From Max"].default_value = 1.0
    map_rough.inputs["To Min"].default_value = 0.42
    map_rough.inputs["To Max"].default_value = 0.84
    links.new(ramp_rust.outputs["Color"], map_rough.inputs["Value"])
    links.new(map_rough.outputs["Result"], bsdf.inputs["Roughness"])

    noise_pit = nodes.new("ShaderNodeTexNoise")
    _set_input(noise_pit, "Scale", 42.0)
    _set_input(noise_pit, "Detail", 5.0)
    links.new(tex_coord.outputs["Object"], noise_pit.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    _set_input(bump, "Strength", 0.16)
    _set_input(bump, "Distance", 0.002)
    links.new(noise_pit.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["primary"] = m

    # 2. Aged ivory bone
    m, nodes, links, bsdf = _reset_material(f"{prefix}_Bone")
    tc = nodes.new("ShaderNodeTexCoord")
    nb = nodes.new("ShaderNodeTexNoise")
    _set_input(nb, "Scale", 18.0)
    _set_input(nb, "Detail", 6.0)
    links.new(tc.outputs["Object"], nb.inputs["Vector"])
    rb = nodes.new("ShaderNodeValToRGB")
    rb.color_ramp.elements[0].position = 0.25
    rb.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    rb.color_ramp.elements[1].position = 0.78
    rb.color_ramp.elements[1].color = (0.38, 0.38, 0.38, 1.0)
    links.new(nb.outputs["Fac"], rb.inputs["Fac"])
    col_b = _mix_rgba(nodes, links, rb.outputs["Color"], pal["secondary"], pal["joint"])
    links.new(col_b, bsdf.inputs["Base Color"])
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.62)
    _set_input(bsdf, "Subsurface Weight", 0.06)
    bump_b = nodes.new("ShaderNodeBump")
    _set_input(bump_b, "Strength", 0.09)
    _set_input(bump_b, "Distance", 0.0015)
    links.new(nb.outputs["Fac"], bump_b.inputs["Height"])
    links.new(bump_b.outputs["Normal"], bsdf.inputs["Normal"])
    mats["secondary"] = m

    # 3. Shaded joint / dark recessed under-plate
    m, nodes, links, bsdf = _reset_material(f"{prefix}_Joint")
    _set_input(bsdf, "Base Color", (*pal["joint"], 1.0))
    _set_input(bsdf, "Metallic", 0.22)
    _set_input(bsdf, "Roughness", 0.72)
    mats["joint"] = m

    # 4. Dark riveted iron trim / rust-tinted borders
    m, nodes, links, bsdf = _reset_material(f"{prefix}_Trim")
    _set_input(bsdf, "Base Color", (*pal["trim"], 1.0))
    _set_input(bsdf, "Metallic", 0.85)
    _set_input(bsdf, "Roughness", 0.40)
    mats["trim"] = m

    # 5. Matte brown leather belt & straps
    m, nodes, links, bsdf = _reset_material(f"{prefix}_Leather")
    tc = nodes.new("ShaderNodeTexCoord")
    nl = nodes.new("ShaderNodeTexNoise")
    _set_input(nl, "Scale", 55.0)
    _set_input(nl, "Detail", 6.0)
    links.new(tc.outputs["Object"], nl.inputs["Vector"])
    _set_input(bsdf, "Base Color", (*pal["accent"], 1.0))
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.78)
    _set_input(bsdf, "Specular IOR Level", 0.25)
    bump_l = nodes.new("ShaderNodeBump")
    _set_input(bump_l, "Strength", 0.14)
    _set_input(bump_l, "Distance", 0.001)
    links.new(nl.outputs["Fac"], bump_l.inputs["Height"])
    links.new(bump_l.outputs["Normal"], bsdf.inputs["Normal"])
    mats["accent"] = m

    # 6. Near-black hollow eye sockets & nasal cavity
    m, nodes, links, bsdf = _reset_material(f"{prefix}_Visor")
    _set_input(bsdf, "Base Color", (*pal["visor"], 1.0))
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.96)
    _set_input(bsdf, "Specular IOR Level", 0.04)
    mats["visor"] = m

    # 7. Bright cyan emissive eyes
    m, nodes, links, bsdf = _reset_material(f"{prefix}_EyeGlow")
    _set_input(bsdf, "Base Color", (*pal["eye_glow"], 1.0))
    _set_input(bsdf, "Roughness", 0.15)
    _set_input(bsdf, "Emission Color", (*pal["eye_glow"], 1.0))
    _set_input(bsdf, "Emission Strength", 7.5)
    mats["eye_glow"] = m

    return mats


# ---------------------------------------------------------------------------
# Pure bmesh Geometry Helpers
# ---------------------------------------------------------------------------

def _commit_obj(name, bm, mat, bone, coll, smooth=True, clamp_floor=False):
    if clamp_floor:
        for v in bm.verts:
            if v.co.z < 0.0:
                v.co.z = 0.0
    if len(bm.faces) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    short = name[:60]
    mesh = bpy.data.meshes.new(short)
    bm.to_mesh(mesh)
    bm.free()
    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(short, mesh)
    obj.data.materials.append(mat)
    obj["bone"] = BONE_MAP.get(bone, bone)
    coll.objects.link(obj)
    return obj


def _transport_frames(points, ref_normal=None):
    n = len(points)
    tangents = []
    for i in range(n):
        if i == 0:
            t = points[1] - points[0]
        elif i == n - 1:
            t = points[-1] - points[-2]
        else:
            t = points[i + 1] - points[i - 1]
        tangents.append(t.normalized() if t.length > 1e-8 else Vector((0.0, 0.0, 1.0)))

    t0 = tangents[0]
    if ref_normal is not None:
        nr = ref_normal - t0 * ref_normal.dot(t0)
        n0 = nr.normalized() if nr.length > 1e-6 else Vector((1.0, 0.0, 0.0))
    else:
        up = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.88 else Vector((1.0, 0.0, 0.0))
        n0 = t0.cross(up).normalized()

    frames = []
    prev_t = t0
    prev_n = n0
    for i, t in enumerate(tangents):
        if i > 0:
            q = prev_t.rotation_difference(t)
            curr_n = q @ prev_n
            curr_n = curr_n - t * curr_n.dot(t)
            curr_n = curr_n.normalized() if curr_n.length > 1e-8 else prev_n
        else:
            curr_n = prev_n
        curr_b = t.cross(curr_n).normalized()
        frames.append((t, curr_n, curr_b))
        prev_t = t
        prev_n = curr_n
    return frames


def _sweep_tube(bm, points, radii, segs=12, cap_start=True, cap_end=True, ref_normal=None):
    """Sweep circular (r) or elliptical ((rx, ry)) cross-section along points."""
    frames = _transport_frames(points, ref_normal=ref_normal)
    rings = []
    for p, r, (_t, n_vec, b_vec) in zip(points, radii, frames):
        if isinstance(r, (tuple, list)):
            rx, ry = r[0], r[1]
        else:
            rx = ry = float(r)
        ring = []
        for j in range(segs):
            ang = 2.0 * math.pi * j / segs
            offset = n_vec * (math.cos(ang) * rx) + b_vec * (math.sin(ang) * ry)
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(segs):
            j1 = (j + 1) % segs
            bm.faces.new((r0[j], r0[j1], r1[j1], r1[j]))

    if cap_start and len(rings[0]) >= 3:
        bm.faces.new(list(reversed(rings[0])))
    if cap_end and len(rings[-1]) >= 3:
        bm.faces.new(rings[-1])
    return rings


def _grid_normals(pts, closed_u=False):
    nv = len(pts)
    nu = len(pts[0])
    norms = []
    for iv in range(nv):
        row = []
        iv_p = max(0, iv - 1)
        iv_n = min(nv - 1, iv + 1)
        for iu in range(nu):
            if closed_u:
                iu_p = (iu - 1) % nu
                iu_n = (iu + 1) % nu
            else:
                iu_p = max(0, iu - 1)
                iu_n = min(nu - 1, iu + 1)
            du = pts[iv][iu_n] - pts[iv][iu_p]
            dv = pts[iv_n][iu] - pts[iv_p][iu]
            cr = du.cross(dv)
            if cr.length < 1e-9:
                cr = Vector((0.0, 0.0, 1.0))
            else:
                cr.normalize()
            row.append(cr)
        norms.append(row)
    return norms


def _loft_shell(bm, pts, closed_u=False, thickness=0.0, cap_top=False, cap_bottom=False, flip_thick=False):
    """Build smooth curved shell from 2D grid pts[iv][iu], optionally thickened."""
    nv = len(pts)
    nu = len(pts[0])
    outer = [[bm.verts.new(p) for p in row] for row in pts]
    u_lim = nu if closed_u else nu - 1

    for iv in range(nv - 1):
        for iu in range(u_lim):
            iu1 = (iu + 1) % nu
            bm.faces.new((outer[iv][iu], outer[iv][iu1], outer[iv + 1][iu1], outer[iv + 1][iu]))

    if thickness <= 0.0:
        if cap_bottom and closed_u:
            bm.faces.new(list(reversed(outer[0])))
        if cap_top and closed_u:
            bm.faces.new(outer[-1])
        return outer, None

    norms = _grid_normals(pts, closed_u=closed_u)
    sign = 1.0 if flip_thick else -1.0
    inner = [
        [bm.verts.new(pts[iv][iu] + norms[iv][iu] * (sign * thickness)) for iu in range(nu)]
        for iv in range(nv)
    ]

    for iv in range(nv - 1):
        for iu in range(u_lim):
            iu1 = (iu + 1) % nu
            bm.faces.new((inner[iv][iu], inner[iv + 1][iu], inner[iv + 1][iu1], inner[iv][iu1]))

    # Stitch bottom (iv=0) and top (iv=nv-1) rims
    if cap_bottom and closed_u:
        bm.faces.new(list(reversed(outer[0])))
        bm.faces.new(inner[0])
    else:
        for iu in range(u_lim):
            iu1 = (iu + 1) % nu
            bm.faces.new((outer[0][iu], inner[0][iu], inner[0][iu1], outer[0][iu1]))

    if cap_top and closed_u:
        bm.faces.new(outer[-1])
        bm.faces.new(list(reversed(inner[-1])))
    else:
        for iu in range(u_lim):
            iu1 = (iu + 1) % nu
            bm.faces.new((outer[-1][iu], outer[-1][iu1], inner[-1][iu1], inner[-1][iu]))

    # Stitch side borders (iu=0, iu=nu-1) if open shell
    if not closed_u:
        for iv in range(nv - 1):
            bm.faces.new((outer[iv][0], outer[iv + 1][0], inner[iv + 1][0], inner[iv][0]))
            bm.faces.new((outer[iv][-1], inner[iv][-1], inner[iv + 1][-1], outer[iv + 1][-1]))

    return outer, inner


def _add_ellipsoid(bm, center, rx, ry, rz, rot_mat=None, segs=12):
    m = Matrix.Translation(center)
    if rot_mat is not None:
        m = m @ rot_mat.to_4x4()
    m = m @ Matrix.Diagonal((rx, ry, rz, 1.0))
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0, matrix=m)


def _add_sphere(bm, center, radius, sub=1):
    m = Matrix.Translation(center)
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=radius, matrix=m)


def _add_rivet(bm, pos, normal, radius, height):
    n = normal.normalized()
    up = Vector((0.0, 0.0, 1.0))
    q = up.rotation_difference(n)
    m = Matrix.Translation(pos) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((radius, radius, height, 1.0))
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0, matrix=m)


def _add_oriented_box(bm, center, x_ax, y_ax, z_ax, sx, sy, sz):
    rot = Matrix((
        (x_ax.x, y_ax.x, z_ax.x, 0.0),
        (x_ax.y, y_ax.y, z_ax.y, 0.0),
        (x_ax.z, y_ax.z, z_ax.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    m = Matrix.Translation(center) @ rot @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=m)


def _add_bone_segment(bm, p0, p1, r_shaft, r_prox=None, r_dist=None, segs=12,
                      bow_vec=None, prox_lobes=None, dist_lobes=None):
    """Realistic waisted bone cylinder with flared epiphyses and optional double condyles."""
    if r_prox is None:
        r_prox = r_shaft * 1.48
    if r_dist is None:
        r_dist = r_shaft * 1.42
    pts = []
    radii = []
    steps = 9
    for i in range(steps):
        t = i / (steps - 1)
        p = p0.lerp(p1, t)
        if bow_vec is not None:
            p = p + bow_vec * math.sin(math.pi * t)
        if t < 0.22:
            f = 1.0 - t / 0.22
            r = r_shaft + (r_prox - r_shaft) * (f ** 1.7)
        elif t > 0.78:
            f = (t - 0.78) / 0.22
            r = r_shaft + (r_dist - r_shaft) * (f ** 1.7)
        else:
            r = r_shaft * (0.94 + 0.06 * abs(t - 0.5) * 2.0)
        pts.append(p)
        radii.append(r)
    _sweep_tube(bm, pts, radii, segs=segs, cap_start=True, cap_end=True)

    if prox_lobes is not None:
        axis, sep, lr = prox_lobes
        _add_sphere(bm, p0 - axis * sep, lr, sub=2)
        _add_sphere(bm, p0 + axis * sep, lr, sub=2)
    if dist_lobes is not None:
        axis, sep, lr = dist_lobes
        _add_sphere(bm, p1 - axis * sep, lr, sub=2)
        _add_sphere(bm, p1 + axis * sep, lr, sub=2)


def _add_vertebra(bm, center, r_body, h_body, spine_len, trans_len, H):
    # Spool-shaped centrum body
    pts = [
        center + Vector((0.0, 0.0, -h_body * 0.5)),
        center,
        center + Vector((0.0, 0.0, h_body * 0.5)),
    ]
    rads = [(r_body * 1.08, r_body * 0.88), (r_body * 0.86, r_body * 0.76), (r_body * 1.08, r_body * 0.88)]
    _sweep_tube(bm, pts, rads, segs=10, cap_start=True, cap_end=True)

    # Rear (+Y) spinous process fin
    if spine_len > 0.0:
        sp_pts = [
            center + Vector((0.0, r_body * 0.65, 0.0)),
            center + Vector((0.0, r_body * 0.65 + spine_len, -h_body * 0.28)),
        ]
        _sweep_tube(bm, sp_pts, [(0.004 * H, 0.006 * H), (0.0028 * H, 0.0042 * H)], segs=6)

    # Left & right transverse processes
    if trans_len > 0.0:
        for s in (-1.0, 1.0):
            tp_pts = [
                center + Vector((s * r_body * 0.72, r_body * 0.28, 0.0)),
                center + Vector((s * (r_body * 0.72 + trans_len), r_body * 0.52, -h_body * 0.1)),
            ]
            _sweep_tube(bm, tp_pts, [0.0038 * H, 0.0025 * H], segs=6)


# ---------------------------------------------------------------------------
# Anatomical Part Builders
# ---------------------------------------------------------------------------

def _build_head_and_helmet(H, mats, coll):
    objs = []

    # 1. Skull (aged ivory)
    bm_bone = bmesh.new()
    # Cranium tucked inside helmet
    _add_ellipsoid(bm_bone, Vector((0.0, 0.009 * H, 0.922 * H)), 0.048 * H, 0.056 * H, 0.056 * H)
    # Brow & upper face
    _add_ellipsoid(bm_bone, Vector((0.0, -0.025 * H, 0.892 * H)), 0.036 * H, 0.024 * H, 0.017 * H)
    # Nasal bridge spine
    _sweep_tube(
        bm_bone,
        [Vector((0.0, -0.038 * H, 0.894 * H)), Vector((0.0, -0.044 * H, 0.876 * H))],
        [0.005 * H, 0.0038 * H], segs=6
    )
    # Sculpted cheekbones / orbital rims framing recessed sockets
    for s in (-1.0, 1.0):
        rim = [
            Vector((s * 0.007 * H, -0.041 * H, 0.893 * H)),
            Vector((s * 0.026 * H, -0.040 * H, 0.893 * H)),
            Vector((s * 0.038 * H, -0.027 * H, 0.880 * H)),
            Vector((s * 0.033 * H, -0.031 * H, 0.866 * H)),
            Vector((s * 0.011 * H, -0.040 * H, 0.868 * H)),
        ]
        _sweep_tube(bm_bone, rim, [0.0052 * H, 0.0055 * H, 0.0068 * H, 0.0064 * H, 0.0052 * H], segs=8)
        # Zygomatic arch back toward ear/hinge
        arch = [
            Vector((s * 0.035 * H, -0.028 * H, 0.870 * H)),
            Vector((s * 0.041 * H, -0.004 * H, 0.872 * H)),
            Vector((s * 0.037 * H, 0.018 * H, 0.875 * H)),
        ]
        _sweep_tube(bm_bone, arch, [0.0052 * H, 0.0044 * H, 0.0044 * H], segs=6)

    # Upper maxilla arch
    max_pts = []
    for k in range(9):
        u = -1.0 + 2.0 * k / 8.0
        ang = -0.5 * math.pi + u * 0.44 * math.pi
        max_pts.append(Vector((0.023 * H * math.cos(ang), -0.016 * H + 0.026 * H * math.sin(ang), 0.863 * H)))
    _sweep_tube(bm_bone, max_pts, [(0.0055 * H, 0.0085 * H)] * len(max_pts), segs=8)

    # Upper teeth (8 individual ivory teeth)
    for k in range(8):
        u = -0.82 + 1.64 * k / 7.0
        ang = -0.5 * math.pi + u * 0.36 * math.pi
        pos = Vector((0.020 * H * math.cos(ang), -0.018 * H + 0.024 * H * math.sin(ang), 0.856 * H))
        _add_ellipsoid(bm_bone, pos, 0.0024 * H, 0.0026 * H, 0.0052 * H)

    # Lower mandible U-curve from jaw hinges down to chin
    jaw_pts = [
        Vector((-0.031 * H, 0.002 * H, 0.870 * H)),
        Vector((-0.029 * H, -0.008 * H, 0.848 * H)),
        Vector((-0.020 * H, -0.027 * H, 0.841 * H)),
        Vector((0.0, -0.039 * H, 0.838 * H)),
        Vector((0.020 * H, -0.027 * H, 0.841 * H)),
        Vector((0.029 * H, -0.008 * H, 0.848 * H)),
        Vector((0.031 * H, 0.002 * H, 0.870 * H)),
    ]
    jaw_rads = [
        (0.0046 * H, 0.0062 * H),
        (0.0055 * H, 0.0072 * H),
        (0.0055 * H, 0.0084 * H),
        (0.0065 * H, 0.0098 * H),
        (0.0055 * H, 0.0084 * H),
        (0.0055 * H, 0.0072 * H),
        (0.0046 * H, 0.0062 * H),
    ]
    _sweep_tube(bm_bone, jaw_pts, jaw_rads, segs=8)

    # Lower teeth (7 distinct ivory teeth)
    for k in range(7):
        u = -0.80 + 1.60 * k / 6.0
        ang = -0.5 * math.pi + u * 0.34 * math.pi
        pos = Vector((0.0185 * H * math.cos(ang), -0.018 * H + 0.022 * H * math.sin(ang), 0.847 * H))
        _add_ellipsoid(bm_bone, pos, 0.0022 * H, 0.0024 * H, 0.0046 * H)

    # Curved upward ivory horns (extending above head_top_z=1.000 to ~1.083)
    for s in (-1.0, 1.0):
        horn_pts = [
            Vector((s * 0.052 * H, -0.003 * H, 0.936 * H)),
            Vector((s * 0.072 * H, -0.010 * H, 0.946 * H)),
            Vector((s * 0.088 * H, -0.016 * H, 0.964 * H)),
            Vector((s * 0.097 * H, -0.016 * H, 0.990 * H)),
            Vector((s * 0.096 * H, -0.012 * H, 1.018 * H)),
            Vector((s * 0.090 * H, -0.008 * H, 1.044 * H)),
            Vector((s * 0.081 * H, -0.004 * H, 1.067 * H)),
            Vector((s * 0.073 * H, -0.002 * H, 1.083 * H)),
        ]
        horn_rads = [
            0.0155 * H,
            0.0144 * H,
            0.0128 * H,
            0.0108 * H,
            0.0084 * H,
            0.0060 * H,
            0.0035 * H,
            0.0014 * H,
        ]
        _sweep_tube(bm_bone, horn_pts, horn_rads, segs=12, cap_start=True, cap_end=True)

    objs.append(_commit_obj("Head_SkullAndHorns", bm_bone, mats["secondary"], "head", coll))

    # 2. Hollow dark eye sockets, nasal cavity & inner mouth darkness
    bm_vis = bmesh.new()
    for s in (-1.0, 1.0):
        _add_ellipsoid(bm_vis, Vector((s * 0.0185 * H, -0.036 * H, 0.881 * H)), 0.0115 * H, 0.008 * H, 0.010 * H)
    # Piriform nasal cavity
    _add_ellipsoid(bm_vis, Vector((0.0, -0.039 * H, 0.869 * H)), 0.0055 * H, 0.007 * H, 0.0078 * H)
    # Dark interior behind grinning teeth
    _add_ellipsoid(bm_vis, Vector((0.0, -0.016 * H, 0.855 * H)), 0.022 * H, 0.018 * H, 0.013 * H)
    objs.append(_commit_obj("Head_Sockets", bm_vis, mats["visor"], "head", coll))

    # 3. Cyan glowing eyes tucked deep inside the dark sockets
    bm_eye = bmesh.new()
    for s in (-1.0, 1.0):
        _add_sphere(bm_eye, Vector((s * 0.018 * H, -0.041 * H, 0.882 * H)), 0.0046 * H, sub=2)
    objs.append(_commit_obj("Head_Eyes", bm_eye, mats["eye_glow"], "head", coll))

    # 4. Weathered iron open-faced helmet dome, rear neck skirt & cheek guards
    bm_arm = bmesh.new()
    bm_trim = bmesh.new()
    dome_cy = 0.008 * H
    dome_z0 = 0.904 * H
    dome_rx = 0.056 * H
    dome_ry = 0.068 * H
    dome_h = 0.091 * H  # dome peaks at 0.995; central crest ridge peaks at exact 1.000

    nv, nu = 9, 28
    dome_pts = []
    for iv in range(nv):
        phi = (iv / (nv - 1)) * (0.485 * math.pi)
        cp = math.cos(phi)
        sp = math.sin(phi)
        z = dome_z0 + dome_h * (sp ** 0.92)
        row = []
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            x = dome_rx * cp * math.cos(th)
            y = dome_cy + dome_ry * cp * math.sin(th)
            row.append(Vector((x, y, z)))
        dome_pts.append(row)
    _loft_shell(bm_arm, dome_pts, closed_u=True, thickness=0.0045 * H, cap_top=True, flip_thick=True)

    # Central vertical crest ridge from front brow peak (-Y) over crown (exact 1.000) to rear (+Y)
    ridge_pts = []
    ridge_rads = []
    for k in range(17):
        ang = -0.5 * math.pi + k * math.pi / 16.0  # front -> top -> back
        sa = math.sin(ang)
        ca = math.cos(ang)
        z = dome_z0 + (dome_h + 0.005 * H) * ca
        y = dome_cy + (dome_ry + 0.003 * H) * sa
        ridge_pts.append(Vector((0.0, y, z)))
        ridge_rads.append((0.0052 * H, 0.0068 * H))
    _sweep_tube(bm_trim, ridge_pts, ridge_rads, segs=8)

    # Riveted brow band wrapping 360 deg (dipping sharply at front nose bridge)
    brow_pts = []
    for iv in range(3):
        t = iv / 2.0
        row = []
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            front_fac = max(0.0, -math.sin(th)) ** 3
            z_lo = (0.899 - 0.010 * front_fac) * H
            z_hi = (0.916 - 0.004 * front_fac) * H
            z = z_lo + (z_hi - z_lo) * t
            rx = (dome_rx + 0.004 * H)
            ry = (dome_ry + 0.004 * H)
            row.append(Vector((rx * math.cos(th), dome_cy + ry * math.sin(th), z)))
        brow_pts.append(row)
    _loft_shell(bm_trim, brow_pts, closed_u=True, thickness=0.0042 * H, flip_thick=True)

    for k in range(12):
        th = 2.0 * math.pi * k / 12.0
        front_fac = max(0.0, -math.sin(th)) ** 3
        z = (0.908 - 0.006 * front_fac) * H
        n = Vector((math.cos(th), math.sin(th), 0.0))
        p = Vector(((dome_rx + 0.0085 * H) * math.cos(th), dome_cy + (dome_ry + 0.0085 * H) * math.sin(th), z))
        _add_rivet(bm_trim, p, n, 0.0026 * H, 0.0022 * H)

    # Rear flared neck guard skirt (+Y back half: theta 0.06*pi .. 0.94*pi)
    skirt_pts = []
    for iv in range(5):
        t = iv / 4.0
        z = (0.902 - 0.044 * t) * H
        flare = 1.0 + 0.14 * (t ** 1.3)
        row = []
        for iu in range(15):
            th = (0.06 + 0.88 * iu / 14.0) * math.pi
            row.append(Vector((
                (dome_rx + 0.002 * H) * flare * math.cos(th),
                dome_cy + (dome_ry + 0.002 * H) * flare * math.sin(th),
                z,
            )))
        skirt_pts.append(row)
    _loft_shell(bm_arm, skirt_pts, closed_u=False, thickness=0.0042 * H, flip_thick=False)

    # Cheek guards framing jawline on left (+X) & right (-X)
    for s in (-1.0, 1.0):
        ck_pts = []
        for iv in range(5):
            t = iv / 4.0
            z = (0.901 - 0.050 * t) * H
            flare = 1.02 - 0.06 * t
            row = []
            for iu in range(8):
                u = iu / 7.0
                if s > 0:
                    th = (-0.23 + 0.30 * u) * math.pi
                else:
                    th = (1.23 - 0.30 * u) * math.pi
                # Angled cut clearing mouth and beard/jaw front
                z_cut = z + (0.015 * H * t if u < 0.25 else 0.0)
                row.append(Vector((
                    (dome_rx + 0.002 * H) * flare * math.cos(th),
                    dome_cy + (dome_ry + 0.002 * H) * flare * math.sin(th),
                    z_cut,
                )))
            ck_pts.append(row)
        _loft_shell(bm_arm, ck_pts, closed_u=False, thickness=0.004 * H, flip_thick=(s > 0))

        # Iron collar boss around horn base
        boss_p = Vector((s * 0.054 * H, -0.004 * H, 0.937 * H))
        boss_pts = [boss_p, boss_p + Vector((s * 0.011 * H, -0.004 * H, 0.006 * H))]
        _sweep_tube(bm_trim, boss_pts, [0.020 * H, 0.0175 * H], segs=12)

    objs.append(_commit_obj("Head_Helmet", bm_arm, mats["primary"], "head", coll))
    objs.append(_commit_obj("Head_HelmetTrim", bm_trim, mats["trim"], "head", coll))
    return objs


def _build_torso_and_spine(H, J, mats, coll):
    objs = []

    # 1. Cervical vertebrae (neck bone)
    bm_neck = bmesh.new()
    for i in range(4):
        t = i / 3.0
        z = (J["neck_z"] + 0.008 + t * (J["head_base_z"] - J["neck_z"] - 0.004)) * H
        y = (0.021 - 0.005 * math.sin(math.pi * t)) * H
        _add_vertebra(bm_neck, Vector((0.0, y, z)), 0.0135 * H, 0.009 * H, 0.013 * H, 0.012 * H, H)
    objs.append(_commit_obj("Neck_CervicalSpine", bm_neck, mats["secondary"], "neck", coll))

    # 2. Chest bone: thoracic spine + curved hollow upper ribcage
    bm_chest_bone = bmesh.new()
    for i in range(5):
        t = i / 4.0
        z = (0.680 + t * 0.115) * H
        y = (0.032 + 0.008 * math.sin(math.pi * t)) * H
        _add_vertebra(bm_chest_bone, Vector((0.0, y, z)), 0.0145 * H, 0.012 * H, 0.017 * H, 0.014 * H, H)

    # 4 pairs of curved hollow ribs (peeking cleanly beneath cuirass!)
    rib_specs = [
        (0.752, 0.072, 0.056, 0.030, True),
        (0.728, 0.075, 0.058, 0.030, True),
        (0.704, 0.073, 0.055, 0.029, False),
        (0.678, 0.068, 0.049, 0.028, False),
    ]
    for z0, rx, ry, y_off, full in rib_specs:
        for s in (-1.0, 1.0):
            pts = []
            rads = []
            n_seg = 10
            th_end = -0.44 * math.pi if full else -0.24 * math.pi
            for k in range(n_seg):
                u = k / (n_seg - 1)
                if s > 0:
                    th = (0.45 * math.pi) * (1.0 - u) + th_end * u
                else:
                    th = (0.55 * math.pi) * (1.0 - u) + (math.pi - th_end) * u
                z = (z0 - 0.036 * (u ** 1.15)) * H
                x = s * abs(rx * math.cos(th)) * H
                y = (0.004 + ry * math.sin(th) * (0.65 if math.sin(th) > 0 else 0.92)) * H
                if k == 0:
                    x = s * 0.012 * H
                    y = y_off * H
                pts.append(Vector((x, y, z)))
                r = (0.0038 + 0.0014 * math.sin(math.pi * u)) * H
                rads.append((r * 0.85, r * 1.25))
            _sweep_tube(bm_chest_bone, pts, rads, segs=7)

    # Central sternum backing strip behind chest chevron
    _sweep_tube(
        bm_chest_bone,
        [Vector((0.0, -0.040 * H, 0.778 * H)), Vector((0.0, -0.048 * H, 0.706 * H))],
        [(0.012 * H, 0.005 * H), (0.009 * H, 0.0045 * H)], segs=8
    )
    objs.append(_commit_obj("Chest_ThoracicRibs", bm_chest_bone, mats["secondary"], "chest", coll))

    # 3. Lumbar spine + 2 floating rib pairs (spine bone)
    bm_spine = bmesh.new()
    for i in range(4):
        t = i / 3.0
        z = (0.592 + t * 0.072) * H
        y = (0.025 + 0.006 * math.sin(math.pi * t)) * H
        _add_vertebra(bm_spine, Vector((0.0, y, z)), 0.0155 * H, 0.0125 * H, 0.018 * H, 0.016 * H, H)

    # 2 shorter floating ribs arching around exposed waist
    for z0, rx, ry in [(0.654, 0.061, 0.042), (0.630, 0.054, 0.036)]:
        for s in (-1.0, 1.0):
            pts = []
            rads = []
            for k in range(8):
                u = k / 7.0
                if s > 0:
                    th = (0.42 * math.pi) * (1.0 - u) + (-0.10 * math.pi) * u
                else:
                    th = (0.58 * math.pi) * (1.0 - u) + (1.10 * math.pi) * u
                z = (z0 - 0.024 * u) * H
                x = s * abs(rx * math.cos(th)) * H if k > 0 else s * 0.013 * H
                y = (0.006 + ry * math.sin(th) * 0.72) * H if k > 0 else 0.027 * H
                pts.append(Vector((x, y, z)))
                rads.append((0.0034 * H, 0.0044 * H))
            _sweep_tube(bm_spine, pts, rads, segs=7)
    objs.append(_commit_obj("Spine_Lumbar", bm_spine, mats["secondary"], "spine", coll))

    # 4. Upper chest cuirass & rear backplate (hollow double-walled armor shells!)
    bm_cuir = bmesh.new()
    bm_trim = bmesh.new()

    nv, nu = 9, 19
    # Front cuirass (-Y): theta from -0.88*pi to -0.12*pi
    front_pts = []
    for iv in range(nv):
        v = iv / (nv - 1)
        row = []
        for iu in range(nu):
            u = iu / (nu - 1)
            th = (-0.88 + 0.76 * u) * math.pi
            ctr = abs(u - 0.5) * 2.0  # 0 at front center, 1 at side armpit
            z_bot = (0.678 + 0.052 * (ctr ** 1.3)) * H
            neck_dip = math.exp(-((u - 0.5) / 0.16) ** 2)
            z_top = (0.812 - 0.018 * neck_dip - 0.036 * (ctr ** 2.2)) * H
            z = z_bot + (z_top - z_bot) * v

            barrel = 1.0 + 0.14 * math.sin(math.pi * v)
            rx = 0.088 * barrel * H
            ry = 0.064 * (1.0 + 0.22 * math.sin(math.pi * v)) * H
            keel = 0.0085 * H * math.exp(-((u - 0.5) / 0.09) ** 2) * (0.4 + 0.6 * (1.0 - v))
            row.append(Vector((rx * math.cos(th), 0.002 * H + ry * math.sin(th) - keel, z)))
        front_pts.append(row)
    _loft_shell(bm_cuir, front_pts, closed_u=False, thickness=0.0052 * H, flip_thick=True)

    # Bottom riveted rim trim on front cuirass
    bot_trim = [p + Vector((0.0, -0.002 * H, 0.0)) for p in front_pts[0]]
    _sweep_tube(bm_trim, bot_trim, [0.0046 * H] * len(bot_trim), segs=7)
    for iu in range(1, nu - 1, 2):
        p = front_pts[0][iu] + Vector((0.0, -0.003 * H, 0.009 * H))
        n = Vector((p.x, p.y, 0.0))
        _add_rivet(bm_trim, p, n, 0.0026 * H, 0.0022 * H)

    # Collar rim lip on front cuirass
    _sweep_tube(bm_trim, front_pts[-1][3:-3], [0.005 * H] * (nu - 6), segs=7)

    # Rear backplate (+Y): theta from 0.12*pi to 0.88*pi
    back_pts = []
    for iv in range(nv):
        v = iv / (nv - 1)
        row = []
        for iu in range(nu):
            u = iu / (nu - 1)
            th = (0.12 + 0.76 * u) * math.pi
            ctr = abs(u - 0.5) * 2.0
            z_bot = (0.688 + 0.042 * (ctr ** 1.35)) * H
            neck_dip = math.exp(-((u - 0.5) / 0.16) ** 2)
            z_top = (0.812 - 0.012 * neck_dip - 0.036 * (ctr ** 2.2)) * H
            z = z_bot + (z_top - z_bot) * v

            barrel = 1.0 + 0.12 * math.sin(math.pi * v)
            rx = 0.088 * barrel * H
            ry = 0.056 * (1.0 + 0.20 * math.sin(math.pi * v)) * H
            groove = -0.004 * H * math.exp(-((u - 0.5) / 0.09) ** 2)
            row.append(Vector((rx * math.cos(th), 0.006 * H + ry * math.sin(th) + groove, z)))
        back_pts.append(row)
    _loft_shell(bm_cuir, back_pts, closed_u=False, thickness=0.0052 * H, flip_thick=True)

    bot_btrim = [p + Vector((0.0, 0.002 * H, 0.0)) for p in back_pts[0]]
    _sweep_tube(bm_trim, bot_btrim, [0.0046 * H] * len(bot_btrim), segs=7)
    _sweep_tube(bm_trim, back_pts[-1][3:-3], [0.005 * H] * (nu - 6), segs=7)
    for iu in range(1, nu - 1, 2):
        p = back_pts[0][iu] + Vector((0.0, 0.003 * H, 0.009 * H))
        n = Vector((p.x, p.y, 0.0))
        _add_rivet(bm_trim, p, n, 0.0026 * H, 0.0022 * H)

    # Shoulder harness straps + clasps arching over trapezius from front cuirass to backplate
    for s in (-1.0, 1.0):
        strap_pts = [
            Vector((s * 0.048 * H, -0.046 * H, 0.790 * H)),
            Vector((s * 0.052 * H, -0.024 * H, 0.812 * H)),
            Vector((s * 0.052 * H, 0.006 * H, 0.818 * H)),
            Vector((s * 0.050 * H, 0.032 * H, 0.812 * H)),
            Vector((s * 0.046 * H, 0.048 * H, 0.790 * H)),
        ]
        _sweep_tube(bm_trim, strap_pts, [(0.011 * H, 0.0048 * H)] * 5, segs=8)
        _add_rivet(bm_trim, strap_pts[0] + Vector((0.0, -0.005 * H, 0.0)), Vector((0.0, -1.0, 0.2)), 0.003 * H, 0.0025 * H)
        _add_rivet(bm_trim, strap_pts[-1] + Vector((0.0, 0.005 * H, 0.0)), Vector((0.0, 1.0, 0.2)), 0.003 * H, 0.0025 * H)

    # Side waist buckle connector straps closing armpit sides below shoulder openings
    for s in (-1.0, 1.0):
        side_pts = [
            front_pts[1][nu - 1 if s > 0 else 0],
            Vector((s * 0.088 * H, 0.004 * H, 0.742 * H)),
            back_pts[1][0 if s > 0 else nu - 1],
        ]
        _sweep_tube(bm_trim, side_pts, [(0.005 * H, 0.009 * H)] * 3, segs=6)

    objs.append(_commit_obj("Chest_CuirassAndBack", bm_cuir, mats["primary"], "chest", coll))
    objs.append(_commit_obj("Chest_TrimAndRivets", bm_trim, mats["trim"], "chest", coll))
    return objs


def _build_pelvis_belt_and_tassets(H, J, mats, coll):
    objs = []
    hip_z = J["hip"][2]
    hip_x = J["hip"][0]
    hip_y = J["hip"][1]

    # 1. Open hollow ivory pelvis (sacrum, iliac wings, obturator foramina loops)
    bm_pelv = bmesh.new()
    # Sacrum curved triangular wedge at +Y
    sac_pts = []
    for iv in range(5):
        t = iv / 4.0
        z = (0.508 + 0.080 * t) * H
        w = (0.011 + 0.029 * (t ** 0.85)) * H
        y = (0.025 + 0.009 * math.sin(math.pi * t)) * H
        row = []
        for iu in range(5):
            u = -1.0 + 2.0 * iu / 4.0
            row.append(Vector((u * w, y - 0.004 * H * (1.0 - u * u), z)))
        sac_pts.append(row)
    _loft_shell(bm_pelv, sac_pts, closed_u=False, thickness=0.010 * H, flip_thick=True)

    # Flared iliac wings + acetabulum rims + hollow ischiopubic ring loops
    for s in (-1.0, 1.0):
        wing_pts = []
        for iv in range(5):
            v = iv / 4.0
            row = []
            for iu in range(8):
                u = iu / 7.0  # 0 at rear sacrum -> 1 at front ASIS spine
                z_lo = (0.514 + 0.024 * math.sin(math.pi * u)) * H
                z_hi = (0.586 + 0.014 * math.sin(math.pi * u) - 0.024 * (u ** 2.2)) * H
                z = z_lo + (z_hi - z_lo) * v
                if s > 0:
                    th = (0.36 - 0.56 * u) * math.pi
                else:
                    th = (0.64 + 0.56 * u) * math.pi
                rx = (0.044 + 0.032 * v + 0.004 * math.sin(math.pi * u)) * H
                ry = (0.036 + 0.020 * v) * H
                row.append(Vector((rx * math.cos(th), 0.006 * H + ry * math.sin(th), z)))
            wing_pts.append(row)
        _loft_shell(bm_pelv, wing_pts, closed_u=False, thickness=0.0085 * H, flip_thick=(s > 0))

        # Thick acetabular collar around femoral head socket
        _add_ellipsoid(bm_pelv, Vector((s * (hip_x - 0.003), hip_y, hip_z + 0.008)) * H, 0.017 * H, 0.019 * H, 0.018 * H)

        # Superior pubic ramus (acetabulum -> pubic symphysis)
        pub_top = [
            Vector((s * 0.046 * H, -0.004 * H, 0.516 * H)),
            Vector((s * 0.026 * H, -0.020 * H, 0.506 * H)),
            Vector((s * 0.005 * H, -0.023 * H, 0.494 * H)),
        ]
        _sweep_tube(bm_pelv, pub_top, [0.009 * H, 0.0072 * H, 0.0078 * H], segs=8)

        # Inferior ischiopubic arch looping BELOW open obturator foramen!
        pub_bot = [
            Vector((s * 0.044 * H, 0.012 * H, 0.504 * H)),
            Vector((s * 0.038 * H, 0.020 * H, 0.468 * H)),
            Vector((s * 0.024 * H, 0.002 * H, 0.463 * H)),
            Vector((s * 0.010 * H, -0.018 * H, 0.469 * H)),
            Vector((s * 0.004 * H, -0.023 * H, 0.486 * H)),
        ]
        _sweep_tube(bm_pelv, pub_bot, [0.0095 * H, 0.0088 * H, 0.0075 * H, 0.0068 * H, 0.0075 * H], segs=8)

    # Central pubic symphysis bridge
    _add_ellipsoid(bm_pelv, Vector((0.0, -0.023 * H, 0.482 * H)), 0.0085 * H, 0.0085 * H, 0.014 * H)
    objs.append(_commit_obj("Hips_Pelvis", bm_pelv, mats["secondary"], "hips", coll))

    # Recessed dark sacral foramina dots on rear sacrum (+Y)
    bm_sac = bmesh.new()
    for z in (0.566, 0.548, 0.531):
        for s in (-1.0, 1.0):
            _add_sphere(bm_sac, Vector((s * 0.011 * H, 0.037 * H, z * H)), 0.0038 * H, sub=1)
    objs.append(_commit_obj("Hips_SacralPits", bm_sac, mats["visor"], "hips", coll))

    # 2. Brown leather waist belt (subtle front-left dip matching Front panel, level in Back)
    bm_leath = bmesh.new()
    bm_trim = bmesh.new()
    nu = 32
    belt_rx = 0.081 * H
    belt_ry = 0.059 * H
    belt_h = 0.024 * H
    belt_pts = []
    for iv in range(3):
        v = -0.5 + iv * 0.5
        row = []
        for iu in range(nu):
            th = 2.0 * math.pi * iu / nu
            front = max(0.0, -math.sin(th))
            # Subtle dip toward character's left front (+X, -Y)
            dip = -0.012 * H * front * (0.55 + 0.45 * math.cos(th))
            z = 0.576 * H + dip + v * belt_h
            row.append(Vector((belt_rx * math.cos(th), 0.004 * H + belt_ry * math.sin(th), z)))
        belt_pts.append(row)
    _loft_shell(bm_leath, belt_pts, closed_u=True, thickness=0.0048 * H, flip_thick=True)

    # Belt buckle & dangling leather tongue strap (angled slightly toward -X from +X front-left)
    th_bk = -0.43 * math.pi
    bk_pos = Vector(((belt_rx + 0.005 * H) * math.cos(th_bk), 0.004 * H + (belt_ry + 0.005 * H) * math.sin(th_bk), 0.565 * H))
    n_bk = Vector((math.cos(th_bk), math.sin(th_bk), 0.0)).normalized()
    x_bk = Vector((0.0, 0.0, 1.0)).cross(n_bk).normalized()
    z_bk = Vector((0.0, 0.0, 1.0))
    # Buckle rectangular frame (4 bars)
    _add_oriented_box(bm_trim, bk_pos + x_bk * (0.011 * H), x_bk, n_bk, z_bk, 0.0038 * H, 0.0055 * H, 0.029 * H)
    _add_oriented_box(bm_trim, bk_pos - x_bk * (0.011 * H), x_bk, n_bk, z_bk, 0.0038 * H, 0.0055 * H, 0.029 * H)
    _add_oriented_box(bm_trim, bk_pos + z_bk * (0.013 * H), x_bk, n_bk, z_bk, 0.026 * H, 0.0055 * H, 0.0038 * H)
    _add_oriented_box(bm_trim, bk_pos - z_bk * (0.013 * H), x_bk, n_bk, z_bk, 0.026 * H, 0.0055 * H, 0.0038 * H)
    _add_oriented_box(bm_trim, bk_pos - x_bk * (0.002 * H), x_bk, n_bk, z_bk, 0.016 * H, 0.006 * H, 0.0032 * H)

    # Short leather tongue hanging diagonally across front right
    tongue_pts = [
        bk_pos + n_bk * (0.003 * H) - x_bk * (0.005 * H),
        bk_pos + n_bk * (0.005 * H) - x_bk * (0.026 * H) - z_bk * (0.012 * H),
        bk_pos + n_bk * (0.004 * H) - x_bk * (0.044 * H) - z_bk * (0.024 * H),
    ]
    _sweep_tube(bm_leath, tongue_pts, [(0.004 * H, 0.009 * H), (0.004 * H, 0.0085 * H), (0.003 * H, 0.005 * H)], segs=6)

    # Side tasset suspension straps
    for s in (-1.0, 1.0):
        for dy in (-0.026, 0.024):
            sp = [
                Vector((s * 0.080 * H, dy * H, 0.576 * H)),
                Vector((s * 0.086 * H, dy * H, 0.548 * H)),
            ]
            _sweep_tube(bm_leath, sp, [(0.004 * H, 0.008 * H)] * 2, segs=6)

    # Rear belt keeper rivets
    for s in (-1.0, 1.0):
        _add_rivet(bm_trim, Vector((s * 0.036 * H, 0.065 * H, 0.576 * H)), Vector((s * 0.25, 0.96, 0.0)), 0.0028 * H, 0.0024 * H)

    objs.append(_commit_obj("Hips_BeltAndStraps", bm_leath, mats["accent"], "hips", coll))

    # 3. Symmetrical 4-tier riveted iron side tassets (leaving front & back pelvis exposed)
    bm_tas = bmesh.new()
    tiers = 4
    for s in (-1.0, 1.0):
        for ti in range(tiers):
            f0 = ti / tiers
            f1 = (ti + 1) / tiers
            z_top = (0.558 - f0 * 0.120) * H
            z_bot = (z_top / H - 0.039) * H
            r_top_x = (0.082 + f0 * 0.032) * H
            r_bot_x = (0.082 + f1 * 0.037) * H
            r_top_y = (0.060 + f0 * 0.011) * H
            r_bot_y = (0.060 + f1 * 0.013) * H
            arc = (0.27 + 0.04 * f0) * math.pi

            plate_pts = []
            for iv in range(3):
                vv = iv / 2.0
                z = z_bot + (z_top - z_bot) * vv
                rx = r_bot_x + (r_top_x - r_bot_x) * vv
                ry = r_bot_y + (r_top_y - r_bot_y) * vv
                row = []
                for iu in range(9):
                    u = -1.0 + 2.0 * iu / 8.0
                    th = (u * arc) if s > 0 else (math.pi - u * arc)
                    # Slight gentle downward curve toward outer side center
                    z_curve = z - (0.006 * H * (1.0 - abs(u)))
                    row.append(Vector((rx * math.cos(th), 0.004 * H + ry * math.sin(th), z_curve)))
                plate_pts.append(row)
            _loft_shell(bm_tas, plate_pts, closed_u=False, thickness=0.004 * H, flip_thick=(s > 0))

            # Bottom rim bead & 4 small dome rivets per tier
            _sweep_tube(bm_trim, plate_pts[0], [0.0034 * H] * len(plate_pts[0]), segs=6)
            for iu in (1, 3, 5, 7):
                p = plate_pts[0][iu] + Vector((0.0, 0.0, 0.007 * H))
                n = Vector((p.x, p.y, 0.0))
                _add_rivet(bm_trim, p, n, 0.0023 * H, 0.002 * H)

    objs.append(_commit_obj("Hips_Tassets", bm_tas, mats["primary"], "hips", coll))
    objs.append(_commit_obj("Hips_TassetTrimAndBuckle", bm_trim, mats["trim"], "hips", coll))
    return objs


def _build_arm_side(side, H, J, mats, coll):
    s = 1.0 if side == "L" else -1.0
    objs = []

    sh = Vector((s * J["shoulder"][0], J["shoulder"][1], J["shoulder"][2])) * H
    el = Vector((s * J["elbow"][0], J["elbow"][1], J["elbow"][2])) * H
    wr = Vector((s * J["wrist"][0], J["wrist"][1], J["wrist"][2])) * H
    tip_off = Vector((s * J["hand_tip_offset"][0], J["hand_tip_offset"][1], J["hand_tip_offset"][2])) * H

    # 1. Layered 3-tier iron pauldron (shoulder bone)
    bm_pld = bmesh.new()
    bm_ptrim = bmesh.new()

    # Tier 1: large domed upper cap shell
    cap_pts = []
    for iv in range(6):
        v = iv / 5.0  # 0 bottom rim -> 1 high inner crest
        row = []
        for iu in range(13):
            u = -1.0 + 2.0 * iu / 12.0  # front (-1) -> outer (0) -> back (+1)
            phi = u * 0.48 * math.pi
            ang_elev = (v * 0.56 * math.pi)
            rx = 0.056 * H
            ry = 0.062 * H
            rz = 0.044 * H
            local_x = s * (rx * math.cos(ang_elev) * math.cos(phi) - 0.008 * H * v)
            local_y = ry * math.cos(ang_elev * 0.78) * math.sin(phi)
            local_z = rz * math.sin(ang_elev) - 0.006 * H
            row.append(sh + Vector((local_x, local_y, local_z)))
        cap_pts.append(row)
    _loft_shell(bm_pld, cap_pts, closed_u=False, thickness=0.0044 * H, flip_thick=(s > 0))
    _sweep_tube(bm_ptrim, cap_pts[0], [0.0038 * H] * len(cap_pts[0]), segs=6)

    # Tiers 2 & 3: curved overlapping shoulder lames descending deltoid
    lame_specs = [
        (-0.002, -0.032, 0.058, 0.058, 0.44),
        (-0.025, -0.058, 0.054, 0.052, 0.40),
    ]
    for dz_hi, dz_lo, rx, ry, arc_frac in lame_specs:
        l_pts = []
        for iv in range(3):
            v = iv / 2.0
            z = sh.z + (dz_lo + (dz_hi - dz_lo) * v) * H
            r_scale = 1.0 - 0.06 * v
            row = []
            for iu in range(11):
                u = -1.0 + 2.0 * iu / 10.0
                phi = u * arc_frac * math.pi
                lx = s * (rx * H * r_scale * math.cos(phi))
                ly = ry * H * r_scale * math.sin(phi)
                row.append(Vector((sh.x + lx, sh.y + ly, z)))
            l_pts.append(row)
        _loft_shell(bm_pld, l_pts, closed_u=False, thickness=0.0038 * H, flip_thick=(s > 0))
        _sweep_tube(bm_ptrim, l_pts[0], [0.0032 * H] * len(l_pts[0]), segs=6)
        for iu in (1, 5, 9):
            p = l_pts[0][iu] + Vector((0.0, 0.0, 0.007 * H))
            n = Vector((p.x - sh.x, p.y - sh.y, 0.0))
            _add_rivet(bm_ptrim, p, n, 0.0022 * H, 0.002 * H)

    # Raised rolled inner collar flange on pauldron cap
    _sweep_tube(bm_ptrim, cap_pts[-1][2:-2], [0.0046 * H] * (len(cap_pts[-1]) - 4), segs=7)

    objs.append(_commit_obj(f"Shoulder_Pauldron.{side}", bm_pld, mats["primary"], f"shoulder.{side}", coll))
    objs.append(_commit_obj(f"Shoulder_PauldronTrim.{side}", bm_ptrim, mats["trim"], f"shoulder.{side}", coll))

    # 2. Bare humerus bone (upper_arm)
    bm_hum = bmesh.new()
    _add_sphere(bm_hum, sh, 0.0175 * H, sub=2)
    _add_bone_segment(
        bm_hum, sh, el, r_shaft=0.0088 * H, r_prox=0.0155 * H, r_dist=0.0135 * H,
        segs=10, dist_lobes=(Vector((0.0, 1.0, 0.0)), 0.0075 * H, 0.0102 * H)
    )
    objs.append(_commit_obj(f"UpperArm_Humerus.{side}", bm_hum, mats["secondary"], f"upper_arm.{side}", coll))

    # 3. Bare upper forearm bone + tapered curved iron vambrace + 2 leather straps (lower_arm)
    arm_dir = (wr - el).normalized()
    bm_fbone = bmesh.new()
    _add_bone_segment(bm_fbone, el, wr, r_shaft=0.0068 * H, r_prox=0.011 * H, r_dist=0.009 * H, segs=8)
    objs.append(_commit_obj(f"LowerArm_Bone.{side}", bm_fbone, mats["secondary"], f"lower_arm.{side}", coll))

    bm_vam = bmesh.new()
    bm_vtrim = bmesh.new()
    bm_vleath = bmesh.new()
    vam_pts = []
    nu = 14
    t0, t1 = 0.04, 0.96
    frames = _transport_frames([el, wr], ref_normal=Vector((s, 0.0, 0.0)))
    _t, ax_n, ax_b = frames[0]
    for iv in range(6):
        tv = iv / 5.0
        t = t0 + (t1 - t0) * tv
        p = el.lerp(wr, t)
        rx = (0.0225 - 0.0075 * tv) * H
        ry = (0.0265 - 0.0085 * tv) * H
        row = []
        for iu in range(nu):
            ang = 2.0 * math.pi * iu / nu
            # Pointed outer elbow cuff crest flaring up near elbow
            cuff_lip = 0.016 * H * max(0.0, math.cos(ang)) if iv == 0 else 0.0
            row.append(p + ax_n * (rx * math.cos(ang)) + ax_b * (ry * math.sin(ang)) - arm_dir * cuff_lip)
        vam_pts.append(row)
    _loft_shell(bm_vam, vam_pts, closed_u=True, thickness=0.0036 * H, flip_thick=True)
    _sweep_tube(bm_vtrim, vam_pts[0], [0.0032 * H] * nu, segs=6)
    _sweep_tube(bm_vtrim, vam_pts[-1], [0.0028 * H] * nu, segs=6)

    # 2 horizontal brown leather straps + buckles around vambrace
    for ts, rad_x, rad_y in [(0.26, 0.022, 0.026), (0.78, 0.0175, 0.021)]:
        p = el.lerp(wr, ts)
        s_pts = [p + ax_n * (rad_x * H * math.cos(2.0 * math.pi * k / 14)) +
                 ax_b * (rad_y * H * math.sin(2.0 * math.pi * k / 14)) for k in range(15)]
        _sweep_tube(bm_vleath, s_pts, [(0.0026 * H, 0.0068 * H)] * 15, segs=6)
        bk_p = p - ax_n * ((rad_x + 0.003) * H)
        _add_oriented_box(bm_vtrim, bk_p, ax_b, -ax_n, arm_dir, 0.012 * H, 0.004 * H, 0.013 * H)

    objs.append(_commit_obj(f"LowerArm_Vambrace.{side}", bm_vam, mats["primary"], f"lower_arm.{side}", coll))
    objs.append(_commit_obj(f"LowerArm_VambraceTrim.{side}", bm_vtrim, mats["trim"], f"lower_arm.{side}", coll))
    objs.append(_commit_obj(f"LowerArm_VambraceStraps.{side}", bm_vleath, mats["accent"], f"lower_arm.{side}", coll))

    # 4. Bare skeletal hand with separated metacarpals and curled phalanx fingers
    bm_hnd = bmesh.new()
    h_down = tip_off.normalized()
    h_fwd = Vector((0.0, -1.0, 0.0))
    h_fwd = (h_fwd - h_down * h_fwd.dot(h_down)).normalized()
    h_out = h_fwd.cross(h_down).normalized() * s  # points outward away from body (+X for L)
    # Orient palm normal cleanly so fingers line up front-to-back along body side
    # Wait: in Front panel hands show slight thickness facing forward-inward
    h_len = tip_off.length

    # Wrist carpals cluster
    for oy in (-0.009, -0.003, 0.004, 0.010):
        _add_sphere(bm_hnd, wr + h_fwd * (oy * H) + h_down * (0.005 * H), 0.0046 * H, sub=1)

    # 4 fingers (index, middle, ring, pinky) separated along front-to-back
    finger_specs = [
        (0.013, 0.36, 0.56, 0.0029),   # index (front-most)
        (0.0045, 0.38, 0.62, 0.0031),  # middle
        (-0.0045, 0.36, 0.58, 0.0029), # ring
        (-0.0125, 0.32, 0.48, 0.0025), # pinky (rear-most)
    ]
    for lat_off, mc_frac, fg_frac, r_base in finger_specs:
        knuckle_base = wr + h_down * (0.008 * H) + h_fwd * (lat_off * 0.72 * H)
        knuckle_mid = wr + h_down * (mc_frac * h_len) + h_fwd * (lat_off * 1.15 * H) + h_out * (0.003 * H)
        # Metacarpal bone (open air between adjacent metacarpals!)
        _add_bone_segment(bm_hnd, knuckle_base, knuckle_mid, r_shaft=r_base * 0.85 * H, segs=6)
        _add_sphere(bm_hnd, knuckle_mid, r_base * 1.25 * H, sub=1)

        # 3 articulated gently-inward-curled phalanges
        p_cur = knuckle_mid
        seg_lens = [0.42, 0.33, 0.25]
        curls = [0.10, 0.26, 0.42]
        for slen, curl in zip(seg_lens, curls):
            dir_f = (h_down * math.cos(curl) - h_out * math.sin(curl)).normalized()
            p_nxt = p_cur + dir_f * (slen * fg_frac * h_len)
            _add_bone_segment(bm_hnd, p_cur, p_nxt, r_shaft=r_base * 0.78 * H, segs=6)
            _add_sphere(bm_hnd, p_nxt, r_base * 0.92 * H, sub=1)
            p_cur = p_nxt

    # Thumb (2 articulated phalanges angling forward & gently inward)
    tm_0 = wr + h_down * (0.008 * H) + h_fwd * (0.011 * H) - h_out * (0.002 * H)
    tm_1 = tm_0 + (h_down * 0.68 + h_fwd * 0.62 - h_out * 0.38).normalized() * (0.28 * h_len)
    tm_2 = tm_1 + (h_down * 0.82 + h_fwd * 0.35 - h_out * 0.45).normalized() * (0.25 * h_len)
    tm_3 = tm_2 + (h_down * 0.84 + h_fwd * 0.10 - h_out * 0.52).normalized() * (0.21 * h_len)
    for a, b, rr in [(tm_0, tm_1, 0.0033), (tm_1, tm_2, 0.0029), (tm_2, tm_3, 0.0024)]:
        _add_bone_segment(bm_hnd, a, b, r_shaft=rr * H, segs=6)
        _add_sphere(bm_hnd, b, rr * 1.15 * H, sub=1)

    objs.append(_commit_obj(f"Hand_Skeleton.{side}", bm_hnd, mats["secondary"], f"hand.{side}", coll))
    return objs


def _build_leg_side(side, H, J, mats, coll):
    s = 1.0 if side == "L" else -1.0
    objs = []

    hip = Vector((s * J["hip"][0], J["hip"][1], J["hip"][2])) * H
    knee = Vector((s * J["knee"][0], J["knee"][1], J["knee"][2])) * H
    ankle = Vector((s * J["ankle"][0], J["ankle"][1], J["ankle"][2])) * H
    toe = Vector((s * J["toe"][0], J["toe"][1], 0.0)) * H

    # 1. Bare femur bone (upper_leg)
    bm_fem = bmesh.new()
    # Femoral head sphere seated inside pelvic acetabulum
    _add_sphere(bm_fem, hip, 0.0175 * H, sub=2)
    troch = hip + Vector((s * 0.016 * H, 0.002 * H, -0.010 * H))
    _add_bone_segment(bm_fem, hip, troch, r_shaft=0.0095 * H, segs=8)
    _add_sphere(bm_fem, troch, 0.014 * H, sub=2)

    fem_end = knee + Vector((0.0, 0.004 * H, 0.011 * H))
    _add_bone_segment(
        bm_fem, troch, fem_end, r_shaft=0.0112 * H, r_prox=0.0165 * H, r_dist=0.0155 * H,
        segs=12, bow_vec=Vector((0.0, -0.007 * H, 0.0)),
        dist_lobes=(Vector((1.0, 0.0, 0.0)), 0.0115 * H, 0.0128 * H)
    )
    objs.append(_commit_obj(f"UpperLeg_Femur.{side}", bm_fem, mats["secondary"], f"upper_leg.{side}", coll))

    # 2. Tibia bone exposed behind knee guard (lower_leg)
    bm_tib = bmesh.new()
    tib_top = knee + Vector((0.0, 0.004 * H, -0.012 * H))
    _add_bone_segment(
        bm_tib, tib_top, ankle + Vector((0.0, 0.0, 0.014 * H)),
        r_shaft=0.010 * H, r_prox=0.016 * H, r_dist=0.012 * H,
        segs=10, prox_lobes=(Vector((1.0, 0.0, 0.0)), 0.0105 * H, 0.0112 * H)
    )
    objs.append(_commit_obj(f"LowerLeg_Tibia.{side}", bm_tib, mats["secondary"], f"lower_leg.{side}", coll))

    # 3. Pointed diamond iron knee guard (poleyn) — covers front (-Y) & sides only!
    bm_grv = bmesh.new()
    bm_gtrim = bmesh.new()
    bm_gleath = bmesh.new()

    kn_pts = []
    nv_k, nu_k = 7, 13
    for iv in range(nv_k):
        v = iv / (nv_k - 1)
        row = []
        for iu in range(nu_k):
            u = iu / (nu_k - 1)
            th = (-0.86 + 0.72 * u) * math.pi  # strictly -Y front half
            ctr = abs(u - 0.5) * 2.0
            # Pointed gothic chevron peaks top & bottom at front center
            z_lo = knee.z + (-0.032 + 0.016 * ctr) * H
            z_hi = knee.z + (0.048 - 0.022 * ctr) * H
            z = z_lo + (z_hi - z_lo) * v
            dome = math.sin(math.pi * v)
            rx = (0.026 + 0.007 * dome) * H
            ry = (0.026 + 0.014 * dome) * H
            keel = 0.008 * H * math.exp(-((u - 0.5) / 0.14) ** 2) * (0.4 + 0.6 * dome)
            row.append(Vector((knee.x + rx * math.cos(th), knee.y + ry * math.sin(th) - keel, z)))
        kn_pts.append(row)
    _loft_shell(bm_grv, kn_pts, closed_u=False, thickness=0.0038 * H, flip_thick=True)
    _sweep_tube(bm_gtrim, kn_pts[0], [0.0028 * H] * nu_k, segs=6)
    _sweep_tube(bm_gtrim, kn_pts[-1], [0.0030 * H] * nu_k, segs=6)
    # Corner rivets on knee wings
    for iu in (1, nu_k - 2):
        p = kn_pts[3][iu]
        n = Vector((p.x - knee.x, p.y - knee.y, 0.0))
        _add_rivet(bm_gtrim, p, n, 0.0022 * H, 0.002 * H)

    # 4. Contoured iron greave with open rear vertical seam (+Y) and 2 rear leather buckle straps
    gr_top = knee + Vector((0.0, 0.0, -0.020 * H))
    gr_bot = ankle + Vector((0.0, 0.0, 0.002 * H))
    nu_g = 17
    nv_g = 9
    gr_pts = []
    for iv in range(nv_g):
        v = iv / (nv_g - 1)  # 0 bottom ankle -> 1 top calf
        c = gr_bot.lerp(gr_top, v)
        calf = math.sin(math.pi * min(1.0, v * 0.92 + 0.08))
        rx = (0.021 + 0.011 * (v ** 0.7) + 0.004 * calf) * H
        ry = (0.023 + 0.013 * (v ** 0.7) + 0.007 * calf) * H
        row = []
        for iu in range(nu_g):
            # Leaves open vertical seam at +Y back (0.44*pi .. 0.56*pi)
            th = (0.56 + 1.88 * iu / (nu_g - 1)) * math.pi
            front_fac = max(0.0, -math.sin(th)) ** 5
            keel = 0.006 * H * front_fac
            row.append(Vector((c.x + rx * math.cos(th), c.y + ry * math.sin(th) - keel, c.z)))
        gr_pts.append(row)
    _loft_shell(bm_grv, gr_pts, closed_u=False, thickness=0.0038 * H, flip_thick=True)
    _sweep_tube(bm_gtrim, gr_pts[0], [0.0032 * H] * nu_g, segs=6)
    _sweep_tube(bm_gtrim, gr_pts[-1], [0.0034 * H] * nu_g, segs=6)

    # Two horizontal brown leather buckle straps wrapping rear (+Y) & sides of greave
    for v_str in (0.22, 0.78):
        c = gr_bot.lerp(gr_top, v_str)
        calf = math.sin(math.pi * min(1.0, v_str * 0.92 + 0.08))
        rx = (0.022 + 0.011 * (v_str ** 0.7) + 0.004 * calf) * H
        ry = (0.024 + 0.013 * (v_str ** 0.7) + 0.007 * calf) * H
        s_pts = []
        for k in range(17):
            th = 2.0 * math.pi * k / 16.0
            front_fac = max(0.0, -math.sin(th)) ** 5
            s_pts.append(Vector((c.x + rx * math.cos(th), c.y + ry * math.sin(th) - 0.004 * H * front_fac, c.z)))
        _sweep_tube(bm_gleath, s_pts, [(0.0028 * H, 0.0068 * H)] * 17, segs=6)

        # Tiny rectangular iron buckle on back-outer rear calf face
        th_bk = 0.30 * math.pi if s > 0 else 0.70 * math.pi
        bp = Vector((c.x + (rx + 0.003 * H) * math.cos(th_bk), c.y + (ry + 0.003 * H) * math.sin(th_bk), c.z))
        nb = Vector((math.cos(th_bk), math.sin(th_bk), 0.0))
        xb = Vector((0.0, 0.0, 1.0)).cross(nb).normalized()
        _add_oriented_box(bm_gtrim, bp, xb, nb, Vector((0.0, 0.0, 1.0)), 0.012 * H, 0.004 * H, 0.014 * H)

    objs.append(_commit_obj(f"LowerLeg_GreaveAndKnee.{side}", bm_grv, mats["primary"], f"lower_leg.{side}", coll))
    objs.append(_commit_obj(f"LowerLeg_Trim.{side}", bm_gtrim, mats["trim"], f"lower_leg.{side}", coll))
    objs.append(_commit_obj(f"LowerLeg_Straps.{side}", bm_gleath, mats["accent"], f"lower_leg.{side}", coll))

    # 5. Pointed segmented iron sabaton (flat sole STRICTLY grounded on Z=0.0!)
    bm_sab = bmesh.new()
    bm_strim = bmesh.new()
    heel = Vector((ankle.x - s * 0.004 * H, ankle.y + 0.025 * H, 0.0))
    fwd = Vector((toe.x - heel.x, toe.y - heel.y, 0.0)).normalized()
    foot_len = (toe - heel).length
    lat = Vector((0.0, 0.0, 1.0)).cross(fwd).normalized()  # perpendicular horizontal

    # Flat sole plate on exact Z = 0.000
    sole_stations = [
        (0.00, 0.015), (0.08, 0.022), (0.28, 0.024),
        (0.54, 0.028), (0.76, 0.021), (0.91, 0.011), (1.00, 0.003),
    ]
    sole_pts = []
    for t, w in sole_stations:
        c = heel + fwd * (t * foot_len)
        row = []
        for u in (-1.0, -0.5, 0.0, 0.5, 1.0):
            row.append(c + lat * (u * w * H) + Vector((0.0, 0.0, 0.0055 * H)))
        sole_pts.append(row)
    # Bottom ring strictly at Z = 0.0
    bot_ring = [c + lat * (w * H) for (t, w) in sole_stations for c in [heel + fwd * (t * foot_len)]]
    bot_ring += [c - lat * (w * H) for (t, w) in reversed(sole_stations) for c in [heel + fwd * (t * foot_len)]]
    top_ring = [p.copy() for p in bot_ring]
    for p in top_ring:
        p.z = 0.0055 * H
    v_bot = [bm_strim.verts.new(p) for p in bot_ring]
    v_top = [bm_strim.verts.new(p) for p in top_ring]
    nb = len(v_bot)
    for k in range(nb):
        k1 = (k + 1) % nb
        bm_strim.faces.new((v_bot[k], v_bot[k1], v_top[k1], v_top[k]))
    bm_strim.faces.new(list(reversed(v_bot)))
    bm_strim.faces.new(v_top)

    # Rounded heel counter cuff (t = 0.0 .. 0.36)
    hc_pts = []
    for iv in range(4):
        v = iv / 3.0
        z = (0.005 + 0.056 * v) * H
        row = []
        for iu in range(9):
            u = iu / 8.0
            ang = math.pi * u  # 0 (right) -> pi/2 (heel back) -> pi (left)
            lat_off = 0.025 * H * math.cos(ang) * (1.0 - 0.12 * v)
            fwd_off = (0.044 - 0.042 * math.sin(ang)) * H
            row.append(heel + fwd * fwd_off + lat * lat_off + Vector((0.0, 0.0, z)))
        hc_pts.append(row)
    _loft_shell(bm_sab, hc_pts, closed_u=False, thickness=0.0034 * H, flip_thick=True)

    # 4 overlapping arched instep lames tapering smoothly toward pointed gothic toe
    lames = [
        (0.24, 0.44, 0.058, 0.048, 0.027, 0.028),
        (0.40, 0.60, 0.050, 0.039, 0.028, 0.026),
        (0.56, 0.76, 0.040, 0.028, 0.026, 0.022),
        (0.72, 0.90, 0.029, 0.017, 0.022, 0.014),
    ]
    for ta, tb, ha, hb, wa, wb in lames:
        lp = []
        for iv in range(3):
            tv = iv / 2.0
            t = ta + (tb - ta) * tv
            h = (ha + (hb - ha) * tv) * H
            w = (wa + (wb - wa) * tv) * H
            c = heel + fwd * (t * foot_len)
            row = []
            for iu in range(9):
                ang = math.pi * iu / 8.0  # arches from side sole over instep crest to opposite side
                x_off = w * math.cos(ang)
                z_off = 0.004 * H + h * (math.sin(ang) ** 0.78)
                row.append(c + lat * x_off + Vector((0.0, 0.0, z_off)))
            lp.append(row)
        _loft_shell(bm_sab, lp, closed_u=False, thickness=0.0032 * H, flip_thick=False)
        _sweep_tube(bm_strim, lp[-1], [0.0022 * H] * 9, segs=5)
        for iu in (1, 7):
            _add_rivet(bm_strim, lp[1][iu], lat * (-1.0 if iu == 1 else 1.0), 0.0020 * H, 0.0018 * H)

    # Pointed gothic toe cap (t = 0.86 .. 1.00)
    tc_pts = []
    for iv in range(4):
        tv = iv / 3.0
        t = 0.86 + 0.14 * tv
        h = (0.019 * (1.0 - 0.84 * tv)) * H
        w = (0.015 * (1.0 - 0.82 * tv)) * H
        c = heel + fwd * (t * foot_len)
        row = []
        for iu in range(7):
            ang = math.pi * iu / 6.0
            row.append(c + lat * (w * math.cos(ang)) + Vector((0.0, 0.0, 0.004 * H + h * math.sin(ang))))
        tc_pts.append(row)
    _loft_shell(bm_sab, tc_pts, closed_u=False, thickness=0.0028 * H, flip_thick=False)

    objs.append(_commit_obj(f"Foot_Sabaton.{side}", bm_sab, mats["primary"], f"foot.{side}", coll, clamp_floor=True))
    objs.append(_commit_obj(f"Foot_SabatonTrim.{side}", bm_strim, mats["trim"], f"foot.{side}", coll, clamp_floor=True))
    return objs


# ---------------------------------------------------------------------------
# Pipeline Entry Point
# ---------------------------------------------------------------------------

def build(spec, coll):
    H = float(spec.get("height", 1.85))
    prefix = spec.get("material_prefix", "SkeletonWarrior")
    mats = _build_materials(prefix, spec["palette"])
    J = spec["joints"]

    objs = []
    objs.extend(_build_head_and_helmet(H, mats, coll))
    objs.extend(_build_torso_and_spine(H, J, mats, coll))
    objs.extend(_build_pelvis_belt_and_tassets(H, J, mats, coll))
    for side in ("L", "R"):
        objs.extend(_build_arm_side(side, H, J, mats, coll))
        objs.extend(_build_leg_side(side, H, J, mats, coll))
    return objs