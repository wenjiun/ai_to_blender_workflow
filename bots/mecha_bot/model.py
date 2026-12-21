import math
import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

# Adjust values here if core/rig_humanoid.py expects different bone names.
BONE_MAP = {
    "hips": "hips",
    "spine": "spine",
    "chest": "chest",
    "neck": "neck",
    "head": "head",
    "shoulder_L": "shoulder.L",
    "shoulder_R": "shoulder.R",
    "upper_arm_L": "upper_arm.L",
    "upper_arm_R": "upper_arm.R",
    "lower_arm_L": "forearm.L",
    "lower_arm_R": "forearm.R",
    "hand_L": "hand.L",
    "hand_R": "hand.R",
    "upper_leg_L": "thigh.L",
    "upper_leg_R": "thigh.R",
    "lower_leg_L": "shin.L",
    "lower_leg_R": "shin.R",
    "foot_L": "foot.L",
    "foot_R": "foot.R",
    # core/rig_humanoid.py currently has no toe bones; bind toes rigidly to foot
    "toe_L": "foot.L",
    "toe_R": "foot.R",
}


# ---------------------------------------------------------------------------
# Materials (Blender 4.5 LTS + 5.x compatible)
# ---------------------------------------------------------------------------

def _get_or_create_material(
    name,
    base_rgb,
    metallic=0.0,
    roughness=0.45,
    specular=0.5,
    coat_weight=0.0,
    coat_roughness=0.18,
    emission_rgb=None,
    emission_strength=0.0,
):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)

    # Blender 5.0+ creates node trees automatically and deprecates use_nodes.
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True

    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out is None:
            out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    rgba = (float(base_rgb[0]), float(base_rgb[1]), float(base_rgb[2]), 1.0)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Roughness"].default_value = float(roughness)

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular)
    if coat_weight > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
    if emission_rgb is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (
                float(emission_rgb[0]),
                float(emission_rgb[1]),
                float(emission_rgb[2]),
                1.0,
            )
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)

    mat.diffuse_color = rgba
    return mat


def _build_materials(prefix, pal):
    return {
        "primary": _get_or_create_material(
            f"{prefix}_Primary",
            pal["primary"],
            metallic=0.10,
            roughness=0.34,
            specular=0.55,
            coat_weight=0.25,
            coat_roughness=0.18,
        ),
        "secondary": _get_or_create_material(
            f"{prefix}_Secondary",
            pal["secondary"],
            metallic=0.55,
            roughness=0.42,
            specular=0.55,
        ),
        "joint": _get_or_create_material(
            f"{prefix}_Joint",
            pal["joint"],
            metallic=0.68,
            roughness=0.48,
            specular=0.50,
        ),
        "trim": _get_or_create_material(
            f"{prefix}_Trim",
            pal["trim"],
            metallic=0.84,
            roughness=0.28,
            specular=0.65,
            coat_weight=0.15,
            coat_roughness=0.16,
        ),
        "accent": _get_or_create_material(
            f"{prefix}_Accent",
            pal["accent"],
            metallic=0.28,
            roughness=0.32,
            specular=0.55,
            coat_weight=0.30,
            coat_roughness=0.14,
        ),
        "visor": _get_or_create_material(
            f"{prefix}_Visor",
            pal["visor"],
            metallic=0.25,
            roughness=0.20,
            specular=0.70,
        ),
        "eye_glow": _get_or_create_material(
            f"{prefix}_EyeGlow",
            pal["eye_glow"],
            metallic=0.0,
            roughness=0.18,
            emission_rgb=pal["eye_glow"],
            emission_strength=1.2,
        ),
    }


# ---------------------------------------------------------------------------
# Pure-bmesh Geometry Helpers (no bpy.ops, no deprecated auto_smooth)
# ---------------------------------------------------------------------------

def _finalize_bm(bm, name, bone, mat, coll, sharp_angle_deg=42.0, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if smooth and sharp_angle_deg is not None and sharp_angle_deg < 179.0:
        thresh = math.radians(sharp_angle_deg)
        sharp_edges = [
            e for e in bm.edges
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > thresh
        ]
        if sharp_edges:
            bmesh.ops.split_edges(bm, edges=sharp_edges)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    obj["bone"] = bone
    return obj


def _superellipse_ring(cx, cy, cz, rx, ry, p=2.0, segs=16, rot=(0.0, 0.0, 0.0)):
    exp = 2.0 / max(float(p), 0.5)
    rot_m = Euler(rot, "XYZ").to_matrix()
    center = Vector((cx, cy, cz))
    pts = []
    for i in range(segs):
        theta = (2.0 * math.pi * i) / segs
        ct = math.cos(theta)
        st = math.sin(theta)
        lx = rx * math.copysign(abs(ct) ** exp, ct)
        ly = ry * math.copysign(abs(st) ** exp, st)
        pts.append(center + rot_m @ Vector((lx, ly, 0.0)))
    return pts


def _make_loft(
    name,
    rings_spec,
    bone,
    mat,
    coll,
    segs=16,
    cap_bot=True,
    cap_top=True,
    sharp_angle_deg=42.0,
):
    """rings_spec: list of (cx, cy, cz, rx, ry, p) or (cx, cy, cz, rx, ry, p, rot)."""
    bm = bmesh.new()
    bm_rings = []
    for spec in rings_spec:
        if len(spec) == 6:
            cx, cy, cz, rx, ry, p = spec
            rot = (0.0, 0.0, 0.0)
        else:
            cx, cy, cz, rx, ry, p, rot = spec
        pts = _superellipse_ring(cx, cy, cz, rx, ry, p, segs, rot)
        bm_rings.append([bm.verts.new(pt) for pt in pts])

    for r_idx in range(len(bm_rings) - 1):
        r0 = bm_rings[r_idx]
        r1 = bm_rings[r_idx + 1]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))

    if cap_bot and len(bm_rings[0]) >= 3:
        bm.faces.new(list(reversed(bm_rings[0])))
    if cap_top and len(bm_rings[-1]) >= 3:
        bm.faces.new(bm_rings[-1])

    return _finalize_bm(bm, name, bone, mat, coll, sharp_angle_deg=sharp_angle_deg)


def _make_aligned_tube(
    name,
    p0,
    p1,
    r0,
    r1,
    bone,
    mat,
    coll,
    segs=14,
    p=2.0,
    sharp_angle_deg=42.0,
    mid_ring=None,
):
    """r0/r1 may be float or (rx, ry). mid_ring=(frac, rx, ry, p) optional."""
    v0 = Vector(p0)
    v1 = Vector(p1)
    axis = v1 - v0
    length = axis.length
    if length < 1e-6:
        return None
    t = axis / length
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = t.cross(ref).normalized()
    v = t.cross(u).normalized()

    def _pair(r):
        return (r[0], r[1]) if isinstance(r, (tuple, list)) else (r, r)

    stations = [(0.0, *_pair(r0), p)]
    if mid_ring is not None:
        stations.append(mid_ring)
    stations.append((1.0, *_pair(r1), p))

    bm = bmesh.new()
    bm_rings = []
    for frac, rx, ry, pp in stations:
        exp = 2.0 / max(float(pp), 0.5)
        c = v0 + axis * frac
        ring = []
        for i in range(segs):
            th = (2.0 * math.pi * i) / segs
            ct = math.cos(th)
            st = math.sin(th)
            lx = rx * math.copysign(abs(ct) ** exp, ct)
            ly = ry * math.copysign(abs(st) ** exp, st)
            ring.append(bm.verts.new(c + u * lx + v * ly))
        bm_rings.append(ring)

    for r_idx in range(len(bm_rings) - 1):
        ra = bm_rings[r_idx]
        rb = bm_rings[r_idx + 1]
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((ra[i], ra[j], rb[j], rb[i]))

    bm.faces.new(list(reversed(bm_rings[0])))
    bm.faces.new(bm_rings[-1])
    return _finalize_bm(bm, name, bone, mat, coll, sharp_angle_deg=sharp_angle_deg)


def _make_plate(
    name,
    poly_pts,
    extrude_vec,
    bone,
    mat,
    coll,
    bevel=0.0,
    sharp_angle_deg=36.0,
):
    """Extrudes a convex polygon along extrude_vec with optional edge chamfer."""
    ev = Vector(extrude_vec)
    bm = bmesh.new()
    front = [bm.verts.new(Vector(pt)) for pt in poly_pts]
    back = [bm.verts.new(Vector(pt) + ev) for pt in poly_pts]
    n = len(poly_pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((front[i], front[j], back[j], back[i]))
    bm.faces.new(front)
    bm.faces.new(list(reversed(back)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel,
            offset_type="OFFSET",
            segments=1,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    return _finalize_bm(bm, name, bone, mat, coll, sharp_angle_deg=sharp_angle_deg)


def _make_box(
    name,
    center,
    size,
    bone,
    mat,
    coll,
    rot=(0.0, 0.0, 0.0),
    bevel=0.0,
    sharp_angle_deg=38.0,
):
    bm = bmesh.new()
    sx, sy, sz = size
    scale_m = Matrix.Diagonal((sx, sy, sz, 1.0))
    rot_m = Euler(rot, "XYZ").to_matrix().to_4x4()
    trans_m = Matrix.Translation(Vector(center))
    bmesh.ops.create_cube(bm, size=1.0, matrix=trans_m @ rot_m @ scale_m)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel,
            offset_type="OFFSET",
            segments=1,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    return _finalize_bm(bm, name, bone, mat, coll, sharp_angle_deg=sharp_angle_deg)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build(spec, coll):
    H = float(spec["height"])
    prefix = spec.get("material_prefix", "HeavyBot")
    mats = _build_materials(prefix, spec["palette"])
    j = spec["joints"]

    def w(nx, ny, nz):
        return (nx * H, ny * H, nz * H)

    def ws(v):
        return v * H

    def mirror_pts(pts, sx):
        return [(sx * p[0], p[1], p[2]) for p in pts]

    objs = []

    def add(o):
        if o is not None:
            objs.append(o)

    hips_z = j["hips_z"]
    spine_z = j["spine_z"]
    chest_z = j["chest_z"]
    neck_z = j["neck_z"]
    head_base_z = j["head_base_z"]
    head_top_z = j["head_top_z"]

    # -----------------------------------------------------------------------
    # HEAD & NECK (facing -Y; tall white antennae rise above head_top_z)
    # -----------------------------------------------------------------------
    b_neck = BONE_MAP["neck"]
    b_head = BONE_MAP["head"]

    add(_make_aligned_tube(
        f"{prefix}_Neck_Core",
        w(0.0, 0.004, neck_z - 0.010),
        w(0.0, 0.002, head_base_z + 0.016),
        ws(0.025), ws(0.022), b_neck, mats["joint"], coll, segs=12,
    ))
    add(_make_aligned_tube(
        f"{prefix}_Neck_Collar_Front",
        w(0.0, -0.018, neck_z + 0.002),
        w(0.0, -0.022, head_base_z - 0.004),
        (ws(0.017), ws(0.010)), (ws(0.013), ws(0.008)),
        b_neck, mats["joint"], coll, segs=10, p=3.0,
    ))
    for side, sx in (("L", 1.0), ("R", -1.0)):
        add(_make_plate(
            f"{prefix}_Neck_Guard_{side}",
            [w(sx * 0.028, -0.032, neck_z + 0.004),
             w(sx * 0.044, -0.010, neck_z + 0.006),
             w(sx * 0.042, 0.024, neck_z + 0.018),
             w(sx * 0.026, 0.020, neck_z + 0.030),
             w(sx * 0.024, -0.026, neck_z + 0.018)],
            w(sx * 0.009, 0.0, 0.0), b_neck, mats["primary"], coll, bevel=ws(0.002),
        ))

    # Main white cranium shell (crown stops at head_top_z - slight offset under crest)
    add(_make_loft(
        f"{prefix}_Head_Cranium",
        [
            (*w(0.0, 0.008, head_base_z + 0.018), ws(0.024), ws(0.028), 2.8),
            (*w(0.0, 0.010, head_base_z + 0.044), ws(0.032), ws(0.038), 2.6),
            (*w(0.0, 0.014, head_base_z + 0.072), ws(0.034), ws(0.042), 2.4),
            (*w(0.0, 0.014, head_base_z + 0.096), ws(0.026), ws(0.034), 2.2),
            (*w(0.0, 0.008, head_top_z - 0.012), ws(0.013), ws(0.020), 2.0),
        ],
        b_head, mats["primary"], coll, segs=16, sharp_angle_deg=44.0,
    ))

    # Pointed gold knight visor dome & forehead crown peak (top strictly at head_top_z)
    add(_make_plate(
        f"{prefix}_Head_CrownCrest",
        [w(0.0, -0.046, head_base_z + 0.088),
         w(0.0, -0.016, head_top_z),
         w(0.0, 0.028, head_top_z - 0.010),
         w(0.0, 0.012, head_base_z + 0.072),
         w(0.0, -0.038, head_base_z + 0.068)],
        w(0.012, 0.0, 0.0), b_head, mats["trim"], coll, bevel=ws(0.002),
    ))
    # Shift crown crest to be centered on X=0
    objs[-1].location.x -= ws(0.006)

    for side, sx in (("L", 1.0), ("R", -1.0)):
        # Gold angular brow visor slopes downward to a sharp beak at -Y
        add(_make_plate(
            f"{prefix}_Head_GoldVisor_{side}",
            [w(0.0, -0.066, head_base_z + 0.048),
             w(sx * 0.036, -0.040, head_base_z + 0.058),
             w(sx * 0.042, 0.002, head_base_z + 0.070),
             w(sx * 0.022, 0.004, head_base_z + 0.086),
             w(0.0, -0.042, head_base_z + 0.090)],
            w(0.0, 0.012, 0.003), b_head, mats["trim"], coll, bevel=ws(0.002),
        ))
        # White jaw & cheek plates
        add(_make_plate(
            f"{prefix}_Head_Cheek_{side}",
            [w(sx * 0.008, -0.052, head_base_z + 0.016),
             w(sx * 0.032, -0.032, head_base_z + 0.022),
             w(sx * 0.038, 0.012, head_base_z + 0.042),
             w(sx * 0.028, 0.018, head_base_z + 0.064),
             w(sx * 0.006, -0.044, head_base_z + 0.044)],
            w(-sx * 0.008, 0.008, 0.0), b_head, mats["primary"], coll, bevel=ws(0.0015),
        ))
        # Recessed dark visor & subtle optical glint beneath brow
        add(_make_plate(
            f"{prefix}_Head_VisorSlot_{side}",
            [w(sx * 0.002, -0.056, head_base_z + 0.046),
             w(sx * 0.032, -0.038, head_base_z + 0.052),
             w(sx * 0.030, -0.034, head_base_z + 0.062),
             w(sx * 0.002, -0.050, head_base_z + 0.058)],
            w(0.0, 0.014, 0.0), b_head, mats["visor"], coll,
        ))
        add(_make_plate(
            f"{prefix}_Head_EyeGlow_{side}",
            [w(sx * 0.006, -0.058, head_base_z + 0.049),
            w(sx * 0.025, -0.045, head_base_z + 0.053),
            w(sx * 0.024, -0.043, head_base_z + 0.056),
            w(sx * 0.006, -0.056, head_base_z + 0.053)],
            w(0.0, 0.005, 0.0), b_head, mats["eye_glow"], coll,
        ))
        # Blue side ear-fins & accent vents
        add(_make_plate(
            f"{prefix}_Head_BlueEar_{side}",
            [w(sx * 0.035, -0.014, head_base_z + 0.060),
             w(sx * 0.044, 0.004, head_base_z + 0.064),
             w(sx * 0.046, 0.026, head_base_z + 0.106),
             w(sx * 0.035, 0.016, head_base_z + 0.096)],
            w(-sx * 0.008, 0.0, 0.0), b_head, mats["accent"], coll, bevel=ws(0.0012),
        ))
        # Tall swept-back white V-fin antennae (tips reach z ≈ 1.062 above head_top_z)
        add(_make_plate(
            f"{prefix}_Head_Antenna_{side}",
            [w(sx * 0.034, 0.006, head_base_z + 0.072),
             w(sx * 0.044, 0.020, head_base_z + 0.088),
             w(sx * 0.052, 0.058, 1.062),
             w(sx * 0.042, 0.046, 1.044),
             w(sx * 0.032, 0.014, head_base_z + 0.092)],
            w(-sx * 0.006, 0.006, 0.0), b_head, mats["primary"], coll, bevel=ws(0.001),
        ))

    # Compact dark chin guard + rear nape cap
    add(_make_box(
        f"{prefix}_Head_Chin",
        w(0.0, -0.042, head_base_z + 0.020),
        w(0.022, 0.026, 0.024),
        b_head, mats["joint"], coll, rot=(math.radians(18), 0.0, 0.0), bevel=ws(0.002),
    ))
    add(_make_box(
        f"{prefix}_Head_NapeCap",
        w(0.0, 0.044, head_base_z + 0.040),
        w(0.046, 0.030, 0.034),
        b_head, mats["secondary"], coll, rot=(math.radians(-16), 0.0, 0.0), bevel=ws(0.002),
    ))

    # -----------------------------------------------------------------------
    # CHEST / UPPER TORSO & DORSAL BACKPACK (backpack strictly at +Y)
    # -----------------------------------------------------------------------
    b_chest = BONE_MAP["chest"]

    # Inner dark core torso
    add(_make_loft(
        f"{prefix}_Chest_Core",
        [
            (*w(0.0, 0.006, chest_z),         ws(0.056), ws(0.040), 3.2),
            (*w(0.0, 0.004, chest_z + 0.055), ws(0.076), ws(0.046), 3.4),
            (*w(0.0, 0.004, chest_z + 0.115), ws(0.086), ws(0.048), 3.4),
            (*w(0.0, 0.006, neck_z + 0.004),  ws(0.072), ws(0.044), 3.2),
        ],
        b_chest, mats["joint"], coll, segs=16,
    ))

    # Dramatic forward-jutting white chest prow carapace (-Y)
    add(_make_loft(
        f"{prefix}_Chest_ArmorShell",
        [
            (*w(0.0, -0.006, chest_z + 0.012), ws(0.054), ws(0.038), 3.2),
            (*w(0.0, -0.008, chest_z + 0.056), ws(0.080), ws(0.044), 3.4),
            (*w(0.0, -0.010, chest_z + 0.100), ws(0.086), ws(0.042), 3.4),
            (*w(0.0, -0.006, chest_z + 0.142), ws(0.078), ws(0.038), 3.2),
        ],
        b_chest, mats["primary"], coll, segs=16, sharp_angle_deg=38.0,
    ))

    # Sharp front prow nose plate peaking around y = -0.106
    for side, sx in (("L", 1.0), ("R", -1.0)):
        add(_make_plate(
            f"{prefix}_Chest_Prow_{side}",
            [w(0.0, -0.106, chest_z + 0.094),
             w(sx * 0.086, -0.054, chest_z + 0.096),
             w(sx * 0.074, -0.036, chest_z + 0.036),
             w(0.0, -0.068, chest_z + 0.002)],
            w(0.0, 0.034, 0.008), b_chest, mats["primary"], coll, bevel=ws(0.003),
        ))
        # Gold clavicle yoke & chest upper band
        add(_make_plate(
            f"{prefix}_Chest_GoldYoke_{side}",
            [w(sx * 0.018, -0.094, chest_z + 0.108),
             w(sx * 0.096, -0.044, chest_z + 0.118),
             w(sx * 0.102, 0.018, neck_z + 0.004),
             w(sx * 0.040, 0.026, neck_z + 0.012),
             w(sx * 0.020, -0.058, neck_z - 0.004)],
            w(0.0, 0.014, -0.018), b_chest, mats["trim"], coll, bevel=ws(0.0025),
        ))
        # Blue collarbone accent wedge & side flank blue vent
        add(_make_plate(
            f"{prefix}_Chest_BlueCollar_{side}",
            [w(sx * 0.020, -0.074, chest_z + 0.128),
             w(sx * 0.074, -0.040, chest_z + 0.132),
             w(sx * 0.068, -0.014, neck_z + 0.010),
             w(sx * 0.020, -0.038, neck_z + 0.006)],
            w(0.0, 0.008, -0.010), b_chest, mats["accent"], coll, bevel=ws(0.0015),
        ))
        add(_make_plate(
            f"{prefix}_Chest_BlueFlank_{side}",
            [w(sx * 0.056, -0.062, chest_z + 0.028),
             w(sx * 0.094, -0.018, chest_z + 0.044),
             w(sx * 0.090, 0.012, chest_z + 0.068),
             w(sx * 0.050, -0.042, chest_z + 0.048)],
            w(-sx * 0.010, 0.012, 0.0), b_chest, mats["accent"], coll, bevel=ws(0.0015),
        ))

    # Central sternum blade tip
    add(_make_plate(
        f"{prefix}_Chest_Sternum",
        [w(-0.020, -0.074, chest_z + 0.044),
         w(0.020, -0.074, chest_z + 0.044),
         w(0.0, -0.066, chest_z - 0.008)],
        w(0.0, 0.024, 0.006), b_chest, mats["primary"], coll, bevel=ws(0.002),
    ))

    # Dorsal Backpack Core (+Y)
    add(_make_loft(
        f"{prefix}_Backpack_Core",
        [
            (*w(0.0, 0.088, chest_z + 0.002), ws(0.044), ws(0.034), 3.8),
            (*w(0.0, 0.094, chest_z + 0.062), ws(0.054), ws(0.038), 3.8),
            (*w(0.0, 0.090, chest_z + 0.132), ws(0.050), ws(0.036), 3.6),
            (*w(0.0, 0.078, neck_z - 0.004), ws(0.038), ws(0.026), 3.2),
        ],
        b_chest, mats["secondary"], coll, segs=12, sharp_angle_deg=35.0,
    ))
    add(_make_box(
        f"{prefix}_Backpack_UpperSpine",
        w(0.0, 0.118, chest_z + 0.095),
        w(0.046, 0.028, 0.082),
        b_chest, mats["joint"], coll, rot=(math.radians(-10), 0.0, 0.0), bevel=ws(0.003),
    ))

    for side, sx in (("L", 1.0), ("R", -1.0)):
        # Dorsal thruster nozzles under backpack core
        add(_make_aligned_tube(
            f"{prefix}_Backpack_Nozzle_{side}",
            w(sx * 0.028, 0.096, chest_z + 0.026),
            w(sx * 0.032, 0.112, chest_z - 0.012),
            ws(0.015), ws(0.019), b_chest, mats["joint"], coll, segs=10,
        ))
        # Twin dorsal white/brown stabilizer pylons flanking backpack
        add(_make_plate(
            f"{prefix}_Backpack_Pylon_{side}",
            [w(sx * 0.054, 0.084, chest_z + 0.068),
             w(sx * 0.076, 0.104, chest_z + 0.078),
             w(sx * 0.094, 0.156, 0.902),
             w(sx * 0.070, 0.144, 0.906),
             w(sx * 0.052, 0.098, chest_z + 0.120)],
            w(sx * 0.016, 0.008, 0.0), b_chest, mats["primary"], coll, bevel=ws(0.0025),
        ))
        add(_make_plate(
            f"{prefix}_Backpack_PylonCore_{side}",
            [w(sx * 0.060, 0.096, chest_z + 0.082),
             w(sx * 0.074, 0.112, chest_z + 0.090),
             w(sx * 0.086, 0.152, 0.892),
             w(sx * 0.074, 0.142, 0.894)],
            w(sx * 0.009, 0.005, 0.0), b_chest, mats["secondary"], coll,
        ))
        # Upper swept gold wing-blade (reaches y ≈ +0.228, z ≈ 0.908)
        add(_make_plate(
            f"{prefix}_Backpack_GoldWingUp_{side}",
            [w(sx * 0.052, 0.108, chest_z + 0.084),
             w(sx * 0.078, 0.126, chest_z + 0.062),
             w(sx * 0.158, 0.228, 0.888),
             w(sx * 0.140, 0.222, 0.908),
             w(sx * 0.054, 0.116, chest_z + 0.118)],
            w(sx * 0.012, 0.004, 0.0), b_chest, mats["trim"], coll, bevel=ws(0.002),
        ))
        # Lower shorter gold rear stabilizer vane
        add(_make_plate(
            f"{prefix}_Backpack_GoldWingLow_{side}",
            [w(sx * 0.048, 0.104, chest_z + 0.064),
             w(sx * 0.132, 0.194, chest_z + 0.016),
             w(sx * 0.124, 0.184, chest_z + 0.002),
             w(sx * 0.048, 0.098, chest_z + 0.036)],
            w(sx * 0.010, 0.004, 0.0), b_chest, mats["trim"], coll, bevel=ws(0.0018),
        ))

    # -----------------------------------------------------------------------
    # WAIST / SPINE (narrow pinched dark charcoal mechanical abdomen)
    # -----------------------------------------------------------------------
    b_spine = BONE_MAP["spine"]
    add(_make_loft(
        f"{prefix}_Spine_Abdomen",
        [
            (*w(0.0, 0.000, spine_z - 0.012), ws(0.056), ws(0.046), 3.0),
            (*w(0.0, -0.004, spine_z + 0.028), ws(0.048), ws(0.042), 2.8),
            (*w(0.0, -0.002, chest_z + 0.012), ws(0.056), ws(0.046), 3.2),
        ],
        b_spine, mats["joint"], coll, segs=14,
    ))
    # Two layered armored front ab-plates (-Y) and rear spine blocks (+Y)
    for i, zf in enumerate((spine_z + 0.018, spine_z + 0.046)):
        add(_make_box(
            f"{prefix}_Spine_AbPlate_{i}",
            w(0.0, -0.042, zf),
            w(0.072 - i * 0.004, 0.020, 0.022),
            b_spine, mats["joint"], coll, rot=(math.radians(10 - i * 6), 0.0, 0.0),
            bevel=ws(0.0025),
        ))
    add(_make_box(
        f"{prefix}_Spine_BackColumn",
        w(0.0, 0.042, spine_z + 0.034),
        w(0.052, 0.026, 0.068),
        b_spine, mats["secondary"], coll, bevel=ws(0.0025),
    ))

    # -----------------------------------------------------------------------
    # PELVIS / HIPS & SKIRTS
    # -----------------------------------------------------------------------
    b_hips = BONE_MAP["hips"]
    add(_make_loft(
        f"{prefix}_Hips_Core",
        [
            (*w(0.0, 0.000, hips_z - 0.028), ws(0.056), ws(0.046), 3.2),
            (*w(0.0, 0.000, hips_z + 0.022), ws(0.078), ws(0.056), 3.4),
            (*w(0.0, 0.002, spine_z + 0.006), ws(0.070), ws(0.050), 3.4),
        ],
        b_hips, mats["joint"], coll, segs=14,
    ))
    # Central pointed white codpiece (-Y)
    add(_make_plate(
        f"{prefix}_Hips_Codpiece",
        [w(-0.026, -0.060, spine_z - 0.004),
         w(0.026, -0.060, spine_z - 0.004),
         w(0.018, -0.064, hips_z - 0.004),
         w(0.0, -0.052, hips_z - 0.046),
         w(-0.018, -0.064, hips_z - 0.004)],
        w(0.0, 0.048, 0.006), b_hips, mats["primary"], coll, bevel=ws(0.0025),
    ))
    add(_make_box(
        f"{prefix}_Hips_RearBridge",
        w(0.0, 0.052, hips_z + 0.018),
        w(0.040, 0.036, 0.070),
        b_hips, mats["secondary"], coll, bevel=ws(0.0025),
    ))

    for side, sx in (("L", 1.0), ("R", -1.0)):
        # Swept front white hip skirt plates (-Y)
        add(_make_plate(
            f"{prefix}_Hips_FrontSkirt_{side}",
            [w(sx * 0.024, -0.058, spine_z - 0.002),
             w(sx * 0.088, -0.040, spine_z + 0.008),
             w(sx * 0.098, -0.032, hips_z - 0.036),
             w(sx * 0.052, -0.058, hips_z - 0.056),
             w(sx * 0.020, -0.062, hips_z - 0.008)],
            w(0.0, 0.018, 0.0), b_hips, mats["primary"], coll, bevel=ws(0.0025),
        ))
        # Wide flared side hip armor blades overhanging upper thighs
        add(_make_plate(
            f"{prefix}_Hips_SideSkirt_{side}",
            [w(sx * 0.082, -0.044, spine_z + 0.010),
             w(sx * 0.112, -0.012, hips_z + 0.016),
             w(sx * 0.118, 0.030, hips_z - 0.068),
             w(sx * 0.092, 0.064, hips_z - 0.016),
             w(sx * 0.076, 0.036, spine_z + 0.004)],
            w(-sx * 0.018, 0.0, 0.0), b_hips, mats["primary"], coll, bevel=ws(0.0025),
        ))
        # Rear contoured buttock armor plates (+Y)
        add(_make_plate(
            f"{prefix}_Hips_BackArmor_{side}",
            [w(sx * 0.018, 0.068, spine_z - 0.002),
             w(sx * 0.080, 0.054, spine_z + 0.004),
             w(sx * 0.086, 0.052, hips_z - 0.032),
             w(sx * 0.046, 0.062, hips_z - 0.046),
             w(sx * 0.016, 0.064, hips_z - 0.006)],
            w(0.0, -0.022, 0.0), b_hips, mats["primary"], coll, bevel=ws(0.0025),
        ))
        # Hip dark ball-joint link across pelvis to thigh pivot
        add(_make_aligned_tube(
            f"{prefix}_Hips_Axle_{side}",
            w(0.0, 0.0, hips_z),
            w(sx * j["hip"][0], j["hip"][1], j["hip"][2]),
            ws(0.022), ws(0.024), b_hips, mats["joint"], coll, segs=12,
        ))

    # -----------------------------------------------------------------------
    # SHOULDERS (ASYMMETRICAL: .L oversized winged pauldron, .R compact dome)
    # -----------------------------------------------------------------------
    sr_x, sr_y, sr_z = j["shoulder_root"]
    sh_x, sh_y, sh_z = j["shoulder"]

    # Clavicle inner joint mounts (both sides)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        b_sh = BONE_MAP[f"shoulder_{side}"]
        add(_make_aligned_tube(
            f"{prefix}_Shoulder_Clavicle_{side}",
            w(sx * sr_x, sr_y, sr_z),
            w(sx * sh_x, sh_y, sh_z),
            ws(0.026), ws(0.028), b_sh, mats["joint"], coll, segs=12,
        ))

    # RIGHT shoulder (.R, -X): compact rounded white dome + gold lower cuff
    b_sh_r = BONE_MAP["shoulder_R"]
    add(_make_loft(
        f"{prefix}_Shoulder_R_Dome",
        [
            (*w(-sh_x - 0.004, sh_y, sh_z - 0.026), ws(0.050), ws(0.058), 2.5),
            (*w(-sh_x - 0.002, sh_y, sh_z + 0.014), ws(0.056), ws(0.062), 2.2),
            (*w(-sh_x + 0.012, sh_y, sh_z + 0.052), ws(0.044), ws(0.048), 2.2),
            (*w(-sh_x + 0.026, sh_y, sh_z + 0.066), ws(0.022), ws(0.028), 2.0),
        ],
        b_sh_r, mats["primary"], coll, segs=16, sharp_angle_deg=44.0,
    ))
    add(_make_loft(
        f"{prefix}_Shoulder_R_GoldCuff",
        [
            (*w(-sh_x - 0.014, sh_y, sh_z - 0.036), ws(0.054), ws(0.060), 2.8,
             (0.0, math.radians(-10), 0.0)),
            (*w(-sh_x - 0.008, sh_y, sh_z - 0.006), ws(0.058), ws(0.064), 2.6,
             (0.0, math.radians(-8), 0.0)),
        ],
        b_sh_r, mats["trim"], coll, segs=16, sharp_angle_deg=40.0,
    ))
    add(_make_loft(
        f"{prefix}_Shoulder_R_BlueTrim",
        [
            (*w(-sh_x - 0.016, sh_y, sh_z - 0.044), ws(0.052), ws(0.058), 2.8,
             (0.0, math.radians(-10), 0.0)),
            (*w(-sh_x - 0.013, sh_y, sh_z - 0.034), ws(0.055), ws(0.061), 2.8,
             (0.0, math.radians(-10), 0.0)),
        ],
        b_sh_r, mats["accent"], coll, segs=16, sharp_angle_deg=40.0,
    ))

    # LEFT shoulder (.L, +X): oversized stepped white pauldron + gold wing + crest
    b_sh_l = BONE_MAP["shoulder_L"]
    add(_make_loft(
        f"{prefix}_Shoulder_L_InnerMount",
        [
            (*w(sh_x + 0.008, sh_y, sh_z - 0.030), ws(0.054), ws(0.060), 3.0),
            (*w(sh_x + 0.014, sh_y, sh_z + 0.018), ws(0.058), ws(0.062), 3.0),
        ],
        b_sh_l, mats["secondary"], coll, segs=14,
    ))
    # Wide stepped white upper carapace
    add(_make_plate(
        f"{prefix}_Shoulder_L_UpperPlate",
        [w(sh_x - 0.032, -0.056, sh_z + 0.060),
         w(sh_x + 0.022, -0.064, sh_z + 0.046),
         w(sh_x + 0.088, -0.054, sh_z + 0.010),
         w(sh_x + 0.088, 0.054, sh_z + 0.010),
         w(sh_x + 0.022, 0.064, sh_z + 0.046),
         w(sh_x - 0.032, 0.056, sh_z + 0.060)],
        w(0.0, 0.0, -0.022), b_sh_l, mats["primary"], coll, bevel=ws(0.004),
    ))
    # Broad flared lower gold winged skirt flange (reaches x ≈ +0.252)
    add(_make_plate(
        f"{prefix}_Shoulder_L_GoldWing",
        [w(sh_x - 0.014, -0.060, sh_z + 0.012),
         w(sh_x + 0.122, -0.048, sh_z - 0.032),
         w(sh_x + 0.122, 0.048, sh_z - 0.032),
         w(sh_x - 0.014, 0.060, sh_z + 0.012)],
        w(0.0, 0.0, -0.016), b_sh_l, mats["trim"], coll, bevel=ws(0.003),
    ))
    # Subtle blue collar edge under left shoulder inner mount
    add(_make_box(
        f"{prefix}_Shoulder_L_BlueTrim",
        w(sh_x + 0.006, sh_y, sh_z - 0.032),
        w(0.094, 0.118, 0.012),
        b_sh_l, mats["accent"], coll, rot=(0.0, math.radians(14), 0.0), bevel=ws(0.0018),
    ))
    # Raised gold winged crest emblem sculpted on top of left pauldron carapace
    add(_make_box(
        f"{prefix}_Shoulder_L_EmblemCore",
        w(sh_x + 0.044, sh_y, sh_z + 0.044),
        w(0.022, 0.018, 0.009),
        b_sh_l, mats["trim"], coll, rot=(0.0, math.radians(26), 0.0), bevel=ws(0.0015),
    ))
    for fy in (-1.0, 1.0):
        add(_make_plate(
            f"{prefix}_Shoulder_L_EmblemWing_{'F' if fy < 0 else 'B'}",
            [w(sh_x + 0.042, sh_y + fy * 0.006, sh_z + 0.046),
             w(sh_x + 0.056, sh_y + fy * 0.034, sh_z + 0.038),
             w(sh_x + 0.032, sh_y + fy * 0.040, sh_z + 0.048),
             w(sh_x + 0.028, sh_y + fy * 0.008, sh_z + 0.052)],
            w(0.0, 0.0, -0.006), b_sh_l, mats["trim"], coll, bevel=ws(0.001),
        ))

    # -----------------------------------------------------------------------
    # ARMS & HANDS (symmetrical A-pose; forearm vambrace + gold lower cuff)
    # -----------------------------------------------------------------------
    el_x, el_y, el_z = j["elbow"]
    wr_x, wr_y, wr_z = j["wrist"]
    hto_x, hto_y, hto_z = j["hand_tip_offset"]

    for side, sx in (("L", 1.0), ("R", -1.0)):
        b_ua = BONE_MAP[f"upper_arm_{side}"]
        b_la = BONE_MAP[f"lower_arm_{side}"]
        b_hd = BONE_MAP[f"hand_{side}"]

        p_sh = w(sx * sh_x, sh_y, sh_z)
        p_el = w(sx * el_x, el_y, el_z)
        p_wr = w(sx * wr_x, wr_y, wr_z)

        # Upper arm inner core + sculpted white bicep sleeve
        add(_make_aligned_tube(
            f"{prefix}_UpperArm_Core_{side}",
            p_sh, p_el, ws(0.026), ws(0.022),
            b_ua, mats["joint"], coll, segs=12,
        ))
        ua_mid0 = Vector(p_sh).lerp(Vector(p_el), 0.24)
        ua_mid1 = Vector(p_sh).lerp(Vector(p_el), 0.86)
        add(_make_aligned_tube(
            f"{prefix}_UpperArm_Armor_{side}",
            ua_mid0, ua_mid1,
            (ws(0.032), ws(0.036)), (ws(0.027), ws(0.031)),
            b_ua, mats["primary"], coll, segs=12, p=3.2,
            mid_ring=(0.45, ws(0.034), ws(0.039), 3.2),
        ))

        # Elbow dark bronze hinge drum
        add(_make_aligned_tube(
            f"{prefix}_Elbow_Drum_{side}",
            w(sx * (el_x - 0.020), el_y, el_z),
            w(sx * (el_x + 0.022), el_y, el_z),
            ws(0.023), ws(0.023), b_la, mats["secondary"], coll, segs=12,
        ))

        # Forearm core + white bowed outer vambrace + gold lower cuff
        add(_make_aligned_tube(
            f"{prefix}_Forearm_Core_{side}",
            p_el, p_wr, ws(0.021), ws(0.017),
            b_la, mats["joint"], coll, segs=12,
        ))
        fa_0 = Vector(p_el).lerp(Vector(p_wr), 0.06)
        fa_1 = Vector(p_el).lerp(Vector(p_wr), 0.90)
        add(_make_aligned_tube(
            f"{prefix}_Forearm_WhiteShell_{side}",
            fa_0, fa_1,
            (ws(0.028), ws(0.030)), (ws(0.022), ws(0.024)),
            b_la, mats["primary"], coll, segs=12, p=3.4,
            mid_ring=(0.42, ws(0.035), ws(0.036), 3.4),
        ))
        # Outer white tapered vambrace fin
        add(_make_plate(
            f"{prefix}_Forearm_Fin_{side}",
            [w(sx * (el_x + 0.016), el_y - 0.016, el_z - 0.012),
             w(sx * (el_x + 0.036), el_y + 0.004, el_z - 0.048),
             w(sx * (wr_x + 0.020), wr_y + 0.014, wr_z + 0.026),
             w(sx * (wr_x + 0.008), wr_y - 0.018, wr_z + 0.018)],
            w(-sx * 0.010, 0.0, 0.0), b_la, mats["primary"], coll, bevel=ws(0.002),
        ))
        # Gold diagonal lower gauntlet cuff
        gc_0 = Vector(p_el).lerp(Vector(p_wr), 0.44)
        gc_1 = Vector(p_el).lerp(Vector(p_wr), 0.92)
        add(_make_aligned_tube(
            f"{prefix}_Forearm_GoldCuff_{side}",
            gc_0, gc_1,
            (ws(0.033), ws(0.034)), (ws(0.024), ws(0.026)),
            b_la, mats["trim"], coll, segs=12, p=3.4,
        ))

        # Hand: dark palm block + white dorsal plate + 4 curled fingers + thumb
        p_hand_c = w(sx * (wr_x + 0.001), wr_y - 0.002, wr_z - 0.028)
        add(_make_box(
            f"{prefix}_Hand_Palm_{side}",
            p_hand_c, w(0.022, 0.042, 0.044),
            b_hd, mats["joint"], coll, bevel=ws(0.0025),
        ))
        add(_make_box(
            f"{prefix}_Hand_BackPlate_{side}",
            w(sx * (wr_x + 0.011), wr_y - 0.001, wr_z - 0.022),
            w(0.010, 0.038, 0.034),
            b_hd, mats["primary"], coll, bevel=ws(0.002),
        ))
        # Thumb (-Y edge)
        add(_make_aligned_tube(
            f"{prefix}_Hand_Thumb_{side}",
            w(sx * (wr_x - 0.004), wr_y - 0.020, wr_z - 0.018),
            w(sx * (wr_x - 0.012), wr_y - 0.028, wr_z - 0.048),
            ws(0.0065), ws(0.0045), b_hd, mats["joint"], coll, segs=8,
        ))
        # 4 articulated slightly curled fingers terminating near wrist + hand_tip_offset
        finger_ys = (-0.015, -0.005, 0.005, 0.015)
        finger_lens = (0.074, 0.078, 0.074, 0.064)
        for fi, (fy, flen) in enumerate(zip(finger_ys, finger_lens)):
            knuckle = w(sx * (wr_x + 0.002), wr_y + fy, wr_z - 0.046)
            mid_j = w(sx * (wr_x + 0.001 + hto_x * 0.4), wr_y + fy - 0.003,
                      wr_z - 0.046 - (flen - 0.046) * 0.55)
            tip = w(sx * (wr_x + hto_x - 0.008), wr_y + fy + hto_y,
                    wr_z - flen)
            add(_make_aligned_tube(
                f"{prefix}_Hand_Finger{fi}a_{side}",
                knuckle, mid_j, ws(0.0052), ws(0.0044),
                b_hd, mats["joint"], coll, segs=6,
            ))
            add(_make_aligned_tube(
                f"{prefix}_Hand_Finger{fi}b_{side}",
                mid_j, tip, ws(0.0044), ws(0.0032),
                b_hd, mats["joint"], coll, segs=6,
            ))

    # -----------------------------------------------------------------------
    # LEGS, CALF THRUSTER PODS, FEET & TOES (soles strictly at Z = 0.0)
    # -----------------------------------------------------------------------
    hp_x, hp_y, hp_z = j["hip"]
    kn_x, kn_y, kn_z = j["knee"]
    ak_x, ak_y, ak_z = j["ankle"]
    to_x, to_y, to_z = j["toe"]

    for side, sx in (("L", 1.0), ("R", -1.0)):
        b_ul = BONE_MAP[f"upper_leg_{side}"]
        b_ll = BONE_MAP[f"lower_leg_{side}"]
        b_ft = BONE_MAP[f"foot_{side}"]
        b_to = BONE_MAP[f"toe_{side}"]

        p_hp = w(sx * hp_x, hp_y, hp_z)
        p_kn = w(sx * kn_x, kn_y, kn_z)
        p_ak = w(sx * ak_x, ak_y, ak_z)

        # Thigh inner frame + sculpted white armored teardrop shell
        add(_make_aligned_tube(
            f"{prefix}_Thigh_Core_{side}",
            p_hp, p_kn, ws(0.030), ws(0.025),
            b_ul, mats["joint"], coll, segs=12,
        ))
        th0 = Vector(p_hp).lerp(Vector(p_kn), 0.10)
        th1 = Vector(p_hp).lerp(Vector(p_kn), 0.90)
        add(_make_aligned_tube(
            f"{prefix}_Thigh_Armor_{side}",
            th0, th1,
            (ws(0.044), ws(0.050)), (ws(0.030), ws(0.036)),
            b_ul, mats["primary"], coll, segs=14, p=3.0,
            mid_ring=(0.35, ws(0.048), ws(0.056), 3.0),
        ))
        # Dark bronze rear thigh armor + subtle blue outer vent strip
        add(_make_box(
            f"{prefix}_Thigh_RearPlate_{side}",
            w(sx * (hp_x + kn_x) * 0.5, 0.044, (hp_z + kn_z) * 0.5 + 0.015),
            w(0.048, 0.024, 0.142),
            b_ul, mats["secondary"], coll,
            rot=(math.radians(-4), math.radians(sx * -7.5), 0.0),
            bevel=ws(0.003),
        ))
        add(_make_box(
            f"{prefix}_Thigh_BlueAccent_{side}",
            w(sx * (hp_x + 0.048), -0.004, hp_z - 0.118),
            w(0.008, 0.018, 0.056),
            b_ul, mats["accent"], coll,
            rot=(0.0, math.radians(sx * -7.5), 0.0), bevel=ws(0.0012),
        ))

        # Knee drum pivot + recessed gold outer bolt cap
        add(_make_aligned_tube(
            f"{prefix}_Knee_Drum_{side}",
            w(sx * (kn_x - 0.030), kn_y, kn_z),
            w(sx * (kn_x + 0.034), kn_y, kn_z),
            ws(0.028), ws(0.028), b_ll, mats["secondary"], coll, segs=14,
        ))
        add(_make_aligned_tube(
            f"{prefix}_Knee_GoldBolt_{side}",
            w(sx * (kn_x + 0.032), kn_y, kn_z),
            w(sx * (kn_x + 0.040), kn_y, kn_z),
            ws(0.012), ws(0.010), b_ll, mats["trim"], coll, segs=10,
        ))

        # Lower leg / shin core & sleek tapered white shin blade
        add(_make_aligned_tube(
            f"{prefix}_Shin_Core_{side}",
            p_kn, p_ak, ws(0.025), ws(0.020),
            b_ll, mats["joint"], coll, segs=12,
        ))
        add(_make_aligned_tube(
            f"{prefix}_Shin_WhiteArmor_{side}",
            w(sx * kn_x, kn_y - 0.012, kn_z - 0.006),
            w(sx * ak_x, ak_y - 0.012, ak_z + 0.014),
            (ws(0.038), ws(0.044)), (ws(0.028), ws(0.034)),
            b_ll, mats["primary"], coll, segs=14, p=3.3,
            mid_ring=(0.32, ws(0.044), ws(0.048), 3.4),
        ))
        # Sharp forward-rising white knee shield crest (-Y)
        add(_make_plate(
            f"{prefix}_Knee_Shield_{side}",
            [w(sx * (kn_x - 0.026), kn_y - 0.036, kn_z - 0.032),
             w(sx * (kn_x + 0.026), kn_y - 0.036, kn_z - 0.032),
             w(sx * (kn_x + 0.032), kn_y - 0.046, kn_z + 0.014),
             w(sx * kn_x, kn_y - 0.056, kn_z + 0.042),
             w(sx * (kn_x - 0.032), kn_y - 0.046, kn_z + 0.014)],
            w(0.0, 0.028, -0.006), b_ll, mats["primary"], coll, bevel=ws(0.0025),
        ))

        # Signature diagonal dark brown-bronze rear calf thruster pod (+Y)
        add(_make_plate(
            f"{prefix}_Calf_Pod_{side}",
            [w(sx * (kn_x + 0.016), kn_y + 0.018, kn_z - 0.022),
             w(sx * (kn_x + 0.024), kn_y + 0.078, kn_z - 0.030),
             w(sx * (kn_x + 0.028), kn_y + 0.106, kn_z - 0.076),
             w(sx * (ak_x - 0.004), ak_y + 0.068, kn_z - 0.130),
             w(sx * (ak_x - 0.008), kn_y + 0.018, kn_z - 0.118)],
            w(-sx * 0.036, 0.0, 0.0), b_ll, mats["secondary"], coll, bevel=ws(0.004),
        ))
        # Subtle recessed vent slats on outer flank of calf pod
        for vi in range(3):
            add(_make_box(
                f"{prefix}_Calf_Vent{vi}_{side}",
                w(sx * (kn_x + 0.026 + vi * 0.001),
                  kn_y + 0.064 + vi * 0.006,
                  kn_z - 0.048 - vi * 0.012),
                w(0.006, 0.024, 0.006),
                b_ll, mats["joint"], coll,
                rot=(math.radians(-22), 0.0, 0.0),
            ))
        # Rear lower bronze tendon strut connecting calf pod down to heel
        add(_make_aligned_tube(
            f"{prefix}_Calf_Strut_{side}",
            w(sx * (ak_x - 0.004), ak_y + 0.052, kn_z - 0.116),
            w(sx * ak_x, ak_y + 0.030, ak_z - 0.026),
            (ws(0.019), ws(0.022)), (ws(0.016), ws(0.018)),
            b_ll, mats["secondary"], coll, segs=10, p=3.4,
        ))

        # Flared white triangular ankle cuff + tiny rear ankle fin
        add(_make_plate(
            f"{prefix}_Ankle_FrontCuff_{side}",
            [w(sx * (ak_x - 0.034), ak_y - 0.026, ak_z + 0.048),
             w(sx * (ak_x + 0.034), ak_y - 0.026, ak_z + 0.048),
             w(sx * (ak_x + 0.042), ak_y - 0.034, ak_z - 0.026),
             w(sx * (ak_x - 0.042), ak_y - 0.034, ak_z - 0.026)],
            w(0.0, 0.018, 0.0), b_ll, mats["primary"], coll, bevel=ws(0.002),
        ))
        add(_make_plate(
            f"{prefix}_Ankle_RearFin_{side}",
            [w(sx * (ak_x + 0.014), ak_y + 0.026, ak_z + 0.034),
             w(sx * (ak_x + 0.014), ak_y + 0.052, ak_z + 0.006),
             w(sx * (ak_x + 0.014), ak_y + 0.034, ak_z - 0.016),
             w(sx * (ak_x + 0.014), ak_y + 0.018, ak_z + 0.006)],
            w(-sx * 0.028, 0.0, 0.0), b_ll, mats["primary"], coll, bevel=ws(0.0018),
        ))

        # Foot: blue ankle wedge + raised brown block heel resting STRICTLY on Z = 0.0
        add(_make_box(
            f"{prefix}_Foot_BlueAnkleWedge_{side}",
            w(sx * ak_x, ak_y - 0.012, ak_z - 0.012),
            w(0.040, 0.044, 0.030),
            b_ft, mats["accent"], coll,
            rot=(math.radians(16), 0.0, math.radians(sx * -8)),
            bevel=ws(0.0018),
        ))
        add(_make_loft(
            f"{prefix}_Foot_HeelBlock_{side}",
            [
                (*w(sx * ak_x, ak_y + 0.018, 0.000), ws(0.024), ws(0.030), 3.6,
                 (0.0, 0.0, math.radians(sx * -8))),
                (*w(sx * ak_x, ak_y + 0.016, 0.022), ws(0.025), ws(0.028), 3.6,
                 (0.0, 0.0, math.radians(sx * -8))),
                (*w(sx * ak_x, ak_y + 0.010, ak_z - 0.016), ws(0.024), ws(0.026), 3.4,
                 (0.0, 0.0, math.radians(sx * -8))),
            ],
            b_ft, mats["secondary"], coll, segs=12, sharp_angle_deg=36.0,
        ))
        # Mid-arch dark sole connector spanning slightly raised instep
        add(_make_box(
            f"{prefix}_Foot_Instep_{side}",
            w(sx * (ak_x + to_x) * 0.5, (ak_y + to_y) * 0.5 + 0.018, 0.026),
            w(0.034, 0.056, 0.026),
            b_ft, mats["secondary"], coll,
            rot=(math.radians(14), 0.0, math.radians(sx * -8)),
            bevel=ws(0.002),
        ))

        # Forefoot / Toe blade resting STRICTLY on Z = 0.000
        yaw = math.radians(sx * -8.0)
        add(_make_loft(
            f"{prefix}_Toe_WhiteBlade_{side}",
            [
                (*w(sx * to_x, to_y + 0.032, 0.000), ws(0.028), ws(0.040), 3.6, (0.0, 0.0, yaw)),
                (*w(sx * to_x, to_y + 0.028, 0.014), ws(0.027), ws(0.040), 3.4, (0.0, 0.0, yaw)),
                (*w(sx * (ak_x * 0.4 + to_x * 0.6), to_y + 0.046, 0.036),
                 ws(0.022), ws(0.030), 3.0, (0.0, 0.0, yaw)),
            ],
            b_to, mats["primary"], coll, segs=12, sharp_angle_deg=36.0,
        ))
        # Pointed white forefoot tip wedge sitting strictly on Z = 0.000
        add(_make_plate(
            f"{prefix}_Toe_TipWedge_{side}",
            [w(sx * (to_x - 0.024), to_y + 0.004, 0.000),
             w(sx * (to_x + 0.024), to_y + 0.004, 0.000),
             w(sx * (to_x + 0.012), to_y - 0.014, 0.000),
             w(sx * (to_x - 0.012), to_y - 0.014, 0.000)],
            w(0.0, 0.018, 0.018), b_to, mats["primary"], coll, bevel=ws(0.0012),
        ))

    # Final safety ground clamp (only adjusts if numeric precision drifted off 0.0)
    min_z = min(
        (obj.matrix_world @ v.co).z
        for obj in objs
        if obj.type == "MESH" and obj.get("bone") in (
            BONE_MAP["foot_L"], BONE_MAP["foot_R"],
            BONE_MAP["toe_L"], BONE_MAP["toe_R"],
        )
        for v in obj.data.vertices
    )
    if abs(min_z) > 1e-6:
        for obj in objs:
            obj.location.z -= min_z

    return objs