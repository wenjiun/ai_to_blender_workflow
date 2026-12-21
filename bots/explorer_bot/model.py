"""
Explorer Bot geometry module.
Contract: defines build(spec, coll) -> list[bpy.types.Object] with every mesh
tagged via tag_bone(obj, bone_name, ALL_HUMANOID_BONES).
"""

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.mesh_helpers import (
    create_curved_strap,
    create_cylinder,
    create_limb_segment,
    create_sphere,
    create_super_loft,
    finish_mesh_obj,
    make_material,
    side_vec,
    super_xy,
    tag_bone,
)
from core.rig_humanoid import ALL_HUMANOID_BONES


def build(spec: dict, coll: bpy.types.Collection) -> list[bpy.types.Object]:
    """Build the Explorer Bot aligned with Z=0 soles, Z=height crown, facing -Y."""
    s = float(spec["height"])
    j = spec["joints"]
    pal = spec["palette"]
    pfx = spec.get("material_prefix", spec["name"])

    objs: list[bpy.types.Object] = []

    def add(obj: bpy.types.Object, bone_name: str) -> None:
        tag_bone(obj, bone_name, ALL_HUMANOID_BONES)
        objs.append(obj)

    mat_white = make_material(f"{pfx}_OffWhite", tuple(pal["primary"]), roughness=0.36, coat=0.22)
    mat_slate = make_material(f"{pfx}_Slate", tuple(pal["secondary"]), roughness=0.45, metallic=0.18)
    mat_dark = make_material(f"{pfx}_Charcoal", tuple(pal["joint"]), roughness=0.50, metallic=0.35)
    mat_teal = make_material(f"{pfx}_Teal", tuple(pal["trim"]), roughness=0.35, coat=0.25)
    mat_orange = make_material(f"{pfx}_Orange", tuple(pal["accent"]), roughness=0.36, coat=0.20)
    mat_visor = make_material(f"{pfx}_Visor", tuple(pal["visor"]), roughness=0.08, metallic=0.30, coat=0.95, coat_roughness=0.04)
    eye_rgb = tuple(pal["eye_glow"])
    mat_eye = make_material(f"{pfx}_EyeGlow", eye_rgb, roughness=0.1, emission_color=eye_rgb, emission_strength=3.6)

    # ---- HEAD / HELMET ----
    head_top_z = j["head_top_z"]
    head_base_z = j["head_base_z"]
    head_rz = ((head_top_z - head_base_z) * 0.5 + 0.006) * s
    head_c = Vector((0.0, 0.0, head_top_z * s - head_rz))
    head_r = (0.088 * s, 0.092 * s, head_rz)

    bm_head = bmesh.new()
    bmesh.ops.create_uvsphere(bm_head, u_segments=40, v_segments=26, radius=1.0)
    for v in bm_head.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        taper = 1.0 - 0.06 * max(0.0, -nz)
        back_bulge = 0.05 * max(0.0, ny)
        v.co.x = nx * head_r[0] * taper
        v.co.y = (ny + back_bulge) * head_r[1]
        v.co.z = nz * head_r[2]
    add(finish_mesh_obj("head_helmet", bm_head, mat_white, coll, smooth=True, subsurf=1, location=tuple(head_c)), "head")

    v_rx, v_ry, v_rz = 0.091 * s, 0.095 * s, head_rz + 0.002 * s
    nu, nv = 18, 12
    max_theta = math.radians(46.0)
    phi_min, phi_max = math.radians(-30.0), math.radians(20.0)
    bm_visor = bmesh.new()
    grid = []
    for iv in range(nv + 1):
        v = -1.0 + 2.0 * (iv / nv)
        row = []
        for iu in range(nu + 1):
            u = -1.0 + 2.0 * (iu / nu)
            u_eff = u * (1.0 - 0.14 * (v ** 4))
            v_eff = v * (1.0 - 0.08 * (u ** 4))
            theta = u_eff * max_theta
            phi = 0.5 * (phi_min + phi_max) + 0.5 * (phi_max - phi_min) * v_eff
            x = v_rx * math.cos(phi) * math.sin(theta)
            y = -v_ry * math.cos(phi) * math.cos(theta)
            z = head_c.z + v_rz * math.sin(phi)
            row.append(bm_visor.verts.new((x, y, z)))
        grid.append(row)
    for iv in range(nv):
        for iu in range(nu):
            bm_visor.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))
    add(finish_mesh_obj(
        "head_visor", bm_visor, mat_visor, coll,
        smooth=True, solidify=0.007 * s, solidify_offset=-1.0, subsurf=1
    ), "head")

    for label, sign in (("L", 1.0), ("R", -1.0)):
        theta = sign * math.radians(15.0)
        phi = math.radians(-2.0)
        px = v_rx * math.cos(phi) * math.sin(theta)
        py = -v_ry * math.cos(phi) * math.cos(theta)
        pz = head_c.z + v_rz * math.sin(phi)
        normal = Vector((px / (v_rx ** 2), py / (v_ry ** 2), (pz - head_c.z) / (v_rz ** 2))).normalized()
        eye_pos = Vector((px, py, pz)) + normal * (0.002 * s)
        eye_rot = normal.to_track_quat("Z", "Y").to_euler()
        add(create_sphere(
            f"head_eye_{label}", eye_pos, (0.0095 * s, 0.0175 * s, 0.004 * s),
            mat_eye, coll, u_seg=20, v_seg=14, rotation=tuple(eye_rot), subsurf=1,
        ), "head")

        axis = Vector((sign, 0.0, 0.0))
        ear_z = head_c.z - 0.009 * s
        add(create_cylinder(f"ear_ring_{label}", Vector((sign * 0.088 * s, 0.004 * s, ear_z)), 0.031 * s, 0.014 * s, axis, mat_white, coll), "head")
        add(create_cylinder(f"ear_trim_{label}", Vector((sign * 0.094 * s, 0.004 * s, ear_z)), 0.025 * s, 0.010 * s, axis, mat_dark, coll), "head")
        add(create_cylinder(f"ear_disc_{label}", Vector((sign * 0.098 * s, 0.004 * s, ear_z)), 0.018 * s, 0.007 * s, axis, mat_teal, coll), "head")

    # ---- NECK (named neck_mesh to avoid collision with 'neck' bone) ----
    neck_z = j["neck_z"]
    neck_center_z = 0.5 * (neck_z + head_base_z) * s
    neck_depth = (head_base_z - neck_z + 0.008) * s
    add(create_cylinder("neck_mesh", Vector((0.0, 0.0, neck_center_z)), 0.036 * s, neck_depth, Vector((0.0, 0.0, 1.0)), mat_dark, coll), "neck")

    # ---- TORSO ----
    chest_z = j["chest_z"]
    torso_profile = [
        (chest_z - 0.010,  0.000, 0.068, 0.056, 3.0),
        (chest_z + 0.013, -0.004, 0.088, 0.068, 3.0),
        (chest_z + 0.070, -0.008, 0.107, 0.075, 2.8),
        (neck_z - 0.029,  -0.004, 0.103, 0.068, 2.8),
        (neck_z,           0.000, 0.076, 0.051, 2.8),
    ]

    def sample_torso(zf: float):
        for a, b in zip(torso_profile, torso_profile[1:]):
            if a[0] <= zf <= b[0]:
                t = (zf - a[0]) / (b[0] - a[0])
                return tuple(a[k] + t * (b[k] - a[k]) for k in range(1, 5))
        return torso_profile[-1][1:]

    torso_sections = [(0.0, cy * s, zf * s, rx * s, ry * s, p) for zf, cy, rx, ry, p in torso_profile]
    add(create_super_loft("torso_chest", torso_sections, mat_white, coll, segments=36, subsurf=1), "chest")

    add(create_super_loft(
        "torso_collar",
        [
            (0.0, 0.0, (neck_z - 0.006) * s, 0.058 * s, 0.050 * s, 2.6),
            (0.0, 0.0, (neck_z + 0.006) * s, 0.060 * s, 0.051 * s, 2.6),
            (0.0, 0.0, (neck_z + 0.014) * s, 0.050 * s, 0.044 * s, 2.6),
        ],
        mat_slate, coll, segments=28, subsurf=1,
    ), "chest")

    bm_strip = bmesh.new()
    su, sv = 20, 4
    s_grid = []
    strip_z = chest_z + 0.088
    for iv in range(sv + 1):
        vf = -1.0 + 2.0 * (iv / sv)
        row = []
        for iu in range(su + 1):
            uf = -1.0 + 2.0 * (iu / su)
            theta = uf * math.radians(66.0)
            z_center = strip_z - 0.020 * (1.0 - abs(uf))
            zf = z_center + 0.0135 * vf
            cy, rx, ry, p = sample_torso(zf)
            x, y = super_xy(theta, (rx + 0.0045) * s, (ry + 0.0045) * s, p)
            row.append(bm_strip.verts.new((x, cy * s + y, zf * s)))
        s_grid.append(row)
    for iv in range(sv):
        for iu in range(su):
            bm_strip.faces.new((s_grid[iv][iu], s_grid[iv][iu + 1], s_grid[iv + 1][iu + 1], s_grid[iv + 1][iu]))
    add(finish_mesh_obj(
        "torso_teal_strip", bm_strip, mat_teal, coll,
        smooth=True, solidify=0.0045 * s, solidify_offset=-1.0, subsurf=1
    ), "chest")

    spine_z = j["spine_z"]
    add(create_super_loft(
        "torso_waist",
        [
            (0.0, 0.002 * s, spine_z * s, 0.068 * s, 0.053 * s, 3.0),
            (0.0, 0.002 * s, (spine_z + 0.028) * s, 0.063 * s, 0.050 * s, 3.0),
            (0.0, 0.002 * s, (chest_z - 0.027) * s, 0.066 * s, 0.052 * s, 3.0),
            (0.0, 0.001 * s, chest_z * s, 0.072 * s, 0.057 * s, 3.0),
        ],
        mat_dark, coll, segments=32, subsurf=1,
    ), "spine")

    # ---- PELVIS (belt trim widened slightly to eliminate Z-fighting) ----
    hips_z = j["hips_z"]
    add(create_super_loft(
        "pelvis",
        [
            (0.0, 0.002 * s, (hips_z - 0.020) * s, 0.044 * s, 0.054 * s, 2.8),
            (0.0, 0.000 * s, (hips_z + 0.010) * s, 0.088 * s, 0.066 * s, 3.2),
            (0.0, 0.000 * s, (spine_z - 0.017) * s, 0.092 * s, 0.068 * s, 3.4),
            (0.0, 0.000 * s, (spine_z + 0.013) * s, 0.086 * s, 0.062 * s, 3.4),
        ],
        mat_white, coll, segments=34, subsurf=1,
    ), "hips")
    add(create_super_loft(
        "pelvis_belt_trim",
        [
            (0.0, 0.0, (spine_z - 0.014) * s, 0.096 * s, 0.072 * s, 3.6),
            (0.0, 0.0, (spine_z + 0.006) * s, 0.096 * s, 0.072 * s, 3.6),
        ],
        mat_slate, coll, segments=34, subsurf=1,
    ), "hips")
    add(create_super_loft(
        "waist_buckle",
        [
            (0.0, -0.074 * s, (spine_z - 0.017) * s, 0.025 * s, 0.009 * s, 4.0),
            (0.0, -0.074 * s, (spine_z - 0.004) * s, 0.028 * s, 0.011 * s, 4.0),
            (0.0, -0.074 * s, (spine_z + 0.009) * s, 0.025 * s, 0.009 * s, 4.0),
        ],
        mat_orange, coll, segments=24, subsurf=1,
    ), "hips")

    # ---- BACKPACK, CANISTERS & STRAPS ----
    add(create_super_loft(
        "backpack_body",
        [
            (0.0, 0.105 * s, (chest_z - 0.006) * s, 0.074 * s, 0.044 * s, 4.2),
            (0.0, 0.108 * s, (chest_z + 0.018) * s, 0.083 * s, 0.050 * s, 4.2),
            (0.0, 0.108 * s, (neck_z - 0.029) * s, 0.083 * s, 0.048 * s, 4.2),
            (0.0, 0.103 * s, (neck_z + 0.004) * s, 0.074 * s, 0.040 * s, 4.0),
            (0.0, 0.098 * s, (neck_z + 0.016) * s, 0.058 * s, 0.030 * s, 3.6),
        ],
        mat_slate, coll, segments=32, subsurf=1,
    ), "chest")
    add(create_super_loft(
        "backpack_top_hatch",
        [
            (0.0, 0.152 * s, (neck_z - 0.046) * s, 0.058 * s, 0.012 * s, 4.0),
            (0.0, 0.152 * s, (neck_z - 0.008) * s, 0.058 * s, 0.012 * s, 4.0),
        ],
        mat_dark, coll, segments=24, subsurf=1,
    ), "chest")

    for label, sign in (("L", 1.0), ("R", -1.0)):
        cx = sign * 0.030 * s
        add(create_cylinder(
            f"backpack_canister_{label}",
            Vector((cx, 0.152 * s, (chest_z + 0.046) * s)), 0.021 * s, 0.086 * s,
            Vector((0.0, 0.0, 1.0)), mat_slate, coll,
        ), "chest")
        for b_idx, bz in enumerate((chest_z + 0.024, chest_z + 0.066)):
            add(create_cylinder(
                f"backpack_canister_band_{label}_{b_idx}",
                Vector((cx, 0.152 * s, bz * s)), 0.023 * s, 0.009 * s,
                Vector((0.0, 0.0, 1.0)), mat_dark, coll,
            ), "chest")

        strap_pts = [
            Vector((sign * 0.056 * s,  0.118 * s, (neck_z - 0.016) * s)),
            Vector((sign * 0.064 * s,  0.072 * s, (neck_z + 0.005) * s)),
            Vector((sign * 0.066 * s,  0.020 * s, (neck_z + 0.011) * s)),
            Vector((sign * 0.068 * s, -0.028 * s, (neck_z + 0.002) * s)),
            Vector((sign * 0.070 * s, -0.058 * s, (neck_z - 0.030) * s)),
            Vector((sign * 0.070 * s, -0.068 * s, (neck_z - 0.059) * s)),
        ]
        add(create_curved_strap(f"backpack_strap_{label}", strap_pts, 0.011 * s, 0.005 * s, mat_dark, coll), "chest")

    # ---- ARMS, PAULDRONS, CUFFS & HANDS ----
    for label, sign in (("L", 1.0), ("R", -1.0)):
        p_sh_root = side_vec(j["shoulder_root"], sign, s)
        p_sh = side_vec(j["shoulder"], sign, s)
        p_sh_in = p_sh.lerp(p_sh_root, 0.29)
        p_el = side_vec(j["elbow"], sign, s)
        p_wr = side_vec(j["wrist"], sign, s)

        add(create_cylinder(f"shoulder_joint_{label}", (p_sh_in + p_sh) * 0.5, 0.030 * s, 0.050 * s, Vector((sign, 0.0, 0.0)), mat_dark, coll), f"shoulder.{label}")
        add(create_sphere(
            f"pauldron_{label}",
            p_sh + Vector((sign * 0.010 * s, 0.0, 0.012 * s)),
            (0.044 * s, 0.050 * s, 0.052 * s),
            mat_white, coll, rotation=(0.0, sign * math.radians(-18.0), 0.0),
        ), f"upper_arm.{label}")

        add(create_limb_segment(
            f"upper_arm_{label}",
            p_sh + Vector((sign * 0.004 * s, 0.0, -0.016 * s)),
            p_el + Vector((0.0, 0.0, 0.012 * s)),
            [(0.0, 0.034 * s, 0.036 * s, 2.8), (0.45, 0.032 * s, 0.035 * s, 2.8), (1.0, 0.027 * s, 0.029 * s, 2.6)],
            mat_white, coll,
        ), f"upper_arm.{label}")

        add(create_sphere(f"elbow_joint_{label}", p_el, (0.026 * s, 0.026 * s, 0.026 * s), mat_dark, coll), f"forearm.{label}")
        add(create_cylinder(f"elbow_hub_{label}", p_el, 0.021 * s, 0.058 * s, Vector((sign, 0.0, 0.0)), mat_slate, coll), f"forearm.{label}")

        add(create_limb_segment(
            f"forearm_{label}",
            p_el + Vector((sign * 0.002 * s, 0.0, -0.014 * s)),
            p_wr + Vector((0.0, 0.0, 0.012 * s)),
            [(0.0, 0.028 * s, 0.030 * s, 2.8), (0.45, 0.033 * s, 0.034 * s, 3.0), (1.0, 0.026 * s, 0.028 * s, 3.0)],
            mat_white, coll,
        ), f"forearm.{label}")
        add(create_limb_segment(
            f"forearm_cuff_{label}",
            p_el.lerp(p_wr, 0.60),
            p_el.lerp(p_wr, 0.92),
            [(0.0, 0.035 * s, 0.036 * s, 3.0), (0.5, 0.034 * s, 0.035 * s, 3.0), (1.0, 0.030 * s, 0.032 * s, 3.0)],
            mat_orange, coll,
        ), f"forearm.{label}")

        add(create_cylinder(f"wrist_joint_{label}", p_wr, 0.020 * s, 0.026 * s, p_wr - p_el, mat_dark, coll), f"hand.{label}")
        palm_c = p_wr + Vector((sign * 0.006 * s, -0.002 * s, -0.032 * s))
        add(create_sphere(f"hand_palm_{label}", palm_c, (0.016 * s, 0.025 * s, 0.028 * s), mat_dark, coll), f"hand.{label}")
        add(create_limb_segment(
            f"hand_thumb_{label}",
            palm_c + Vector((-sign * 0.008 * s, -0.014 * s, 0.008 * s)),
            palm_c + Vector((-sign * 0.018 * s, -0.024 * s, -0.022 * s)),
            [(0.0, 0.0075 * s, 0.0075 * s, 2.0), (1.0, 0.0055 * s, 0.0055 * s, 2.0)],
            mat_dark, coll, segments=12,
        ), f"hand.{label}")
        for f_idx, fy_off in enumerate((-0.016, -0.005, 0.006, 0.016)):
            f_len = (0.032 if f_idx in (1, 2) else 0.027) * s
            f_start = palm_c + Vector((sign * 0.002 * s, fy_off * s, -0.020 * s))
            f_end = f_start + Vector((-sign * 0.008 * s, 0.0, -f_len))
            add(create_limb_segment(
                f"hand_finger_{label}_{f_idx}", f_start, f_end,
                [(0.0, 0.0062 * s, 0.0062 * s, 2.0), (1.0, 0.0046 * s, 0.0046 * s, 2.0)],
                mat_dark, coll, segments=12,
            ), f"hand.{label}")

    # ---- LEGS, KNEE PADS & FLAT-SOLED BOOTS ----
    for label, sign in (("L", 1.0), ("R", -1.0)):
        p_hip = side_vec(j["hip"], sign, s)
        p_knee = side_vec(j["knee"], sign, s)
        p_ankle = side_vec(j["ankle"], sign, s)
        p_toe = side_vec(j["toe"], sign, s)

        add(create_sphere(f"hip_joint_{label}", p_hip + Vector((-sign * 0.010 * s, 0.0, 0.0)), (0.035 * s, 0.035 * s, 0.035 * s), mat_dark, coll), f"thigh.{label}")
        add(create_limb_segment(
            f"thigh_{label}",
            p_hip + Vector((0.0, 0.0, -0.010 * s)),
            p_knee + Vector((0.0, 0.0, 0.024 * s)),
            [(0.0, 0.044 * s, 0.049 * s, 2.6), (0.5, 0.042 * s, 0.046 * s, 2.8), (1.0, 0.035 * s, 0.039 * s, 2.8)],
            mat_white, coll,
        ), f"thigh.{label}")

        add(create_cylinder(f"knee_joint_{label}", p_knee, 0.030 * s, 0.074 * s, Vector((sign, 0.0, 0.0)), mat_dark, coll), f"shin.{label}")
        add(create_super_loft(
            f"knee_pad_{label}",
            [
                (0.0, 0.0, -0.009 * s, 0.024 * s, 0.034 * s, 3.0),
                (0.0, 0.0,  0.004 * s, 0.028 * s, 0.039 * s, 3.2),
                (0.0, 0.0,  0.011 * s, 0.020 * s, 0.028 * s, 2.8),
            ],
            mat_orange, coll, segments=20, subsurf=1,
            location=(p_knee.x, p_knee.y - 0.041 * s, p_knee.z + 0.002 * s),
            rotation=(math.radians(90.0), 0.0, 0.0),
        ), f"shin.{label}")
        add(create_limb_segment(
            f"shin_{label}",
            p_knee + Vector((0.0, 0.004 * s, -0.024 * s)),
            p_ankle + Vector((0.0, 0.002 * s, 0.012 * s)),
            [
                (0.0, 0.037 * s, 0.042 * s, 2.8),
                (0.32, 0.040 * s, 0.048 * s, 2.8),
                (0.75, 0.033 * s, 0.038 * s, 2.8),
                (1.0, 0.031 * s, 0.035 * s, 3.0),
            ],
            mat_white, coll,
        ), f"shin.{label}")

        add(create_cylinder(f"ankle_joint_{label}", p_ankle, 0.025 * s, 0.068 * s, Vector((sign, 0.0, 0.0)), mat_dark, coll), f"foot.{label}")
        bx = p_ankle.x
        by = p_toe.y + 0.042 * s
        add(create_super_loft(
            f"boot_sole_{label}",
            [
                (bx, by, 0.000 * s, 0.036 * s, 0.072 * s, 3.8),
                (bx, by, 0.004 * s, 0.039 * s, 0.075 * s, 3.8),
                (bx, by, 0.016 * s, 0.039 * s, 0.075 * s, 3.8),
                (bx, by, 0.020 * s, 0.036 * s, 0.072 * s, 3.8),
            ],
            mat_dark, coll, segments=28, subsurf=1,
        ), f"foot.{label}")
        add(create_super_loft(
            f"boot_upper_{label}",
            [
                (bx, by + 0.002 * s, 0.016 * s, 0.036 * s, 0.070 * s, 3.4),
                (bx, by + 0.004 * s, 0.038 * s, 0.035 * s, 0.066 * s, 3.0),
                (bx, by + 0.020 * s, 0.056 * s, 0.033 * s, 0.048 * s, 2.8),
                (bx, p_ankle.y,      0.074 * s, 0.031 * s, 0.037 * s, 2.8),
            ],
            mat_white, coll, segments=28, subsurf=1,
        ), f"foot.{label}")

    return objs


if __name__ == "__main__":
    _spec = json.loads((Path(__file__).resolve().parent / "spec.json").read_text(encoding="utf-8"))
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    build(_spec, bpy.context.scene.collection)