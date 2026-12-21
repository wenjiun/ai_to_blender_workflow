import math
import bpy
import bmesh
from mathutils import Vector

from core.mesh_helpers import (
    make_material,
    tag_bone,
    finish_mesh_obj,
    create_super_loft,
    create_sphere,
    create_cylinder,
    side_vec,
)

def add_box_mesh(name, size, loc, mat, coll, bone_name=None):
    """Procedural superloft box with proper dimensions and bone tagging."""
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    sections = [
        (0.0, 0.0, -sz, sx, sy, 4.0),
        (0.0, 0.0, sz, sx, sy, 4.0),
    ]
    obj = create_super_loft(
        name=name,
        sections=sections,
        mat=mat,
        coll=coll,
        segments=24,
        cap_ends=True,
        subsurf=0,
        location=loc,
    )
    if bone_name:
        tag_bone(obj, bone_name)
    return obj

def build(spec, coll):
    p_prefix = spec.get("material_prefix", "ClassicalBot")
    pal = spec.get("palette", {})
    joints = spec.get("joints", {})
    H = spec.get("height", 1.5)

    # 1. Palette Materials via core/mesh_helpers.py
    mat_primary = make_material(f"{p_prefix}_Primary", pal.get("primary", [0.190, 0.275, 0.215]), roughness=0.5)
    mat_secondary = make_material(f"{p_prefix}_Secondary", pal.get("secondary", [0.470, 0.050, 0.040]), roughness=0.5)
    mat_joint = make_material(f"{p_prefix}_Joint", pal.get("joint", [0.075, 0.075, 0.075]), roughness=0.6, metallic=0.3)
    mat_trim = make_material(f"{p_prefix}_Trim", pal.get("trim", [0.380, 0.450, 0.400]), roughness=0.5)
    mat_accent = make_material(f"{p_prefix}_Accent", pal.get("accent", [0.120, 0.150, 0.130]), roughness=0.5)
    mat_visor = make_material(f"{p_prefix}_Visor", pal.get("visor", [0.820, 0.380, 0.060]), roughness=0.3)
    mat_eye = make_material(f"{p_prefix}_Eye", pal.get("eye_glow", [0.950, 0.690, 0.130]), emission_color=pal.get("eye_glow", [0.950, 0.690, 0.130]), emission_strength=4.0)

    # Landmarks scaled to model height H
    z_hips = joints.get("hips_z", 0.335) * H
    z_spine = joints.get("spine_z", 0.375) * H
    z_chest = joints.get("chest_z", 0.535) * H
    z_neck = joints.get("neck_z", 0.735) * H
    z_head_base = joints.get("head_base_z", 0.765) * H
    z_head_top = joints.get("head_top_z", 1.000) * H

    # 2. Pelvis / Hips
    pelvis_w = 0.24 * H
    pelvis_d = 0.20 * H
    pelvis_h = (z_spine - z_hips) * 1.3
    pelvis_loc = (0.0, 0.0, (z_hips + z_spine) / 2.0)
    add_box_mesh("Pelvis", (pelvis_w, pelvis_d, pelvis_h), pelvis_loc, mat_primary, coll, bone_name="hips")

    # 3. Torso / Spine / Chest
    torso_w = 0.36 * H
    torso_d = 0.28 * H
    torso_h = z_neck - z_spine
    torso_loc = (0.0, 0.0, z_spine + torso_h / 2.0)
    add_box_mesh("Torso_Chest", (torso_w, torso_d, torso_h), torso_loc, mat_primary, coll, bone_name="chest")

    # Chest front panel features
    panel_y_loc = -torso_d / 2.0 - 0.005 * H
    add_box_mesh("Chest_Gauge", (0.08 * H, 0.01 * H, 0.08 * H), (0.06 * H, panel_y_loc, z_chest + 0.06 * H), mat_visor, coll, bone_name="chest")
    add_box_mesh("Chest_Grid", (0.07 * H, 0.01 * H, 0.07 * H), (-0.06 * H, panel_y_loc, z_chest + 0.06 * H), mat_trim, coll, bone_name="chest")
    add_box_mesh("Chest_Buttons", (0.08 * H, 0.01 * H, 0.06 * H), (-0.06 * H, panel_y_loc, z_chest - 0.02 * H), mat_secondary, coll, bone_name="chest")

    diamond_box = add_box_mesh("Chest_Diamond", (0.04 * H, 0.01 * H, 0.04 * H), (0.06 * H, panel_y_loc, z_chest - 0.02 * H), mat_secondary, coll, bone_name="chest")
    diamond_box.rotation_euler = (0, math.radians(45), 0)
    add_box_mesh("Chest_Speaker", (0.06 * H, 0.01 * H, 0.07 * H), (0.06 * H, panel_y_loc, z_chest - 0.09 * H), mat_secondary, coll, bone_name="chest")

    # Back vent plate
    add_box_mesh("Back_Plate", (torso_w * 0.8, 0.02 * H, torso_h * 0.7), (0.0, torso_d / 2.0 + 0.005 * H, torso_loc[2]), mat_accent, coll, bone_name="chest")

    # 4. Neck
    neck_r = 0.06 * H
    neck_h = z_head_base - z_neck
    neck_loc = (0.0, 0.0, z_neck + neck_h / 2.0)
    neck_obj = create_cylinder("Neck_Mesh", Vector(neck_loc), neck_r, neck_h, Vector((0, 0, 1)), mat_joint, coll, segments=24)
    tag_bone(neck_obj, "neck")

    # 5. Head
    head_w = 0.28 * H
    head_d = 0.24 * H
    head_h = z_head_top - z_head_base
    head_loc = (0.0, 0.0, z_head_base + head_h / 2.0)
    add_box_mesh("Head_Mesh", (head_w, head_d, head_h), head_loc, mat_primary, coll, bone_name="head")

    # Red top dome cap
    dome_loc = Vector((0.0, 0.0, z_head_top))
    dome_obj = create_sphere("Head_Dome", dome_loc, (0.10 * H, 0.10 * H, 0.04 * H), mat_secondary, coll, subsurf=1)
    tag_bone(dome_obj, "head")

    # Antennae
    ant_stem_loc = Vector((0.0, 0.0, z_head_top + 0.05 * H))
    ant_stem_obj = create_cylinder("Antenna_Stem", ant_stem_loc, 0.006 * H, 0.08 * H, Vector((0, 0, 1)), mat_joint, coll, bevel_end=False)
    tag_bone(ant_stem_obj, "head")

    ant_ball_loc = Vector((0.0, 0.0, z_head_top + 0.09 * H))
    ant_ball_obj = create_sphere("Antenna_Ball", ant_ball_loc, (0.016 * H, 0.016 * H, 0.016 * H), mat_secondary, coll, subsurf=1)
    tag_bone(ant_ball_obj, "head")

    side_ant_loc = Vector((head_w / 2.0 - 0.01 * H, 0.0, z_head_top + 0.03 * H))
    side_ant_obj = create_cylinder("Side_Antenna_Stem", side_ant_loc, 0.004 * H, 0.12 * H, Vector((0, 0, 1)), mat_joint, coll, bevel_end=False)
    tag_bone(side_ant_obj, "head")

    # Eyes & Mouth
    eye_y = -head_d / 2.0 - 0.005 * H
    eye_r = 0.032 * H
    eye_l_loc = Vector((0.06 * H, eye_y, head_loc[2] + 0.03 * H))
    eye_r_loc = Vector((-0.06 * H, eye_y, head_loc[2] + 0.03 * H))

    eye_l_obj = create_cylinder("Eye.L", eye_l_loc, eye_r, 0.01 * H, Vector((0, 1, 0)), mat_eye, coll, segments=20)
    tag_bone(eye_l_obj, "head")
    eye_r_obj = create_cylinder("Eye.R", eye_r_loc, eye_r, 0.01 * H, Vector((0, 1, 0)), mat_eye, coll, segments=20)
    tag_bone(eye_r_obj, "head")

    add_box_mesh("Mouth", (0.12 * H, 0.01 * H, 0.012 * H), (0.0, eye_y, head_loc[2] - 0.05 * H), mat_secondary, coll, bone_name="head")
    add_box_mesh("NoseTeeth", (0.024 * H, 0.01 * H, 0.02 * H), (0.0, eye_y, head_loc[2] - 0.02 * H), mat_trim, coll, bone_name="head")

    # Ear dials
    ear_r = 0.04 * H
    ear_depth = 0.02 * H
    ear_l_loc = Vector((head_w / 2.0 + ear_depth / 2.0, 0.0, head_loc[2]))
    ear_r_loc = Vector((-(head_w / 2.0 + ear_depth / 2.0), 0.0, head_loc[2]))
    ear_l_obj = create_cylinder("Ear_Dial.L", ear_l_loc, ear_r, ear_depth, Vector((1, 0, 0)), mat_secondary, coll)
    tag_bone(ear_l_obj, "head")
    ear_r_obj = create_cylinder("Ear_Dial.R", ear_r_loc, ear_r, ear_depth, Vector((1, 0, 0)), mat_secondary, coll)
    tag_bone(ear_r_obj, "head")

    # 6. Limbs (Arms & Legs)
    for side, sign, b_side in [("L", 1.0, ".L"), ("R", -1.0, ".R")]:
        sh_pos = Vector((joints["shoulder"][0] * sign * H, joints["shoulder"][1] * H, joints["shoulder"][2] * H))
        el_pos = Vector((joints["elbow"][0] * sign * H, joints["elbow"][1] * H, joints["elbow"][2] * H))
        wr_pos = Vector((joints["wrist"][0] * sign * H, joints["wrist"][1] * H, joints["wrist"][2] * H))

        # Shoulder joint
        sh_obj = create_cylinder(f"Shoulder_Joint{b_side}", sh_pos, 0.045 * H, 0.06 * H, Vector((1, 0, 0)), mat_secondary, coll)
        tag_bone(sh_obj, f"upper_arm{b_side}")

        # Upper arm
        arm_mid = (sh_pos + el_pos) * 0.5
        arm_len = (sh_pos - el_pos).length
        add_box_mesh(f"UpperArm{b_side}", (0.05 * H, 0.05 * H, arm_len * 0.85), arm_mid, mat_primary, coll, bone_name=f"upper_arm{b_side}")

        # Elbow joint
        el_obj = create_cylinder(f"Elbow_Joint{b_side}", el_pos, 0.035 * H, 0.05 * H, Vector((1, 0, 0)), mat_secondary, coll)
        tag_bone(el_obj, f"forearm{b_side}")

        # Forearm
        fore_mid = (el_pos + wr_pos) * 0.5
        fore_len = (el_pos - wr_pos).length
        add_box_mesh(f"LowerArm{b_side}", (0.045 * H, 0.045 * H, fore_len * 0.85), fore_mid, mat_primary, coll, bone_name=f"forearm{b_side}")

        add_box_mesh(f"Arm_Trim{b_side}", (0.052 * H, 0.052 * H, 0.02 * H), (fore_mid.x, fore_mid.y, wr_pos.z + 0.03 * H), mat_secondary, coll, bone_name=f"forearm{b_side}")

        # Hand / Claw
        hand_pos = Vector((wr_pos.x, wr_pos.y, wr_pos.z - 0.025 * H))
        hand_base = create_cylinder(f"Hand_Base{b_side}", hand_pos, 0.032 * H, 0.03 * H, Vector((0, 0, 1)), mat_joint, coll)
        tag_bone(hand_base, f"hand{b_side}")

        claw_pos = Vector((hand_pos.x, hand_pos.y, hand_pos.z - 0.035 * H))
        claw_obj = create_cylinder(f"Claw_Inner{b_side}", claw_pos, 0.028 * H, 0.04 * H, Vector((1, 0, 0)), mat_primary, coll)
        tag_bone(claw_obj, f"hand{b_side}")

        # Legs
        hip_pos = Vector((joints["hip"][0] * sign * H, joints["hip"][1] * H, joints["hip"][2] * H))
        kn_pos = Vector((joints["knee"][0] * sign * H, joints["knee"][1] * H, joints["knee"][2] * H))
        ak_pos = Vector((joints["ankle"][0] * sign * H, joints["ankle"][1] * H, joints["ankle"][2] * H))

        # Upper leg (Thigh)
        thigh_len = (hip_pos - kn_pos).length
        thigh_mid = (hip_pos + kn_pos) * 0.5
        thigh_obj = create_cylinder(f"UpperLeg{b_side}", thigh_mid, 0.042 * H, thigh_len * 0.95, Vector((0, 0, 1)), mat_trim, coll)
        tag_bone(thigh_obj, f"thigh{b_side}")

        # Knee joint
        kn_obj = create_cylinder(f"Knee_Joint{b_side}", kn_pos, 0.038 * H, 0.05 * H, Vector((1, 0, 0)), mat_secondary, coll)
        tag_bone(kn_obj, f"shin{b_side}")

        # Lower leg (Shin)
        shin_len = (kn_pos - ak_pos).length
        shin_mid = (kn_pos + ak_pos) * 0.5
        shin_obj = create_cylinder(f"LowerLeg{b_side}", shin_mid, 0.040 * H, shin_len * 0.95, Vector((0, 0, 1)), mat_trim, coll)
        tag_bone(shin_obj, f"shin{b_side}")

        # Foot / Boot
        foot_w = 0.11 * H
        foot_d = 0.16 * H
        foot_h = ak_pos.z * 1.1
        foot_loc = (ak_pos.x, ak_pos.y - 0.03 * H, foot_h / 2.0)
        add_box_mesh(f"Foot_Mesh{b_side}", (foot_w, foot_d, foot_h), foot_loc, mat_secondary, coll, bone_name=f"foot{b_side}")

        groove_loc = (foot_loc[0], foot_loc[1] - foot_d / 2.0 - 0.002 * H, foot_h * 0.4)
        add_box_mesh(f"Foot_Groove{b_side}", (foot_w * 0.8, 0.01 * H, foot_h * 0.5), groove_loc, mat_accent, coll, bone_name=f"foot{b_side}")

    print(f"[BUILD OK] Finished procedural build of {p_prefix}")