"""
Generic humanoid armature builder, obj['bone'] rigid binder, and Unity validator.
"""

import math
import bpy
from mathutils import Vector

from core.mesh_helpers import side_vec

# Core 15 bones required by Unity's Humanoid Avatar specification
REQUIRED_HUMANOID_BONES = {
    "hips",
    "spine",
    "head",
    "upper_arm.L",
    "forearm.L",
    "hand.L",
    "upper_arm.R",
    "forearm.R",
    "hand.R",
    "thigh.L",
    "shin.L",
    "foot.L",
    "thigh.R",
    "shin.R",
    "foot.R",
}

OPTIONAL_HUMANOID_BONES = {
    "root",
    "chest",
    "neck",
    "shoulder.L",
    "shoulder.R",
}

ALL_HUMANOID_BONES = REQUIRED_HUMANOID_BONES | OPTIONAL_HUMANOID_BONES


def _add_bone(
    edit_bones: bpy.types.ArmatureEditBones,
    name: str,
    head: Vector,
    tail: Vector,
    parent_name: str | None = None,
    connect: bool = False,
    roll_target: Vector | None = None,
) -> bpy.types.EditBone:
    if (tail - head).length < 1e-4:
        raise ValueError(f"Bone '{name}' has near-zero length: head={head}, tail={tail}")
    bone = edit_bones.new(name)
    bone.head = head
    bone.tail = tail
    if parent_name:
        bone.parent = edit_bones[parent_name]
        bone.use_connect = connect
    if roll_target is not None:
        bone.align_roll(roll_target)
    return bone


def _bind_rigid(obj: bpy.types.Object, arm_obj: bpy.types.Object, bone_name: str) -> None:
    obj.parent = arm_obj
    obj.parent_type = "OBJECT"
    obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()

    for vg in list(obj.vertex_groups):
        obj.vertex_groups.remove(vg)
    vg = obj.vertex_groups.new(name=bone_name)
    all_verts = [v.index for v in obj.data.vertices]
    if all_verts:
        vg.add(all_verts, 1.0, "REPLACE")

    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True


def validate_rig(
    arm_obj: bpy.types.Object,
    coll: bpy.types.Collection,
    spec: dict,
) -> None:
    """
    Validate rig integrity before rendering or FBX export.
    Raises ValueError on hard failures (Unity Avatar breakers).
    """
    bones = set(arm_obj.data.bones.keys())
    meshes = [o for o in coll.objects if o.type == "MESH"]

    # 1. Core Unity Humanoid bones present
    missing_req = sorted(REQUIRED_HUMANOID_BONES - bones)
    if missing_req:
        raise ValueError(f"[VALIDATE FAILED] Missing required Humanoid bones: {missing_req}")

    # 2. Case-insensitive bone/armature vs. mesh name collision check
    reserved = {b.lower(): f"bone '{b}'" for b in bones}
    reserved[arm_obj.name.lower()] = f"armature '{arm_obj.name}'"
    collisions = []
    for obj in meshes:
        if obj.name.lower() in reserved:
            collisions.append(f"mesh '{obj.name}' collides with {reserved[obj.name.lower()]}")
    if collisions:
        raise ValueError(
            "[VALIDATE FAILED] Unity Humanoid transform name collision(s): "
            + "; ".join(collisions)
        )

    # 3. Every mesh tagged, pointing to an existing bone, with valid Armature modifier & weights
    untagged = []
    invalid_tags = []
    unbound = []
    for obj in meshes:
        tag = obj.get("bone")
        if not tag:
            untagged.append(obj.name)
            continue
        if tag not in bones:
            invalid_tags.append(f"{obj.name} -> '{tag}'")
            continue
        mod = next((m for m in obj.modifiers if m.type == "ARMATURE" and m.object == arm_obj), None)
        vg = obj.vertex_groups.get(tag)
        if mod is None or vg is None:
            unbound.append(obj.name)
            continue
        if len(obj.data.vertices) > 0:
            has_weight = any(
                g.group == vg.index and g.weight > 0.0
                for v in obj.data.vertices
                for g in v.groups
            )
            if not has_weight:
                unbound.append(f"{obj.name} (empty weights on '{tag}')")

    if untagged:
        raise ValueError(f"[VALIDATE FAILED] Untagged mesh(es) missing obj['bone']: {untagged}")
    if invalid_tags:
        raise ValueError(f"[VALIDATE FAILED] Mesh(es) tagged with unknown bone(s): {invalid_tags}")
    if unbound:
        raise ValueError(f"[VALIDATE FAILED] Mesh(es) not properly skinned to armature: {unbound}")

    # 4. Non-fatal checks: scale, ground contact, total height
    scale = arm_obj.scale
    if any(abs(c - 1.0) > 1e-3 for c in scale):
        print(f"[WARN] Armature '{arm_obj.name}' scale is {tuple(round(c, 4) for c in scale)} (expected 1,1,1).")

    if meshes:
        world_zs = [
            (obj.matrix_world @ Vector(corner)).z
            for obj in meshes
            for corner in obj.bound_box
        ]
        min_z, max_z = min(world_zs), max(world_zs)
        measured_h = max_z - min_z
        target_h = float(spec["height"])
        print(
            f"[VALIDATE OK] {len(meshes)} meshes bound to {len(bones)} bones | "
            f"min_Z={min_z:.3f}m, max_Z={max_z:.3f}m, height={measured_h:.3f}m (target {target_h:.3f}m)"
        )
        if abs(min_z) > 0.02 * target_h:
            print(f"[WARN] Feet baseline min_Z={min_z:.3f}m deviates from Z=0.0.")
        if abs(measured_h - target_h) > 0.06 * target_h:
            print(f"[WARN] Measured height {measured_h:.3f}m differs from spec height {target_h:.3f}m.")


def apply_test_pose(arm_obj: bpy.types.Object) -> None:
    """Optional quick sanity-check pose (never left on during FBX export)."""
    pb = arm_obj.pose.bones
    for name in ("upper_arm.L", "forearm.L", "upper_arm.R", "forearm.R"):
        if name in pb:
            pb[name].rotation_mode = "XYZ"
    if "upper_arm.L" in pb:
        pb["upper_arm.L"].rotation_euler = (0.0, 0.0, math.radians(65.0))
    if "forearm.L" in pb:
        pb["forearm.L"].rotation_euler = (0.0, 0.0, math.radians(35.0))
    if "upper_arm.R" in pb:
        pb["upper_arm.R"].rotation_euler = (0.0, 0.0, math.radians(-20.0))
    if "forearm.R" in pb:
        pb["forearm.R"].rotation_euler = (math.radians(-15.0), 0.0, 0.0)
    bpy.context.view_layer.update()


def build_humanoid_rig(
    spec: dict,
    coll: bpy.types.Collection,
    test_pose: bool = False,
) -> bpy.types.Object:
    """Build a humanoid Armature from spec['joints'], bind via obj['bone'], and validate."""
    s = float(spec["height"])
    j = spec["joints"]
    arm_name = spec.get("armature_name", f"{spec['name']}_Armature")
    fwd = Vector((0.0, -1.0, 0.0))
    up = Vector((0.0, 0.0, 1.0))

    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    arm_data = bpy.data.armatures.new(f"{arm_name}_Data")
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new(arm_name, arm_data)
    arm_obj.show_in_front = True
    coll.objects.link(arm_obj)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones
    _add_bone(eb, "root", Vector((0.0, 0.0, 0.0)), Vector((0.0, -0.14 * s, 0.0)), roll_target=up)
    _add_bone(eb, "hips", Vector((0.0, 0.0, j["hips_z"] * s)), Vector((0.0, 0.0, j["spine_z"] * s)), "root", False, fwd)
    _add_bone(eb, "spine", Vector((0.0, 0.0, j["spine_z"] * s)), Vector((0.0, 0.0, j["chest_z"] * s)), "hips", True, fwd)
    _add_bone(eb, "chest", Vector((0.0, 0.0, j["chest_z"] * s)), Vector((0.0, 0.0, j["neck_z"] * s)), "spine", True, fwd)
    _add_bone(eb, "neck", Vector((0.0, 0.0, j["neck_z"] * s)), Vector((0.0, 0.0, j["head_base_z"] * s)), "chest", True, fwd)
    _add_bone(eb, "head", Vector((0.0, 0.0, j["head_base_z"] * s)), Vector((0.0, 0.0, j["head_top_z"] * s)), "neck", True, fwd)

    for side, sign in (("L", 1.0), ("R", -1.0)):
        p_sh_root = side_vec(j["shoulder_root"], sign, s)
        p_sh = side_vec(j["shoulder"], sign, s)
        p_el = side_vec(j["elbow"], sign, s)
        p_wr = side_vec(j["wrist"], sign, s)
        p_hand_tip = p_wr + side_vec(j["hand_tip_offset"], sign, s)

        _add_bone(eb, f"shoulder.{side}", p_sh_root, p_sh, "chest", False, up)
        _add_bone(eb, f"upper_arm.{side}", p_sh, p_el, f"shoulder.{side}", True, fwd)
        _add_bone(eb, f"forearm.{side}", p_el, p_wr, f"upper_arm.{side}", True, fwd)
        _add_bone(eb, f"hand.{side}", p_wr, p_hand_tip, f"forearm.{side}", True, fwd)

        p_hip = side_vec(j["hip"], sign, s)
        p_knee = side_vec(j["knee"], sign, s)
        p_ankle = side_vec(j["ankle"], sign, s)
        p_toe = side_vec(j["toe"], sign, s)

        _add_bone(eb, f"thigh.{side}", p_hip, p_knee, "hips", False, fwd)
        _add_bone(eb, f"shin.{side}", p_knee, p_ankle, f"thigh.{side}", True, fwd)
        _add_bone(eb, f"foot.{side}", p_ankle, p_toe, f"shin.{side}", True, up)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()

    # Bind meshes strictly by obj["bone"]
    valid_bones = set(arm_data.bones.keys())
    untagged = []
    unknown = []
    for obj in list(coll.objects):
        if obj.type != "MESH":
            continue
        bone_name = obj.get("bone")
        if not bone_name:
            untagged.append(obj.name)
            continue
        if bone_name not in valid_bones:
            unknown.append(f"{obj.name} -> '{bone_name}'")
            continue
        _bind_rigid(obj, arm_obj, bone_name)

    if untagged:
        raise ValueError(f"[RIG FAILED] Untagged mesh(es) missing obj['bone']: {untagged}")
    if unknown:
        raise ValueError(f"[RIG FAILED] Mesh(es) reference missing bone(s): {unknown}")

    validate_rig(arm_obj, coll, spec)

    if test_pose:
        apply_test_pose(arm_obj)

    return arm_obj