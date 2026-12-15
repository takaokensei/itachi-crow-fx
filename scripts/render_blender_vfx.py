"""Build and render the Blender 5.3 Cycles OptiX crow swarm VFX plates.

Run inside Blender 5.3+:
    blender --background assets/blender/itachi_crow.blend --python scripts/render_blender_vfx.py -- --mode preview
    blender --background assets/blender/itachi_crow.blend --python scripts/render_blender_vfx.py -- --mode render
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

WIDTH = 1280
HEIGHT = 720
FPS = 30
EROSION_W = 160
EROSION_H = 90
DEFAULT_Z = -2.4
FOV_Y_DEG = 45.0

VANISH_FRAMES = 138  # 4.60s @ 30fps
REAPPEAR_FRAMES = 114  # 3.80s @ 30fps
NUM_CROWS = 58
NUM_FEATHERS = 150


def _mask_uv_to_world(u: float, v: float, y_depth: float) -> Vector:
    """Map normalized webcam UV (0..1, top-left) to Blender world (X right, Y depth, Z up).

    Camera sits at (0, -2.4, 0) looking along +Y, so plane Y=0 has distance 2.4m.
    """
    depth = max(0.25, 2.4 + y_depth)
    half_h = depth * math.tan(math.radians(FOV_Y_DEG) * 0.5)
    half_w = half_h * (WIDTH / float(HEIGHT))
    wx = (2.0 * u - 1.0) * half_w
    wz = (1.0 - 2.0 * v) * half_h
    return Vector((wx, y_depth, wz))


def _configure_cycles_optix(scene: bpy.types.Scene, samples: int) -> None:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles")
    selected_backend = "NONE"
    if prefs is not None:
        cp = prefs.preferences
        for candidate in ("OPTIX", "CUDA"):
            try:
                cp.compute_device_type = candidate
                cp.get_devices()
                gpu_devs = [d for d in cp.devices if d.type == candidate]
                if gpu_devs:
                    for d in cp.devices:
                        d.use = d.type == candidate
                    selected_backend = candidate
                    break
            except Exception:
                continue

    scene.cycles.device = "GPU" if selected_backend != "NONE" else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.use_denoising = True
    for denoiser_id in ("OPTIX", "OPENIMAGEDENOISE"):
        try:
            scene.cycles.denoiser = denoiser_id
            break
        except (TypeError, ValueError):
            continue

    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 8

    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.42
    scene.render.motion_blur_position = "CENTER"

    print(
        f"Configured Cycles backend={selected_backend} samples={samples} denoiser={scene.cycles.denoiser}"
    )


def _upgrade_crow_materials() -> tuple[bpy.types.Material, bpy.types.Material]:
    """Refine PBR crow materials for sculpted obsidian plumage + feather & mist materials."""
    for mat_name in ("em0100_1", "em0101"):
        mat = bpy.data.materials.get(mat_name)
        if mat is None or mat.node_tree is None:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        # Rich obsidian base albedo preserving feather normal/specular sculpted detail.
        base_in = bsdf.inputs.get("Base Color")
        if base_in and base_in.is_linked and mat_name == "em0100_1":
            src_sock = base_in.links[0].from_socket
            nt.links.remove(base_in.links[0])
            hsv = nt.nodes.new("ShaderNodeHueSaturation")
            hsv.inputs["Saturation"].default_value = 0.70
            hsv.inputs["Value"].default_value = 0.18
            nt.links.new(src_sock, hsv.inputs["Color"])
            nt.links.new(hsv.outputs["Color"], base_in)

        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.50 if mat_name == "em0100_1" else 0.18
        if "Coat Weight" in bsdf.inputs and mat_name == "em0100_1":
            bsdf.inputs["Coat Weight"].default_value = 0.12
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = (
                0.38 if mat_name == "em0100_1" else 0.42
            )

    feather_mat = bpy.data.materials.get("ItachiFeather")
    if feather_mat is None:
        feather_mat = bpy.data.materials.new("ItachiFeather")
        feather_mat.use_nodes = True
    nt = feather_mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.010, 0.011, 0.016, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.44
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.15

    wisp_mat = bpy.data.materials.get("ItachiInkWisp")
    if wisp_mat is None:
        wisp_mat = bpy.data.materials.new("ItachiInkWisp")
        wisp_mat.use_nodes = True
    wt = wisp_mat.node_tree
    wt.nodes.clear()
    out_node = wt.nodes.new("ShaderNodeOutputMaterial")
    mix_sh = wt.nodes.new("ShaderNodeMixShader")
    transp = wt.nodes.new("ShaderNodeBsdfTransparent")
    ink_bsdf = wt.nodes.new("ShaderNodeBsdfPrincipled")
    ink_bsdf.inputs["Base Color"].default_value = (0.004, 0.004, 0.007, 1.0)
    if "Roughness" in ink_bsdf.inputs:
        ink_bsdf.inputs["Roughness"].default_value = 0.96
    if "Specular IOR Level" in ink_bsdf.inputs:
        ink_bsdf.inputs["Specular IOR Level"].default_value = 0.04

    tex_coord = wt.nodes.new("ShaderNodeTexCoord")
    vsub = wt.nodes.new("ShaderNodeVectorMath")
    vsub.operation = "SUBTRACT"
    vsub.inputs[1].default_value = (0.5, 0.5, 0.5)
    vscale = wt.nodes.new("ShaderNodeVectorMath")
    vscale.operation = "SCALE"
    vscale.inputs["Scale"].default_value = 2.0
    vlen = wt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"

    rad_map = wt.nodes.new("ShaderNodeMapRange")
    rad_map.clamp = True
    rad_map.inputs["From Min"].default_value = 0.0
    rad_map.inputs["From Max"].default_value = 0.78
    rad_map.inputs["To Min"].default_value = 1.0
    rad_map.inputs["To Max"].default_value = 0.0

    rad_pow = wt.nodes.new("ShaderNodeMath")
    rad_pow.operation = "POWER"
    rad_pow.inputs[1].default_value = 2.0

    noise = wt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.4
    noise.inputs["Detail"].default_value = 4.5
    noise.inputs["Roughness"].default_value = 0.65

    obj_info = wt.nodes.new("ShaderNodeObjectInfo")
    noise_shift = wt.nodes.new("ShaderNodeVectorMath")
    noise_shift.operation = "ADD"

    noise_ramp = wt.nodes.new("ShaderNodeMapRange")
    noise_ramp.clamp = True
    noise_ramp.inputs["From Min"].default_value = 0.28
    noise_ramp.inputs["From Max"].default_value = 0.72
    noise_ramp.inputs["To Min"].default_value = 0.0
    noise_ramp.inputs["To Max"].default_value = 1.0

    mul1 = wt.nodes.new("ShaderNodeMath")
    mul1.operation = "MULTIPLY"
    mul_op = wt.nodes.new("ShaderNodeMath")
    mul_op.operation = "MULTIPLY"
    mul_op.inputs[1].default_value = 0.62

    wt.links.new(tex_coord.outputs["Generated"], vsub.inputs[0])
    wt.links.new(vsub.outputs["Vector"], vscale.inputs[0])
    wt.links.new(vscale.outputs["Vector"], vlen.inputs[0])
    wt.links.new(vlen.outputs["Value"], rad_map.inputs["Value"])
    wt.links.new(rad_map.outputs["Result"], rad_pow.inputs[0])

    wt.links.new(tex_coord.outputs["Object"], noise_shift.inputs[0])
    wt.links.new(obj_info.outputs["Random"], noise_shift.inputs[1])
    wt.links.new(noise_shift.outputs["Vector"], noise.inputs["Vector"])
    wt.links.new(noise.outputs["Fac"], noise_ramp.inputs["Value"])

    wt.links.new(rad_pow.outputs["Value"], mul1.inputs[0])
    wt.links.new(noise_ramp.outputs["Result"], mul1.inputs[1])
    wt.links.new(mul1.outputs["Value"], mul_op.inputs[0])
    wt.links.new(mul_op.outputs["Value"], mix_sh.inputs["Fac"])

    wt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    wt.links.new(ink_bsdf.outputs["BSDF"], mix_sh.inputs[2])
    wt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])

    return feather_mat, wisp_mat


def _build_ink_wisp_mesh(mat: bpy.types.Material) -> bpy.types.Mesh:
    """Create a camera-facing billboard quad in (X, Z) for Cycles dark ink mist."""
    mesh = bpy.data.meshes.get("ItachiInkWispMesh")
    if mesh is not None:
        bpy.data.meshes.remove(mesh)
    mesh = bpy.data.meshes.new("ItachiInkWispMesh")
    half = 0.28
    verts = [
        (-half, 0.0, -half),
        (half, 0.0, -half),
        (half, 0.0, half),
        (-half, 0.0, half),
    ]
    faces = [(0, 1, 2, 3)]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    return mesh


def _build_feather_mesh(mat: bpy.types.Material) -> bpy.types.Mesh:
    """Create a realistic tapered, arched 3D raven feather mesh."""
    mesh = bpy.data.meshes.get("ItachiFeatherMesh")
    if mesh is not None:
        bpy.data.meshes.remove(mesh)
    mesh = bpy.data.meshes.new("ItachiFeatherMesh")

    rows = 8
    cols = 3
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for r in range(rows):
        v = r / (rows - 1)
        x = (v - 0.5) * 0.16
        arch_z = 0.012 * (1.0 - (2.0 * (v - 0.5)) ** 2)
        taper = 0.18 + 0.82 * math.sin(v * math.pi) ** 0.75
        curve_y = 0.008 * ((v - 0.5) ** 2)
        for c in range(cols):
            u = c / (cols - 1)
            y = (u - 0.5) * 0.036 * taper + curve_y
            cup_z = -0.004 * abs(u - 0.5)
            verts.append((x, y, arch_z + cup_z))

    for r in range(rows - 1):
        for c in range(cols - 1):
            i0 = r * cols + c
            i1 = i0 + 1
            i2 = i0 + cols
            i3 = i2 + 1
            faces.append((i0, i2, i1))
            faces.append((i1, i2, i3))

    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(mat)
    return mesh


def _setup_lighting_and_camera(scene: bpy.types.Scene) -> None:
    """Create matched indoor webcam camera + sculpted silver-rim obsidian Cycles lighting."""
    if scene.world is None:
        scene.world = bpy.data.worlds.new("ItachiWorld")
    scene.world.use_nodes = True
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.28, 0.28, 0.32, 1.0)
        bg.inputs["Strength"].default_value = 0.14

    cam_data = bpy.data.cameras.new("SwarmCamera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.lens = cam_data.sensor_height / (2.0 * math.tan(math.radians(FOV_Y_DEG) * 0.5))
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = 2.4
    cam_data.dof.aperture_fstop = 4.0

    cam_obj = bpy.data.objects.new("SwarmCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -2.4, 0.0)
    cam_obj.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
    scene.camera = cam_obj

    def add_area(
        name: str,
        loc: tuple[float, float, float],
        look_at: Vector,
        energy: float,
        size: float,
        color: tuple[float, float, float],
    ) -> None:
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lobj.location = loc
        direction = look_at - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    target = Vector((0.0, 0.0, 0.0))
    add_area(
        "KeyTopFront", (-1.1, -2.2, 1.9), target, energy=28.0, size=2.4, color=(1.0, 0.96, 0.92)
    )
    add_area(
        "FillFrontRight", (1.6, -2.0, 0.6), target, energy=8.0, size=2.8, color=(0.85, 0.90, 1.0)
    )
    add_area("RimBackTop", (0.2, 2.2, 1.6), target, energy=44.0, size=2.2, color=(0.88, 0.92, 1.0))


def _orientation_to_euler(vel: Vector, bank_rad: float, prev_euler: Euler | None) -> Euler:
    """Strictly align +X (beak) along true trajectory tangent with aerodynamic roll banking."""
    fwd = vel.normalized() if vel.length > 1e-4 else Vector((0.0, -0.1, 1.0)).normalized()
    up_ref = Vector((0.0, 0.0, 1.0))
    if abs(up_ref.dot(fwd)) > 0.94:
        up_ref = Vector((0.0, -1.0, 0.0))

    # +X = forward, +Y = left wing, +Z = dorsal up
    left0 = up_ref.cross(fwd).normalized()
    up0 = fwd.cross(left0).normalized()

    cb, sb = math.cos(bank_rad), math.sin(bank_rad)
    left = left0 * cb + up0 * sb
    up = -left0 * sb + up0 * cb

    rot_mat = Matrix(
        (
            (fwd.x, left.x, up.x),
            (fwd.y, left.y, up.y),
            (fwd.z, left.z, up.z),
        )
    )
    eul = rot_mat.to_euler("XYZ")
    if prev_euler is not None:
        eul.make_compatible(prev_euler)
    return eul


def _stamp_erosion_grid(
    grid: np.ndarray,
    grid_u: np.ndarray,
    grid_v: np.ndarray,
    u: float,
    v: float,
    radius: float,
    *,
    reveal: bool,
) -> None:
    aspect = WIDTH / float(HEIGHT)
    r_sq = max(1e-5, radius * radius)
    dx = (grid_u - u) * aspect
    dy = grid_v - v
    dist_sq = (dx * dx + dy * dy) / r_sq
    disk = np.clip(1.0 - dist_sq, 0.0, 1.0) ** 2
    if reveal:
        grid *= 1.0 - disk
    else:
        np.maximum(grid, disk, out=grid)


def _clear_scene_crows_and_feathers(scene: bpy.types.Scene) -> None:
    for col_name in ("SwarmBack", "SwarmFront", "SwarmCrows", "SwarmFeathers", "SwarmWisps"):
        col = bpy.data.collections.get(col_name)
        if col is not None:
            for obj in list(col.objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.collections.remove(col)


def _ensure_layer_collections(
    scene: bpy.types.Scene,
) -> tuple[bpy.types.Collection, bpy.types.Collection]:
    back_col = bpy.data.collections.new("SwarmBack")
    front_col = bpy.data.collections.new("SwarmFront")
    scene.collection.children.link(back_col)
    scene.collection.children.link(front_col)
    return back_col, front_col


def _set_layer_visibility(
    back_col: bpy.types.Collection,
    front_col: bpy.types.Collection,
    *,
    show_back: bool,
    show_front: bool,
) -> None:
    back_col.hide_render = not show_back
    front_col.hide_render = not show_front
    for obj in back_col.objects:
        obj.hide_render = not show_back
    for obj in front_col.objects:
        obj.hide_render = not show_front


def _spawn_crow_rigs(
    proto_rig: bpy.types.Object,
    proto_meshes: list[bpy.types.Object],
    fly_action: bpy.types.Action,
    fly_slot: object,
    rng: np.random.Generator,
    layer_cols: list[bpy.types.Collection],
    *,
    frame_end: int,
) -> tuple[list[bpy.types.Object], list[tuple[float, float]]]:
    """Instantiate rigged crows into their dedicated Back/Front collection (zero slicing!)."""
    ctrls: list[bpy.types.Object] = []
    nla_timing: list[tuple[float, float]] = []
    for i, target_col in enumerate(layer_cols):
        ctrl = bpy.data.objects.new(f"CrowCtrl_{i:02d}", None)
        ctrl.empty_display_size = 0.05
        target_col.objects.link(ctrl)

        rig = proto_rig.copy()
        rig.name = f"CrowRig_{i:02d}"
        rig.parent = ctrl
        rig.matrix_parent_inverse.identity()
        rig.location = (0.0, 0.0, 0.0)
        rig.rotation_euler = (0.0, 0.0, 0.0)
        rig.scale = (0.0086, 0.0086, 0.0086)
        rig.hide_render = False
        rig.hide_viewport = False
        rig.animation_data_clear()
        ad = rig.animation_data_create()
        track = ad.nla_tracks.new()
        track.name = "FlyLoop"
        strip = track.strips.new("ItachiCrowFly", 1, fly_action)
        strip.action_slot = fly_slot
        strip.action_frame_start = 1.0
        strip.action_frame_end = 24.0
        strip.repeat = 24.0
        f_start = -float(rng.uniform(0.0, 24.0))
        nla_scale = float(rng.uniform(1.15, 1.42))
        strip.frame_start = f_start
        strip.frame_end = float(frame_end + 40)
        strip.scale = nla_scale
        target_col.objects.link(rig)

        for m_proto in proto_meshes:
            m_copy = m_proto.copy()
            m_copy.name = f"{m_proto.name}_Crow_{i:02d}"
            m_copy.parent = rig
            m_copy.matrix_parent_inverse = m_proto.matrix_parent_inverse.copy()
            m_copy.location = m_proto.location.copy()
            m_copy.rotation_euler = m_proto.rotation_euler.copy()
            m_copy.scale = m_proto.scale.copy()
            m_copy.hide_render = False
            m_copy.hide_viewport = False
            for mod in m_copy.modifiers:
                if mod.type == "ARMATURE":
                    mod.object = rig
            target_col.objects.link(m_copy)

        ctrls.append(ctrl)
        nla_timing.append((f_start, nla_scale))
    return ctrls, nla_timing


def _sample_human_bust_uvs(rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample realistic upper-body/head webcam silhouette points."""
    head_n = max(1, int(count * 0.24))
    torso_n = count - head_n

    h_ang = rng.uniform(0.0, 2.0 * math.pi, size=head_n)
    h_rad = np.sqrt(rng.uniform(0.0, 1.0, size=head_n))
    u_h = 0.50 + 0.062 * h_rad * np.cos(h_ang)
    v_h = 0.32 + 0.105 * h_rad * np.sin(h_ang)

    t_ang = rng.uniform(0.0, 2.0 * math.pi, size=torso_n)
    t_rad = np.sqrt(rng.uniform(0.0, 1.0, size=torso_n))
    u_t = 0.50 + 0.165 * t_rad * np.cos(t_ang)
    v_t = 0.72 + 0.250 * t_rad * np.sin(t_ang)

    u = np.clip(np.concatenate([u_h, u_t]), 0.25, 0.75).astype(np.float32)
    v = np.clip(np.concatenate([v_h, v_t]), 0.18, 0.96).astype(np.float32)
    return u, v


def _animate_vanish_scene(
    scene: bpy.types.Scene,
    proto_rig: bpy.types.Object,
    proto_meshes: list[bpy.types.Object],
    fly_action: bpy.types.Action,
    fly_slot: object,
    feather_mesh: bpy.types.Mesh,
    wisp_mesh: bpy.types.Mesh,
    seed: int = 17,
) -> tuple[np.ndarray, bpy.types.Collection, bpy.types.Collection]:
    _clear_scene_crows_and_feathers(scene)
    back_col, front_col = _ensure_layer_collections(scene)
    rng = np.random.default_rng(seed)
    scene.frame_start = 1
    scene.frame_end = VANISH_FRAMES

    u_c, v_c = _sample_human_bust_uvs(rng, NUM_CROWS)
    # Dissolve outer shoulders & lower torso first (17..58), head enveloped cohesively in 48..70!
    is_head = (v_c < 0.43) & (np.abs(u_c - 0.50) < 0.085)
    body_indices = np.where(~is_head)[0]
    head_indices = np.where(is_head)[0]

    # Sort body indices outer-to-inner by shoulder/edge distance
    body_score = (
        -np.abs(u_c[body_indices] - 0.50) * 1.3
        + v_c[body_indices] * 0.2
        + rng.uniform(-0.08, 0.08, size=len(body_indices))
    )
    body_sorted = body_indices[np.argsort(body_score)]
    head_sorted = head_indices[
        np.argsort(
            -np.abs(u_c[head_indices] - 0.50) + rng.uniform(-0.05, 0.05, size=len(head_indices))
        )
    ]

    launch_frames = np.empty(NUM_CROWS, dtype=np.int32)
    if len(body_sorted) >= 3:
        launch_frames[body_sorted[:3]] = np.array([17, 22, 27], dtype=np.int32)
        launch_frames[body_sorted[3:]] = np.round(
            np.linspace(29.0, 58.0, len(body_sorted) - 3)
        ).astype(np.int32)
    else:
        launch_frames[body_sorted] = 24
    if len(head_sorted) > 0:
        launch_frames[head_sorted] = np.round(np.linspace(48.0, 70.0, len(head_sorted))).astype(
            np.int32
        )

    is_back_arr = rng.random(NUM_CROWS) < 0.40
    # Force head-covering wave mostly in front so ink/feathers hide facial dissolution
    for hi in head_sorted[: max(0, len(head_sorted) - 3)]:
        is_back_arr[hi] = False
    layer_cols = [back_col if bool(is_back_arr[i]) else front_col for i in range(NUM_CROWS)]

    ctrls, nla_timing = _spawn_crow_rigs(
        proto_rig,
        proto_meshes,
        fly_action,
        fly_slot,
        rng,
        layer_cols,
        frame_end=VANISH_FRAMES,
    )

    erosion_frames = np.zeros((VANISH_FRAMES, EROSION_H, EROSION_W), dtype=np.float32)
    grid_u = np.linspace(0.0, 1.0, EROSION_W, dtype=np.float32)[None, :]
    grid_v = np.linspace(0.0, 1.0, EROSION_H, dtype=np.float32)[:, None]

    crow_launch_data: list[tuple[int, Vector, Vector, float, bool]] = []
    for i in range(NUM_CROWS):
        lf = int(launch_frames[i])
        is_back = bool(is_back_arr[i])
        # Keep Back crows strictly at Y >= 0.08, Front crows strictly at Y <= -0.05 -> ZERO slicing!
        y0 = float(rng.uniform(0.10, 0.28)) if is_back else float(rng.uniform(-0.20, -0.06))
        p0 = _mask_uv_to_world(float(u_c[i]), float(v_c[i]), y0)

        # Two sweeping cohesive flight currents (left-up vs right-up diagonal bank arcs)
        go_right = (i % 3 != 0) if p0.x >= -0.04 else (i % 4 == 0)
        stream_x = 1.0 if go_right else -1.0
        if is_back:
            vy = float(rng.uniform(0.22, 0.72))
            vx = stream_x * float(rng.uniform(0.55, 1.25)) + p0.x * 0.45
        else:
            vy = -float(rng.uniform(0.14, 0.58))
            vx = stream_x * float(rng.uniform(0.70, 1.40)) + p0.x * 0.50
        vz = float(rng.uniform(0.18, 0.58))
        vel0 = Vector((vx, vy, vz))
        base_s = float(rng.uniform(0.38, 0.56))
        crow_launch_data.append((lf, p0, vel0, base_s, is_back))

        ctrl = ctrls[i]
        ctrl.rotation_mode = "XYZ"
        if lf > 1:
            ctrl.scale = (0.0, 0.0, 0.0)
            ctrl.location = p0
            ctrl.keyframe_insert("scale", frame=1)
            ctrl.keyframe_insert("scale", frame=max(1, lf - 1))
            ctrl.keyframe_insert("location", frame=max(1, lf - 1))

        pos = p0.copy()
        vel = vel0.copy()
        prev_eul: Euler | None = None
        smooth_bank = 0.0
        f_start, nla_scale = nla_timing[i]
        dt = 1.0 / FPS
        turn_curve = stream_x * float(rng.uniform(0.55, 1.15))

        for f in range(lf, VANISH_FRAMES + 1):
            t_loc = (f - lf) * dt
            # Wingbeat downstroke thrust & slight rhythmic vertical lift
            flap_phase = ((f - f_start) / max(0.1, nla_scale)) * (2.0 * math.pi / 23.0)
            downstroke = max(0.0, math.sin(flap_phase)) ** 1.4
            acc = Vector(
                (
                    turn_curve * (0.65 + 0.35 * math.sin(t_loc * 1.4)),
                    (0.24 if is_back else -0.18) + downstroke * 0.08,
                    0.34 + downstroke * 0.55 - 0.16,
                )
            )
            vel = vel + acc * dt
            if vel.length > 1.75:
                vel = vel.normalized() * 1.75
            pos = pos + vel * dt
            # Enforce strict non-crossing half-space Y separation
            if is_back:
                pos.y = max(0.08, pos.y)
            else:
                pos.y = min(-0.04, pos.y)

            lat_turn = vel.x * acc.y - vel.y * acc.x
            target_bank = max(-0.85, min(0.85, -vel.x * 0.32 + lat_turn * 0.18))
            smooth_bank = smooth_bank * 0.78 + target_bank * 0.22
            prev_eul = _orientation_to_euler(vel, smooth_bank, prev_eul)

            ramp = min(1.0, (f - lf + 0.5) / 8.0)
            tail = min(1.0, (VANISH_FRAMES - f + 1) / 14.0)
            sc = base_s * (0.50 + 0.50 * ramp) * tail
            ctrl.location = pos
            ctrl.rotation_euler = prev_eul
            ctrl.scale = (sc, sc, sc)
            ctrl.keyframe_insert("location", frame=f)
            ctrl.keyframe_insert("rotation_euler", frame=f)
            ctrl.keyframe_insert("scale", frame=f)

    # 24 well-spaced feathery ink mist wisps all in front_col (strictly zero square quad edge)
    wisp_pick = np.round(np.linspace(0, NUM_CROWS - 1, 18)).astype(np.int32)
    wisp_specs: list[tuple[int, Vector, Vector, float]] = []
    for c_idx in wisp_pick:
        lf, p0, vel0, _, _ = crow_launch_data[int(c_idx)]
        wp = Vector((p0.x, float(rng.uniform(-0.14, -0.05)), p0.z))
        wisp_specs.append((lf, wp, vel0, float(rng.uniform(0.80, 1.15))))
    for hi_i in range(6):
        c_idx = (
            int(head_sorted[hi_i % len(head_sorted)])
            if len(head_sorted) > 0
            else (hi_i % NUM_CROWS)
        )
        lf, p0, vel0, _, _ = crow_launch_data[c_idx]
        hp = Vector(
            (
                p0.x + float(rng.uniform(-0.10, 0.10)),
                float(rng.uniform(-0.14, -0.05)),
                p0.z + float(rng.uniform(-0.08, 0.10)),
            )
        )
        wisp_specs.append((max(36, lf - 2), hp, vel0, float(rng.uniform(0.82, 1.12))))

    for wi, (lf, w0, vel0, base_ws) in enumerate(wisp_specs):
        wobj = bpy.data.objects.new(f"VanishWisp_{wi:02d}", wisp_mesh)
        front_col.objects.link(wobj)
        wobj.rotation_mode = "XYZ"
        spawn_f = max(12, lf - 4)
        end_f = min(VANISH_FRAMES, lf + 26)
        wpos = w0.copy()
        wvel = Vector((vel0.x * 0.10, 0.0, float(rng.uniform(0.08, 0.16))))
        if spawn_f > 1:
            wobj.scale = (0.0, 0.0, 0.0)
            wobj.location = wpos
            wobj.keyframe_insert("scale", frame=1)
            wobj.keyframe_insert("scale", frame=spawn_f - 1)
            wobj.keyframe_insert("location", frame=spawn_f - 1)
        dt = 1.0 / FPS
        rot_y0 = float(rng.uniform(-0.6, 0.6))
        for f in range(spawn_f, end_f + 1):
            t_loc = (f - spawn_f) * dt
            wpos = wpos + wvel * dt
            wobj.location = wpos
            wobj.rotation_euler = (0.0, rot_y0 + t_loc * 0.35, 0.0)
            env = min(1.0, (f - spawn_f + 1) / 4.0) * min(1.0, (end_f - f + 1) / 16.0)
            ws = base_ws * (0.95 + t_loc * 0.38) * env
            wobj.scale = (ws, 1.0, ws)
            wobj.keyframe_insert("location", frame=f)
            wobj.keyframe_insert("rotation_euler", frame=f)
            wobj.keyframe_insert("scale", frame=f)
        if end_f < VANISH_FRAMES:
            wobj.scale = (0.0, 0.0, 0.0)
            wobj.keyframe_insert("scale", frame=end_f + 1)
            wobj.keyframe_insert("scale", frame=VANISH_FRAMES)

    # Keep erosion=0 during pioneer edge takeoff (f=1..38), then erode cleanly f=39..78 under main wave
    pioneer_set = set(body_sorted[:3].tolist()) if len(body_sorted) >= 3 else set()
    cur_mask = np.zeros((EROSION_H, EROSION_W), dtype=np.float32)
    for fi in range(VANISH_FRAMES):
        f_num = fi + 1
        if f_num >= 39:
            for i in range(NUM_CROWS):
                if i in pioneer_set:
                    continue
                lf = int(launch_frames[i])
                if f_num in (max(39, lf + 2), max(42, lf + 5)):
                    jx = float(rng.uniform(-0.025, 0.025))
                    jy = float(rng.uniform(-0.025, 0.025))
                    _stamp_erosion_grid(
                        cur_mask,
                        grid_u,
                        grid_v,
                        float(u_c[i]) + jx,
                        float(v_c[i]) + jy,
                        float(rng.uniform(0.055, 0.082)),
                        reveal=False,
                    )
        if f_num >= 68:
            cur_mask = np.minimum(1.0, cur_mask + 0.08)
        erosion_frames[fi] = cur_mask

    # 150 slow-motion feathers assigned cleanly to Back or Front collection matching their parent crow
    for fi_obj in range(NUM_FEATHERS):
        src_idx = fi_obj % NUM_CROWS
        lf, p0, vel0, _, is_back = crow_launch_data[src_idx]
        fcol = back_col if is_back else front_col
        spawn_f = min(VANISH_FRAMES - 14, lf + int(rng.integers(4, 28)))
        fobj = bpy.data.objects.new(f"Feather_{fi_obj:03d}", feather_mesh)
        fcol.objects.link(fobj)
        fobj.rotation_mode = "XYZ"

        fpos = p0 + vel0 * ((spawn_f - lf) / FPS) * 0.30
        fvel = Vector(
            (
                vel0.x * 0.25 + float(rng.uniform(-0.32, 0.32)),
                (0.12 if is_back else -0.10),
                vel0.z * 0.16 + float(rng.uniform(0.02, 0.30)),
            )
        )
        fscale = float(rng.uniform(0.75, 1.30))
        fphase = float(rng.uniform(0.0, 2.0 * math.pi))
        if spawn_f > 1:
            fobj.scale = (0.0, 0.0, 0.0)
            fobj.location = fpos
            fobj.keyframe_insert("scale", frame=1)
            fobj.keyframe_insert("scale", frame=spawn_f - 1)
            fobj.keyframe_insert("location", frame=spawn_f - 1)

        dt = 1.0 / FPS
        for f in range(spawn_f, VANISH_FRAMES + 1):
            t_loc = (f - spawn_f) * dt
            fvel.z -= 0.14 * dt
            fvel *= math.exp(-2.6 * dt)
            fvel.x += math.sin(t_loc * 4.8 + fphase) * 0.42 * dt
            fpos = fpos + fvel * dt
            if is_back:
                fpos.y = max(0.06, fpos.y)
            else:
                fpos.y = min(-0.04, fpos.y)
            fobj.location = fpos
            fobj.rotation_euler = (
                math.sin(t_loc * 3.0 + fphase) * 0.85,
                math.cos(t_loc * 2.2 + fphase) * 0.70,
                fphase + t_loc * 2.4,
            )
            env = min(1.0, (f - spawn_f + 0.5) / 5.0) * min(1.0, (VANISH_FRAMES - f + 1) / 14.0)
            sc = fscale * env
            fobj.scale = (sc, sc, sc)
            fobj.keyframe_insert("location", frame=f)
            fobj.keyframe_insert("rotation_euler", frame=f)
            fobj.keyframe_insert("scale", frame=f)

    return np.clip(np.round(erosion_frames * 255.0), 0, 255).astype(np.uint8), back_col, front_col


def _animate_reappear_scene(
    scene: bpy.types.Scene,
    proto_rig: bpy.types.Object,
    proto_meshes: list[bpy.types.Object],
    fly_action: bpy.types.Action,
    fly_slot: object,
    feather_mesh: bpy.types.Mesh,
    wisp_mesh: bpy.types.Mesh,
    seed: int = 29,
) -> tuple[np.ndarray, bpy.types.Collection, bpy.types.Collection]:
    _clear_scene_crows_and_feathers(scene)
    back_col, front_col = _ensure_layer_collections(scene)
    rng = np.random.default_rng(seed)
    scene.frame_start = 1
    scene.frame_end = REAPPEAR_FRAMES

    tu, tv = _sample_human_bust_uvs(rng, NUM_CROWS)
    head_priority = tv * 1.25 + np.abs(tu - 0.50) * 0.90 + rng.uniform(-0.06, 0.06, size=NUM_CROWS)
    order = np.argsort(head_priority)

    enter_frames = np.empty(NUM_CROWS, dtype=np.int32)
    land_frames = np.empty(NUM_CROWS, dtype=np.int32)
    enter_frames[order] = np.round(np.linspace(22.0, 58.0, NUM_CROWS)).astype(np.int32)
    land_frames[order] = np.round(np.linspace(56.0, 90.0, NUM_CROWS)).astype(np.int32)

    head_set = set(order[:18].tolist())
    is_back_arr = np.array(
        [(i in head_set) or (rng.random() < 0.38) for i in range(NUM_CROWS)], dtype=bool
    )
    layer_cols = [back_col if bool(is_back_arr[i]) else front_col for i in range(NUM_CROWS)]

    ctrls, _ = _spawn_crow_rigs(
        proto_rig,
        proto_meshes,
        fly_action,
        fly_slot,
        rng,
        layer_cols,
        frame_end=REAPPEAR_FRAMES,
    )

    erosion_frames = np.ones((REAPPEAR_FRAMES, EROSION_H, EROSION_W), dtype=np.float32)
    grid_u = np.linspace(0.0, 1.0, EROSION_W, dtype=np.float32)[None, :]
    grid_v = np.linspace(0.0, 1.0, EROSION_H, dtype=np.float32)[:, None]

    for i in range(NUM_CROWS):
        ef = int(enter_frames[i])
        lf = max(ef + 16, int(land_frames[i]))
        is_deep = i in head_set
        is_back = bool(is_back_arr[i])
        target_y = float(rng.uniform(0.08, 0.26)) if is_back else float(rng.uniform(-0.22, -0.06))
        target_p = _mask_uv_to_world(float(tu[i]), float(tv[i]), target_y)

        side_sign = 1.0 if (i % 2 == 0) else -1.0
        if is_deep:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = float(rng.uniform(0.35, 0.90))
            start_p = Vector(
                (
                    target_p.x + rad * math.cos(ang),
                    float(rng.uniform(1.6, 2.5)),
                    target_p.z + rad * math.sin(ang) * 0.72,
                )
            )
        else:
            rad = float(rng.uniform(1.9, 2.9))
            ang = float(rng.uniform(-0.6, 0.6)) + (0.0 if side_sign > 0 else math.pi)
            start_y = (
                float(rng.uniform(0.18, 0.95)) if is_back else float(rng.uniform(-0.65, -0.08))
            )
            start_p = Vector((rad * math.cos(ang), start_y, rad * math.sin(ang) * 0.8 + 0.25))

        base_s = float(rng.uniform(0.36, 0.54))
        ctrl = ctrls[i]
        ctrl.rotation_mode = "XYZ"

        if ef > 1:
            ctrl.scale = (0.0, 0.0, 0.0)
            ctrl.location = start_p
            ctrl.keyframe_insert("scale", frame=1)
            ctrl.keyframe_insert("scale", frame=ef - 1)
            ctrl.keyframe_insert("location", frame=ef - 1)

        prev_eul: Euler | None = None
        smooth_bank = 0.0
        dur = max(1, lf - ef)
        for f in range(ef, min(REAPPEAR_FRAMES, lf + 5) + 1):
            u_t = min(1.0, (f - ef) / float(dur))
            ease_t = u_t * u_t * (3.0 - 2.0 * u_t)
            pos = start_p.lerp(target_p, ease_t)
            swirl = math.sin(u_t * math.pi) * (1.0 - u_t) * 0.55 * side_sign
            pos.x += swirl * math.cos(u_t * 3.8 + i * 0.5)
            pos.z += swirl * math.sin(u_t * 3.8 + i * 0.5) * 0.65
            pos.y = max(0.08, pos.y) if is_back else min(-0.04, pos.y)

            u_next = min(1.0, (f + 0.5 - ef) / float(dur))
            en = u_next * u_next * (3.0 - 2.0 * u_next)
            pos_n = start_p.lerp(target_p, en)
            swirl_n = math.sin(u_next * math.pi) * (1.0 - u_next) * 0.55 * side_sign
            pos_n.x += swirl_n * math.cos(u_next * 3.8 + i * 0.5)
            pos_n.z += swirl_n * math.sin(u_next * 3.8 + i * 0.5) * 0.65
            vel = (pos_n - pos) * FPS
            if vel.length < 0.15:
                vel = (target_p - start_p).normalized() * 1.1
            target_bank = max(-0.85, min(0.85, -vel.x * 0.30))
            smooth_bank = smooth_bank * 0.78 + target_bank * 0.22
            prev_eul = _orientation_to_euler(vel, smooth_bank, prev_eul)

            fade_in = min(1.0, (f - ef + 0.5) / 6.0)
            fade_out = max(0.0, min(1.0, (lf + 4 - f) / 6.0))
            sc = base_s * fade_in * fade_out
            ctrl.location = pos
            ctrl.rotation_euler = prev_eul
            ctrl.scale = (sc, sc, sc)
            ctrl.keyframe_insert("location", frame=f)
            ctrl.keyframe_insert("rotation_euler", frame=f)
            ctrl.keyframe_insert("scale", frame=f)

        if lf + 5 < REAPPEAR_FRAMES:
            ctrl.scale = (0.0, 0.0, 0.0)
            ctrl.keyframe_insert("scale", frame=lf + 5)
            ctrl.keyframe_insert("scale", frame=REAPPEAR_FRAMES)

    # 24 dark ink wisps condensing around head (48..78) then torso (62..94)
    uw, vw = _sample_human_bust_uvs(rng, 24)
    for wi in range(24):
        is_back_w = wi % 3 == 0
        wcol = back_col if is_back_w else front_col
        wobj = bpy.data.objects.new(f"ReappearWisp_{wi:02d}", wisp_mesh)
        wcol.objects.link(wobj)
        wobj.rotation_mode = "XYZ"
        if wi < 10:
            spawn_f = int(np.round(48 + (wi / 9.0) * 14))
            end_f = min(REAPPEAR_FRAMES, spawn_f + 22)
        else:
            spawn_f = int(np.round(62 + ((wi - 10) / 13.0) * 14))
            end_f = min(REAPPEAR_FRAMES, spawn_f + 22)
        wy = float(rng.uniform(0.06, 0.14)) if is_back_w else float(rng.uniform(-0.14, -0.04))
        target_wp = _mask_uv_to_world(float(uw[wi]), float(vw[wi]), wy)
        start_wp = target_wp + Vector(
            (float(rng.uniform(-0.28, 0.28)), 0.0, float(rng.uniform(-0.18, 0.22)))
        )
        base_ws = float(rng.uniform(0.68, 1.12))
        if spawn_f > 1:
            wobj.scale = (0.0, 0.0, 0.0)
            wobj.location = start_wp
            wobj.keyframe_insert("scale", frame=1)
            wobj.keyframe_insert("scale", frame=spawn_f - 1)
            wobj.keyframe_insert("location", frame=spawn_f - 1)
        dur_w = max(1, end_f - spawn_f)
        rot_y0 = float(rng.uniform(-0.5, 0.5))
        for f in range(spawn_f, end_f + 1):
            u_w = (f - spawn_f) / float(dur_w)
            wobj.location = start_wp.lerp(target_wp, u_w)
            wobj.rotation_euler = (0.0, rot_y0 + u_w * 0.6, 0.0)
            env = min(1.0, (f - spawn_f + 1) / 6.0) * min(1.0, (end_f - f + 1) / 8.0)
            ws = base_ws * (1.15 - 0.30 * u_w) * env
            wobj.scale = (ws, 1.0, ws)
            wobj.keyframe_insert("location", frame=f)
            wobj.keyframe_insert("rotation_euler", frame=f)
            wobj.keyframe_insert("scale", frame=f)
        if end_f < REAPPEAR_FRAMES:
            wobj.scale = (0.0, 0.0, 0.0)
            wobj.keyframe_insert("scale", frame=end_f + 1)
            wobj.keyframe_insert("scale", frame=REAPPEAR_FRAMES)

    # Synced head-first reveal mask
    cur_mask = np.ones((EROSION_H, EROSION_W), dtype=np.float32)
    for fi in range(REAPPEAR_FRAMES):
        f_num = fi + 1
        for i in range(NUM_CROWS):
            if int(land_frames[i]) == f_num:
                _stamp_erosion_grid(
                    cur_mask,
                    grid_u,
                    grid_v,
                    float(tu[i]),
                    float(tv[i]),
                    float(rng.uniform(0.115, 0.165)),
                    reveal=True,
                )
        if f_num >= 88:
            cur_mask *= 0.84
        erosion_frames[fi] = cur_mask

    # Act 1 silent vortex feathers + ~25 lingering post-materialization feathers (split cleanly Back/Front)
    for fi_obj in range(115):
        is_back_f = fi_obj % 3 == 0
        fcol = back_col if is_back_f else front_col
        fobj = bpy.data.objects.new(f"RFeather_{fi_obj:03d}", feather_mesh)
        fcol.objects.link(fobj)
        fobj.rotation_mode = "XYZ"

        is_linger = fi_obj >= 90
        ang0 = float(rng.uniform(0.0, 2.0 * math.pi))
        rad0 = float(rng.uniform(0.75, 2.3))
        z0 = float(rng.uniform(-0.6, 1.0)) if not is_linger else float(rng.uniform(0.3, 1.05))
        y0 = float(rng.uniform(0.10, 0.55)) if is_back_f else float(rng.uniform(-0.45, -0.06))
        start_f = 1 if not is_linger else int(rng.integers(58, 86))
        end_f = int(rng.integers(68, 108)) if not is_linger else REAPPEAR_FRAMES
        fscale = float(rng.uniform(0.75, 1.30))
        fphase = float(rng.uniform(0.0, 2.0 * math.pi))
        if start_f > 1:
            fobj.scale = (0.0, 0.0, 0.0)
            fobj.location = (rad0 * math.cos(ang0), y0, z0)
            fobj.keyframe_insert("scale", frame=1)
            fobj.keyframe_insert("scale", frame=start_f - 1)
            fobj.keyframe_insert("location", frame=start_f - 1)

        for f in range(start_f, end_f + 1):
            u_t = (f - start_f) / float(max(1, end_f - start_f))
            if not is_linger:
                ang = ang0 + u_t * 3.4
                rad = rad0 * (1.0 - 0.86 * (u_t**1.25))
                fy = y0 * (1.0 - 0.7 * u_t)
                fy = max(0.06, fy) if is_back_f else min(-0.04, fy)
                fobj.location = (
                    rad * math.cos(ang),
                    fy,
                    z0 * (1.0 - u_t) + rad * math.sin(ang) * 0.55,
                )
            else:
                ang = ang0 + u_t * 1.4
                fy = max(0.06, y0) if is_back_f else min(-0.04, y0)
                fobj.location = (
                    rad0 * 0.48 * math.cos(ang) + math.sin(u_t * 4.5 + fphase) * 0.14,
                    fy,
                    z0 - u_t * 1.25,
                )
            fobj.rotation_euler = (
                math.sin(u_t * 7.0 + fphase) * 0.8,
                math.cos(u_t * 5.5 + fphase) * 0.6,
                ang + fphase,
            )
            env = min(1.0, (f - start_f + 1) / 6.0) * min(1.0, (end_f - f + 1) / 10.0)
            sc = fscale * env
            fobj.scale = (sc, sc, sc)
            fobj.keyframe_insert("location", frame=f)
            fobj.keyframe_insert("rotation_euler", frame=f)
            fobj.keyframe_insert("scale", frame=f)
        if end_f < REAPPEAR_FRAMES:
            fobj.scale = (0.0, 0.0, 0.0)
            fobj.keyframe_insert("scale", frame=end_f + 1)
            fobj.keyframe_insert("scale", frame=REAPPEAR_FRAMES)

    return np.clip(np.round(erosion_frames * 255.0), 0, 255).astype(np.uint8), back_col, front_col


def _pack_png_sequence_to_plates(
    png_dir: Path,
    frame_count: int,
    rgb_mp4: Path,
    alpha_mp4: Path,
    erosion_u8: np.ndarray | None = None,
    erosion_npz: Path | None = None,
) -> None:
    """Convert Cycles straight RGBA PNGs -> premultiplied RGB MP4 + Alpha MP4 + erosion NPZ."""
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg is required on PATH to encode VFX plates.")

    pattern = str(png_dir / "f_%04d.png")
    for vf, out_mp4 in (
        ("premultiply=inplace=1,format=yuv420p", rgb_mp4),
        ("alphaextract,format=yuv420p", alpha_mp4),
    ):
        res = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-framerate",
                str(FPS),
                "-i",
                pattern,
                "-frames:v",
                str(frame_count),
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-crf",
                "16",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed encoding {out_mp4}: {res.stderr}")

    if erosion_u8 is not None and erosion_npz is not None:
        np.savez_compressed(
            erosion_npz,
            erosion=erosion_u8,
            fps=np.float32(FPS),
            ref_center_uv=np.array([0.50, 0.56], dtype=np.float32),
            ref_height_norm=np.float32(0.72),
        )


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preview", "render"), default="preview")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--only", choices=("all", "vanish", "reappear"), default="all")
    parser.add_argument("--scratch-dir", type=str, default="")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    scene = bpy.context.scene
    _configure_cycles_optix(scene, samples=args.samples)
    feather_mat, wisp_mat = _upgrade_crow_materials()
    feather_mesh = _build_feather_mesh(feather_mat)
    wisp_mesh = _build_ink_wisp_mesh(wisp_mat)
    _setup_lighting_and_camera(scene)

    proto_rig = bpy.data.objects["Object_4"]
    proto_meshes = [bpy.data.objects["Object_7"], bpy.data.objects["Object_8"]]
    fly_action = bpy.data.actions["ItachiCrowFly"]
    fly_slot = proto_rig.animation_data.action_slot

    proto_rig.hide_render = True
    proto_rig.hide_viewport = True
    for pm in proto_meshes:
        pm.hide_render = True
        pm.hide_viewport = True

    if args.mode == "preview":
        scratch_dir = (
            Path(args.scratch_dir)
            if args.scratch_dir
            else (repo_root / "assets" / "vfx" / "_preview_tmp")
        )
        scratch_dir.mkdir(parents=True, exist_ok=True)
        out_pngs: list[Path] = []

        _, back_col, front_col = _animate_vanish_scene(
            scene, proto_rig, proto_meshes, fly_action, fly_slot, feather_mesh, wisp_mesh
        )
        _set_layer_visibility(back_col, front_col, show_back=True, show_front=True)
        for f in (20, 42, 65):
            scene.frame_set(f)
            p = scratch_dir / f"cycles_vanish_f{f:02d}.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            out_pngs.append(p)

        _, back_col, front_col = _animate_reappear_scene(
            scene, proto_rig, proto_meshes, fly_action, fly_slot, feather_mesh, wisp_mesh
        )
        _set_layer_visibility(back_col, front_col, show_back=True, show_front=True)
        for f in (18, 62):
            scene.frame_set(f)
            p = scratch_dir / f"cycles_reappear_f{f:02d}.png"
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)
            out_pngs.append(p)

        print("Rendered Cycles preview hero frames:", [str(p) for p in out_pngs])
        return

    # Full production bake: dual-depth collection split (ZERO clip-plane slicing!) -> assets/vfx/
    vfx_dir = repo_root / "assets" / "vfx"
    vfx_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = vfx_dir / "_tmp_cycles"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    cam_data = scene.camera.data
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0

    def render_pass(pass_dir: Path, n_frames: int) -> None:
        pass_dir.mkdir(parents=True, exist_ok=True)
        for f in range(1, n_frames + 1):
            p = pass_dir / f"f_{f:04d}.png"
            scene.frame_set(f)
            scene.render.filepath = str(p)
            bpy.ops.render.render(write_still=True)

    if args.only in ("all", "vanish"):
        vanish_erosion, v_back, v_front = _animate_vanish_scene(
            scene, proto_rig, proto_meshes, fly_action, fly_slot, feather_mesh, wisp_mesh
        )
        vanish_back_dir = tmp_root / "vanish_back"
        vanish_front_dir = tmp_root / "vanish_front"
        _set_layer_visibility(v_back, v_front, show_back=True, show_front=False)
        render_pass(vanish_back_dir, VANISH_FRAMES)
        _set_layer_visibility(v_back, v_front, show_back=False, show_front=True)
        render_pass(vanish_front_dir, VANISH_FRAMES)
        _pack_png_sequence_to_plates(
            vanish_back_dir,
            VANISH_FRAMES,
            vfx_dir / "vanish_back_rgb.mp4",
            vfx_dir / "vanish_back_alpha.mp4",
        )
        _pack_png_sequence_to_plates(
            vanish_front_dir,
            VANISH_FRAMES,
            vfx_dir / "vanish_rgb.mp4",
            vfx_dir / "vanish_alpha.mp4",
            erosion_u8=vanish_erosion,
            erosion_npz=vfx_dir / "vanish_erosion.npz",
        )

    blend_out = repo_root / "assets" / "blender" / "itachi_swarm_scene.blend"
    if args.only in ("all", "reappear"):
        reappear_erosion, r_back, r_front = _animate_reappear_scene(
            scene, proto_rig, proto_meshes, fly_action, fly_slot, feather_mesh, wisp_mesh
        )
        _set_layer_visibility(r_back, r_front, show_back=True, show_front=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        reappear_back_dir = tmp_root / "reappear_back"
        reappear_front_dir = tmp_root / "reappear_front"
        _set_layer_visibility(r_back, r_front, show_back=True, show_front=False)
        render_pass(reappear_back_dir, REAPPEAR_FRAMES)
        _set_layer_visibility(r_back, r_front, show_back=False, show_front=True)
        render_pass(reappear_front_dir, REAPPEAR_FRAMES)
        _pack_png_sequence_to_plates(
            reappear_back_dir,
            REAPPEAR_FRAMES,
            vfx_dir / "reappear_back_rgb.mp4",
            vfx_dir / "reappear_back_alpha.mp4",
        )
        _pack_png_sequence_to_plates(
            reappear_front_dir,
            REAPPEAR_FRAMES,
            vfx_dir / "reappear_rgb.mp4",
            vfx_dir / "reappear_alpha.mp4",
            erosion_u8=reappear_erosion,
            erosion_npz=vfx_dir / "reappear_erosion.npz",
        )

    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"Finished Blender Cycles VFX plate pack in {vfx_dir} and saved {blend_out}.")


if __name__ == "__main__":
    main()
