"""ModernGL 3.30 core offscreen GPU renderer for itachi-crow-fx."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np

from itachi_crow_fx.config import RenderingConfig, SwarmConfig
from itachi_crow_fx.meshes import (
    CrowAnimData,
    MeshData,
    build_billboard_quad_mesh,
    build_feather_mesh,
    load_crow_mesh,
    try_load_crow_anim,
)
from itachi_crow_fx.shaders import (
    COMPOSITE_FRAG,
    CROW_FRAG,
    CROW_VAT_VERT,
    CROW_VERT,
    FEATHER_FRAG,
    FEATHER_VERT,
    FULLSCREEN_VERT,
    IRIS_FRAG,
    PLATE_OVERLAY_FRAG,
    POSTFX_FRAG,
    SMOKE_FRAG,
    SMOKE_VERT,
)
from itachi_crow_fx.swarm import EROSION_HEIGHT, EROSION_WIDTH

INSTANCE_FLOATS = 12


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    raw = hex_color.lstrip("#")
    return (
        int(raw[0:2], 16) / 255.0,
        int(raw[2:4], 16) / 255.0,
        int(raw[4:6], 16) / 255.0,
    )


def build_projection_matrix(
    fov_y_deg: float,
    aspect: float,
    near: float = 0.1,
    far: float = 50.0,
) -> np.ndarray:
    """Build a row-major perspective matrix matching OpenCV top-left FBO convention.

    Sets M[1, 1] = -f so positive world +Y maps upward toward row 0 of the
    readback frame without requiring a per-frame CPU vertical flip.
    """
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / max(1e-4, aspect)
    proj[1, 1] = -f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj


@dataclass(frozen=True, slots=True)
class RenderParams:
    """Per-frame uniform values driving the 4-pass GPU composition pipeline."""

    dissolve: float = 0.0
    bg_gain: float = 1.0
    time_s: float = 0.0
    left_iris_xy: tuple[float, float] | None = None
    right_iris_xy: tuple[float, float] | None = None
    iris_intensity: float = 0.0
    impact_pulse: float = 0.0
    chromatic_aberration: float = 0.0
    vignette: float = 0.0
    monochrome: bool = False
    use_erosion_mask: bool = False
    shadow_strength: float = 0.0
    left_iris_radius: float = 0.0085
    right_iris_radius: float = 0.0085
    left_eye_box: tuple[float, float, float, float] | None = None
    right_eye_box: tuple[float, float, float, float] | None = None
    camera_shake: float = 0.0
    film_grain: float = 0.018
    plate_black_floor: tuple[float, float, float] = (0.02, 0.02, 0.025)
    plate_color_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    aura_intensity: float = 0.0
    camera_zoom: float = 0.0


class ModernGLRenderer:
    """Offscreen OpenGL 3.30 core multi-pass VFX compositor and instanced renderer."""

    def __init__(
        self,
        width: int,
        height: int,
        render_config: RenderingConfig,
        swarm_config: SwarmConfig,
        *,
        base_dir: Path | None = None,
        fov_y_deg: float = 45.0,
    ) -> None:
        self._width = width
        self._height = height
        self._render_config = render_config
        self._crow_albedo = _hex_to_rgb01(render_config.crow_albedo_hex)
        self._released = False
        self._last_bg_key: tuple[int, int] | None = None

        self._ctx = moderngl.create_standalone_context(require=330)
        self._ctx.disable(moderngl.CULL_FACE)

        proj_bytes = build_projection_matrix(fov_y_deg, width / max(1, height)).T.tobytes()

        # Framebuffers & textures (zero-copy top-left RGB readback convention).
        self._scene_tex = self._ctx.texture((width, height), components=4, dtype="f1")
        self._scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._scene_tex.repeat_x = False
        self._scene_tex.repeat_y = False
        self._scene_depth = self._ctx.depth_renderbuffer((width, height))
        self._scene_fbo = self._ctx.framebuffer(
            color_attachments=[self._scene_tex],
            depth_attachment=self._scene_depth,
        )

        self._output_tex = self._ctx.texture((width, height), components=3, dtype="f1")
        self._output_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._output_fbo = self._ctx.framebuffer(color_attachments=[self._output_tex])

        self._cam_tex = self._ctx.texture((width, height), components=3, dtype="f1")
        self._cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._cam_tex.repeat_x = False
        self._cam_tex.repeat_y = False

        self._bg_tex = self._ctx.texture((width, height), components=3, dtype="f1")
        self._bg_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._bg_tex.repeat_x = False
        self._bg_tex.repeat_y = False
        self._bg_tex.write(np.zeros((height, width, 3), dtype=np.uint8))

        self._mask_tex = self._ctx.texture((width, height), components=1, dtype="f4")
        self._mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._mask_tex.repeat_x = False
        self._mask_tex.repeat_y = False
        self._mask_tex.write(np.zeros((height, width), dtype=np.float32))

        self._erosion_tex = self._ctx.texture(
            (EROSION_WIDTH, EROSION_HEIGHT),
            components=1,
            dtype="f4",
        )
        self._erosion_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._erosion_tex.repeat_x = False
        self._erosion_tex.repeat_y = False
        self._erosion_tex.write(np.zeros((EROSION_HEIGHT, EROSION_WIDTH), dtype=np.float32))

        self._plate_rgb_tex = self._ctx.texture((width, height), components=3, dtype="f1")
        self._plate_rgb_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._plate_rgb_tex.repeat_x = False
        self._plate_rgb_tex.repeat_y = False

        self._plate_alpha_tex = self._ctx.texture((width, height), components=1, dtype="f1")
        self._plate_alpha_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._plate_alpha_tex.repeat_x = False
        self._plate_alpha_tex.repeat_y = False

        self._back_plate_rgb_tex = self._ctx.texture((width, height), components=3, dtype="f1")
        self._back_plate_rgb_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._back_plate_rgb_tex.repeat_x = False
        self._back_plate_rgb_tex.repeat_y = False

        self._back_plate_alpha_tex = self._ctx.texture((width, height), components=1, dtype="f1")
        self._back_plate_alpha_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._back_plate_alpha_tex.repeat_x = False
        self._back_plate_alpha_tex.repeat_y = False

        # Shader programs
        self._composite_prog = self._ctx.program(
            vertex_shader=FULLSCREEN_VERT,
            fragment_shader=COMPOSITE_FRAG,
        )
        self._composite_prog["u_cam_tex"] = 0
        self._composite_prog["u_bg_tex"] = 1
        self._composite_prog["u_mask_tex"] = 2
        self._composite_prog["u_erosion_tex"] = 3
        self._composite_prog["u_resolution"] = (float(width), float(height))

        self._iris_prog = self._ctx.program(
            vertex_shader=FULLSCREEN_VERT,
            fragment_shader=IRIS_FRAG,
        )
        self._iris_prog["u_mask_tex"] = 2
        self._iris_prog["u_erosion_tex"] = 3
        self._iris_prog["u_resolution"] = (float(width), float(height))

        self._smoke_prog = self._ctx.program(
            vertex_shader=SMOKE_VERT,
            fragment_shader=SMOKE_FRAG,
        )
        self._smoke_prog["u_proj"].write(proj_bytes)

        crow_anim: CrowAnimData | None = None
        if not render_config.custom_crow_obj.strip() and render_config.crow_anim_npz.strip():
            crow_anim = try_load_crow_anim(render_config.crow_anim_npz, base_dir=base_dir)

        self._use_vat = crow_anim is not None
        self._vat_pos_tex: moderngl.Texture | None = None
        self._vat_norm_tex: moderngl.Texture | None = None

        self._crow_prog = self._ctx.program(
            vertex_shader=CROW_VAT_VERT if self._use_vat else CROW_VERT,
            fragment_shader=CROW_FRAG,
        )
        self._crow_prog["u_proj"].write(proj_bytes)
        self._crow_prog["u_crow_albedo"] = self._crow_albedo
        self._crow_prog["u_rim_intensity"] = float(render_config.rim_light_intensity)
        self._crow_prog["u_motion_blur"] = float(render_config.motion_blur_strength)

        if crow_anim is not None:
            v_cnt = crow_anim.vertex_count
            f_cnt = crow_anim.frame_count
            pos_rgba = np.ones((f_cnt, v_cnt, 4), dtype=np.float32)
            pos_rgba[:, :, :3] = crow_anim.positions
            norm_rgba = np.zeros((f_cnt, v_cnt, 4), dtype=np.float32)
            norm_rgba[:, :, :3] = crow_anim.normals

            self._vat_pos_tex = self._ctx.texture((v_cnt, f_cnt), components=4, dtype="f4")
            self._vat_pos_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._vat_pos_tex.repeat_x = False
            self._vat_pos_tex.repeat_y = False
            self._vat_pos_tex.write(np.ascontiguousarray(pos_rgba).tobytes())

            self._vat_norm_tex = self._ctx.texture((v_cnt, f_cnt), components=4, dtype="f4")
            self._vat_norm_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._vat_norm_tex.repeat_x = False
            self._vat_norm_tex.repeat_y = False
            self._vat_norm_tex.write(np.ascontiguousarray(norm_rgba).tobytes())

            self._crow_prog["u_vat_pos_tex"] = 4
            self._crow_prog["u_vat_norm_tex"] = 5
            self._crow_prog["u_loop_frames"] = int(crow_anim.loop_frames)
            self._crow_prog["u_tuck_frame"] = int(crow_anim.tuck_frame)
            self._crow_prog["u_anim_fps"] = float(crow_anim.anim_fps)

        self._feather_prog = self._ctx.program(
            vertex_shader=FEATHER_VERT,
            fragment_shader=FEATHER_FRAG,
        )
        self._feather_prog["u_proj"].write(proj_bytes)
        self._feather_prog["u_crow_albedo"] = self._crow_albedo
        self._feather_prog["u_rim_intensity"] = float(render_config.rim_light_intensity)

        self._postfx_prog = self._ctx.program(
            vertex_shader=FULLSCREEN_VERT,
            fragment_shader=POSTFX_FRAG,
        )
        self._postfx_prog["u_scene_tex"] = 0

        self._plate_prog = self._ctx.program(
            vertex_shader=FULLSCREEN_VERT,
            fragment_shader=PLATE_OVERLAY_FRAG,
        )
        self._plate_prog["u_plate_rgb_tex"] = 6
        self._plate_prog["u_plate_alpha_tex"] = 7

        # Static mesh buffers & VAOs
        quad_mesh = build_billboard_quad_mesh()
        feather_mesh = build_feather_mesh()

        self._quad_vbo, self._quad_ibo = self._upload_mesh(quad_mesh)
        if crow_anim is not None:
            vids = np.arange(crow_anim.vertex_count, dtype=np.float32)
            self._crow_vbo = self._ctx.buffer(vids.tobytes())
            self._crow_ibo = self._ctx.buffer(
                np.ascontiguousarray(crow_anim.indices, dtype=np.uint32).tobytes()
            )
            crow_mesh_layout = "1f"
            crow_mesh_attrs: tuple[str, ...] = ("a_vid",)
        else:
            crow_mesh = load_crow_mesh(render_config.custom_crow_obj, base_dir=base_dir)
            self._crow_vbo, self._crow_ibo = self._upload_mesh(crow_mesh)
            crow_mesh_layout = crow_mesh.layout
            crow_mesh_attrs = crow_mesh.attributes
        self._feather_vbo, self._feather_ibo = self._upload_mesh(feather_mesh)

        self._composite_vao = self._ctx.vertex_array(
            self._composite_prog,
            [(self._quad_vbo, quad_mesh.layout, *quad_mesh.attributes)],
            index_buffer=self._quad_ibo,
        )
        self._iris_vao = self._ctx.vertex_array(
            self._iris_prog,
            [(self._quad_vbo, quad_mesh.layout, *quad_mesh.attributes)],
            index_buffer=self._quad_ibo,
        )
        self._postfx_vao = self._ctx.vertex_array(
            self._postfx_prog,
            [(self._quad_vbo, quad_mesh.layout, *quad_mesh.attributes)],
            index_buffer=self._quad_ibo,
        )
        self._plate_vao = self._ctx.vertex_array(
            self._plate_prog,
            [(self._quad_vbo, quad_mesh.layout, *quad_mesh.attributes)],
            index_buffer=self._quad_ibo,
        )

        # Pre-allocated dynamic instance VBOs (zero per-frame heap allocations).
        stride_bytes = INSTANCE_FLOATS * 4
        self._smoke_inst_vbo = self._ctx.buffer(
            reserve=max(1, swarm_config.smoke_pool_size) * stride_bytes,
            dynamic=True,
        )
        self._crow_inst_vbo = self._ctx.buffer(
            reserve=max(1, swarm_config.crow_pool_size) * stride_bytes,
            dynamic=True,
        )
        self._feather_inst_vbo = self._ctx.buffer(
            reserve=max(1, swarm_config.feather_pool_size) * stride_bytes,
            dynamic=True,
        )

        self._smoke_vao = self._ctx.vertex_array(
            self._smoke_prog,
            [
                (self._quad_vbo, quad_mesh.layout, *quad_mesh.attributes),
                (
                    self._smoke_inst_vbo,
                    "3f 12x 1f 1f 1f 1f 1f 4x /i",
                    "i_pos",
                    "i_scale",
                    "i_phase",
                    "i_alpha",
                    "i_bank",
                    "i_life",
                ),
            ],
            index_buffer=self._quad_ibo,
        )
        if self._use_vat:
            self._crow_vao = self._ctx.vertex_array(
                self._crow_prog,
                [
                    (self._crow_vbo, crow_mesh_layout, *crow_mesh_attrs),
                    (
                        self._crow_inst_vbo,
                        "3f 3f 1f 1f 1f 1f 1f 4x /i",
                        "i_pos",
                        "i_vel",
                        "i_scale",
                        "i_phase",
                        "i_alpha",
                        "i_bank",
                        "i_life",
                    ),
                ],
                index_buffer=self._crow_ibo,
            )
        else:
            self._crow_vao = self._ctx.vertex_array(
                self._crow_prog,
                [
                    (self._crow_vbo, crow_mesh_layout, *crow_mesh_attrs),
                    (
                        self._crow_inst_vbo,
                        "3f 3f 1f 1f 1f 1f 8x /i",
                        "i_pos",
                        "i_vel",
                        "i_scale",
                        "i_phase",
                        "i_alpha",
                        "i_bank",
                    ),
                ],
                index_buffer=self._crow_ibo,
            )
        self._feather_vao = self._ctx.vertex_array(
            self._feather_prog,
            [
                (self._feather_vbo, feather_mesh.layout, *feather_mesh.attributes),
                (
                    self._feather_inst_vbo,
                    "3f 12x 1f 1f 1f 1f 8x /i",
                    "i_pos",
                    "i_scale",
                    "i_phase",
                    "i_alpha",
                    "i_bank",
                ),
            ],
            index_buffer=self._feather_ibo,
        )

        self._readback_buf = bytearray(width * height * 3)

    @property
    def gl_info(self) -> dict[str, object]:
        return dict(self._ctx.info)

    def _upload_mesh(self, mesh: MeshData) -> tuple[moderngl.Buffer, moderngl.Buffer]:
        vbo = self._ctx.buffer(mesh.vertices.tobytes())
        ibo = self._ctx.buffer(mesh.indices.tobytes())
        return vbo, ibo

    @staticmethod
    def _upload_instances(
        vbo: moderngl.Buffer,
        instances: np.ndarray | None,
        count: int | None,
    ) -> int:
        if instances is None or instances.size == 0:
            return 0
        active = instances.shape[0] if count is None else min(count, instances.shape[0])
        if active <= 0:
            return 0
        slice_arr = np.ascontiguousarray(instances[:active], dtype=np.float32)
        if slice_arr.nbytes > vbo.size:
            vbo.orphan(size=slice_arr.nbytes)
        else:
            vbo.orphan()
        vbo.write(slice_arr)
        return active

    def render(
        self,
        cam_rgb: np.ndarray,
        params: RenderParams,
        *,
        bg_rgb: np.ndarray | None = None,
        person_mask: np.ndarray | None = None,
        erosion_mask: np.ndarray | None = None,
        smoke_instances: np.ndarray | None = None,
        smoke_count: int | None = None,
        crow_instances: np.ndarray | None = None,
        crow_count: int | None = None,
        feather_instances: np.ndarray | None = None,
        feather_count: int | None = None,
        plate_rgb: np.ndarray | None = None,
        plate_alpha: np.ndarray | None = None,
        plate_offset_uv: tuple[float, float] = (0.0, 0.0),
        plate_scale: float = 1.0,
        back_plate_rgb: np.ndarray | None = None,
        back_plate_alpha: np.ndarray | None = None,
    ) -> np.ndarray:
        """Execute the 4-pass GPU pipeline and return a clean HUD-free RGB uint8 frame."""
        if self._released:
            raise RuntimeError("ModernGLRenderer has already been released.")

        has_back_plate = back_plate_rgb is not None and back_plate_alpha is not None
        has_front_plate = plate_rgb is not None and plate_alpha is not None

        if params.dissolve < 0.999 or params.use_erosion_mask:
            self._cam_tex.write(np.ascontiguousarray(cam_rgb, dtype=np.uint8))
        if bg_rgb is not None:
            bg_contig = np.ascontiguousarray(bg_rgb, dtype=np.uint8)
            bg_key = (bg_contig.ctypes.data, bg_contig.nbytes)
            if bg_key != self._last_bg_key:
                self._bg_tex.write(bg_contig)
                self._last_bg_key = bg_key
        if person_mask is not None and (
            0.001 < params.dissolve < 0.999
            or params.use_erosion_mask
            or params.shadow_strength > 0.001
            or has_back_plate
            or params.iris_intensity > 0.001
        ):
            self._mask_tex.write(np.ascontiguousarray(person_mask, dtype=np.float32))
        if erosion_mask is not None and params.use_erosion_mask:
            self._erosion_tex.write(np.ascontiguousarray(erosion_mask, dtype=np.float32))

        self._scene_fbo.use()
        self._ctx.viewport = (0, 0, self._width, self._height)

        # Pass 1: Composite, Crow-Coupled Erosion & Dual-Depth Room/Shadow/Back-Crows
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.disable(moderngl.BLEND)
        self._cam_tex.use(0)
        self._bg_tex.use(1)
        self._mask_tex.use(2)
        self._erosion_tex.use(3)
        self._composite_prog["u_dissolve"] = float(np.clip(params.dissolve, 0.0, 1.0))
        self._composite_prog["u_bg_gain"] = float(params.bg_gain)
        self._composite_prog["u_time"] = float(params.time_s)
        self._composite_prog["u_use_erosion"] = 1.0 if params.use_erosion_mask else 0.0
        self._composite_prog["u_shadow_strength"] = float(max(0.0, params.shadow_strength))
        self._composite_prog["u_erosion_offset"] = (
            float(plate_offset_uv[0]),
            float(plate_offset_uv[1]),
        )
        self._composite_prog["u_erosion_scale"] = float(plate_scale)

        if has_back_plate:
            assert back_plate_rgb is not None and back_plate_alpha is not None
            self._composite_prog["u_layer_mode"] = 1.0  # Room background only
            self._composite_vao.render()

            self._back_plate_rgb_tex.write(np.ascontiguousarray(back_plate_rgb, dtype=np.uint8))
            self._back_plate_alpha_tex.write(np.ascontiguousarray(back_plate_alpha, dtype=np.uint8))

            self._ctx.enable(moderngl.BLEND)
            self._plate_prog["u_plate_offset"] = (
                float(plate_offset_uv[0]),
                float(plate_offset_uv[1]),
            )
            self._plate_prog["u_plate_scale"] = float(plate_scale)
            self._plate_prog["u_bg_gain"] = float(params.bg_gain)
            self._plate_prog["u_black_floor"] = tuple(float(c) for c in params.plate_black_floor)
            self._plate_prog["u_color_tint"] = tuple(float(c) for c in params.plate_color_tint)

            # Soft wall shadow from back & front crows onto background room wall
            self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._plate_prog["u_shadow_mode"] = 1.0
            self._plate_prog["u_shadow_offset"] = (0.014, 0.018)
            self._back_plate_rgb_tex.use(6)
            self._back_plate_alpha_tex.use(7)
            self._plate_vao.render()

            # Back-layer Cycles crows behind eroded user silhouette
            self._ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            self._plate_prog["u_shadow_mode"] = 0.0
            self._plate_prog["u_shadow_offset"] = (0.0, 0.0)
            self._plate_vao.render()

            # Eroded person silhouette on top of back-layer crows
            self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._cam_tex.use(0)
            self._bg_tex.use(1)
            self._mask_tex.use(2)
            self._erosion_tex.use(3)
            self._composite_prog["u_layer_mode"] = 2.0
            self._composite_vao.render()
            self._ctx.disable(moderngl.BLEND)
        else:
            self._composite_prog["u_layer_mode"] = 0.0
            self._composite_vao.render()

        # Pass 2: 3D Eyelid-Clipped Mangekyou Sharingan Overlay (clipped by person survival)
        if params.iris_intensity > 0.001 and (
            params.left_iris_xy is not None or params.right_iris_xy is not None
        ):
            self._ctx.enable(moderngl.BLEND)
            self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._mask_tex.use(2)
            self._erosion_tex.use(3)
            left_xy = params.left_iris_xy or (0.0, 0.0)
            right_xy = params.right_iris_xy or (0.0, 0.0)
            self._iris_prog["u_left_iris"] = left_xy
            self._iris_prog["u_right_iris"] = right_xy
            self._iris_prog["u_left_valid"] = 1.0 if params.left_iris_xy is not None else 0.0
            self._iris_prog["u_right_valid"] = 1.0 if params.right_iris_xy is not None else 0.0
            self._iris_prog["u_left_radius"] = float(params.left_iris_radius)
            self._iris_prog["u_right_radius"] = float(params.right_iris_radius)
            self._iris_prog["u_left_eye_box"] = (
                params.left_eye_box if params.left_eye_box is not None else (*left_xy, 0.0, 0.0)
            )
            self._iris_prog["u_right_eye_box"] = (
                params.right_eye_box if params.right_eye_box is not None else (*right_xy, 0.0, 0.0)
            )
            self._iris_prog["u_time"] = float(params.time_s)
            self._iris_prog["u_dissolve"] = float(np.clip(params.dissolve, 0.0, 1.0))
            self._iris_prog["u_use_erosion"] = 1.0 if params.use_erosion_mask else 0.0
            self._iris_prog["u_has_mask"] = 1.0 if person_mask is not None else 0.0
            self._iris_prog["u_erosion_offset"] = (
                float(plate_offset_uv[0]),
                float(plate_offset_uv[1]),
            )
            self._iris_prog["u_erosion_scale"] = float(plate_scale)
            self._iris_prog["u_iris_intensity"] = float(
                params.iris_intensity * self._render_config.iris_glow_intensity
            )
            self._iris_vao.render()

        # Pass 3: Instanced Particles (Smoke -> 7-Tap Motion-Blurred Crows -> Feathers)
        self._ctx.enable(moderngl.BLEND)
        self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        smoke_n = self._upload_instances(self._smoke_inst_vbo, smoke_instances, smoke_count)
        if smoke_n > 0:
            self._ctx.disable(moderngl.DEPTH_TEST)
            self._smoke_prog["u_time"] = float(params.time_s)
            self._smoke_vao.render(instances=smoke_n)

        crow_n = self._upload_instances(self._crow_inst_vbo, crow_instances, crow_count)
        if crow_n > 0:
            # Clear ONLY depth buffer on _scene_fbo; Framebuffer.use() applies color/depth masks.
            self._scene_fbo.color_mask = (False, False, False, False)
            self._scene_fbo.depth_mask = True
            self._scene_fbo.use()
            self._scene_fbo.clear(depth=1.0)
            self._scene_fbo.color_mask = (True, True, True, True)
            self._scene_fbo.use()

            self._ctx.enable(moderngl.DEPTH_TEST)
            if self._vat_pos_tex is not None and self._vat_norm_tex is not None:
                self._vat_pos_tex.use(4)
                self._vat_norm_tex.use(5)
            self._crow_prog["u_time"] = float(params.time_s)

            samples = max(1, int(self._render_config.motion_blur_samples))
            shutter_span = 0.048 * float(self._render_config.motion_blur_strength)
            if samples > 1 and shutter_span > 1e-4:
                self._scene_fbo.depth_mask = False
                self._scene_fbo.use()
                denom = float(samples - 1)
                for k in range(samples):
                    frac = k / denom  # 0.0 (trailing edge) -> 1.0 (current frame)
                    bell = 0.55 + 0.45 * math.sin(frac * math.pi)
                    weight = min(0.82, (2.7 / samples) * bell)
                    self._crow_prog["u_shutter_dt"] = -shutter_span * (1.0 - frac)
                    self._crow_prog["u_sample_weight"] = weight
                    self._crow_vao.render(instances=crow_n)
                self._scene_fbo.depth_mask = True
                self._scene_fbo.use()
            else:
                self._scene_fbo.depth_mask = True
                self._scene_fbo.use()
                self._crow_prog["u_shutter_dt"] = 0.0
                self._crow_prog["u_sample_weight"] = 0.96
                self._crow_vao.render(instances=crow_n)

        feather_n = self._upload_instances(
            self._feather_inst_vbo,
            feather_instances,
            feather_count,
        )
        if feather_n > 0:
            self._ctx.enable(moderngl.DEPTH_TEST)
            self._scene_fbo.depth_mask = False
            self._scene_fbo.use()
            self._feather_prog["u_time"] = float(params.time_s)
            self._feather_vao.render(instances=feather_n)
            self._scene_fbo.depth_mask = True
            self._scene_fbo.use()

        # Pass 3B: Pre-rendered Blender Cycles Premultiplied RGBA Plate Overlay (front layer)
        if has_front_plate:
            assert plate_rgb is not None and plate_alpha is not None
            rgb_in = np.ascontiguousarray(plate_rgb, dtype=np.uint8)
            alpha_in = np.ascontiguousarray(plate_alpha, dtype=np.uint8)
            self._plate_rgb_tex.write(rgb_in)
            self._plate_alpha_tex.write(alpha_in)
            self._ctx.disable(moderngl.DEPTH_TEST)
            self._ctx.enable(moderngl.BLEND)
            self._ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
            self._plate_rgb_tex.use(6)
            self._plate_alpha_tex.use(7)
            self._plate_prog["u_plate_offset"] = (
                float(plate_offset_uv[0]),
                float(plate_offset_uv[1]),
            )
            self._plate_prog["u_plate_scale"] = float(plate_scale)
            self._plate_prog["u_bg_gain"] = float(params.bg_gain)
            self._plate_prog["u_black_floor"] = tuple(float(c) for c in params.plate_black_floor)
            self._plate_prog["u_color_tint"] = tuple(float(c) for c in params.plate_color_tint)
            self._plate_prog["u_shadow_mode"] = 0.0
            self._plate_prog["u_shadow_offset"] = (0.0, 0.0)
            self._plate_vao.render()

        # Pass 4: PostFX -> clean RGB8 output FBO
        self._output_fbo.use()
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.disable(moderngl.BLEND)
        self._scene_tex.use(0)
        self._postfx_prog["u_impact_pulse"] = float(np.clip(params.impact_pulse, 0.0, 1.0))
        self._postfx_prog["u_chromatic_aberration"] = float(max(0.0, params.chromatic_aberration))
        self._postfx_prog["u_vignette"] = float(max(0.0, params.vignette))
        self._postfx_prog["u_monochrome"] = 1.0 if params.monochrome else 0.0
        self._postfx_prog["u_time"] = float(params.time_s)
        self._postfx_prog["u_camera_shake"] = float(max(0.0, params.camera_shake))
        self._postfx_prog["u_film_grain"] = float(max(0.0, params.film_grain))
        self._postfx_prog["u_aura"] = float(np.clip(params.aura_intensity, 0.0, 1.0))
        self._postfx_prog["u_camera_zoom"] = float(max(0.0, params.camera_zoom))
        self._postfx_vao.render()

        self._output_fbo.read_into(self._readback_buf, components=3)
        clean_rgb = np.frombuffer(self._readback_buf, dtype=np.uint8).reshape(
            (self._height, self._width, 3)
        )
        return clean_rgb.copy()

    def release(self) -> None:
        """Release all ModernGL buffers, VAOs, programs, FBOs, and context."""
        if self._released:
            return
        self._released = True

        for obj in (
            self._smoke_vao,
            self._crow_vao,
            self._feather_vao,
            self._composite_vao,
            self._iris_vao,
            self._postfx_vao,
            self._plate_vao,
            self._smoke_inst_vbo,
            self._crow_inst_vbo,
            self._feather_inst_vbo,
            self._quad_vbo,
            self._quad_ibo,
            self._crow_vbo,
            self._crow_ibo,
            self._feather_vbo,
            self._feather_ibo,
            self._composite_prog,
            self._iris_prog,
            self._smoke_prog,
            self._crow_prog,
            self._feather_prog,
            self._postfx_prog,
            self._plate_prog,
            self._scene_fbo,
            self._output_fbo,
            self._scene_depth,
            self._scene_tex,
            self._output_tex,
            self._cam_tex,
            self._bg_tex,
            self._mask_tex,
            self._erosion_tex,
            self._plate_rgb_tex,
            self._plate_alpha_tex,
            self._back_plate_rgb_tex,
            self._back_plate_alpha_tex,
        ):
            obj.release()
        if self._vat_pos_tex is not None:
            self._vat_pos_tex.release()
        if self._vat_norm_tex is not None:
            self._vat_norm_tex.release()
        self._ctx.release()

    def __enter__(self) -> ModernGLRenderer:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
