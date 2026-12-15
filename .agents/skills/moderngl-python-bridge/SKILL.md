---
name: moderngl-python-bridge
description: Bridges WebGL/Three.js particle and shader skills to Python 3.11 + NumPy + ModernGL (OpenGL 3.30 core) for real-time offscreen virtual webcam VFX pipelines. Use whenever implementing meshes.py, shaders.py, renderer.py, or translating GLSL/instancing concepts from particles-physics, particles-lifecycle, or shader-effects.
---

# ModernGL Python Bridge (GLSL 330 Core)

Use this skill to translate WebGL/Three.js concepts from `particles-physics`, `particles-lifecycle`, and `shader-effects` into clean, high-FPS Python + NumPy + `moderngl` code.

---

## 1. WebGL / Three.js -> ModernGL Translation Table

| Three.js / WebGL 1 Concept | ModernGL / OpenGL 3.30 Core Equivalent |
| :--- | :--- |
| `attribute vec3 position;` | `in vec3 a_pos;` |
| `varying vec2 vUv;` | `out vec2 v_uv;` (vertex) / `in vec2 v_uv;` (fragment) |
| `gl_FragColor = vec4(...);` | `out vec4 f_color;` then `f_color = vec4(...);` |
| `texture2D(uTex, uv)` | `texture(u_tex, uv)` |
| `InstancedBufferGeometry` | `ctx.vertex_array(prog, [(mesh_vbo, '...', ...), (inst_vbo, '... /i', ...)])` |
| `BufferAttribute.needsUpdate = true` | `inst_vbo.orphan(); inst_vbo.write(np_array.tobytes())` |
| `WebGLRenderTarget` | `tex = ctx.texture((w, h), 4); fbo = ctx.framebuffer(color_attachments=[tex], depth_attachment=ctx.depth_renderbuffer((w, h)))` |
| `ShaderMaterial({ transparent: true })` | `ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA` |

---

## 2. Standalone Offscreen Context & OpenCV Coordinate Orientation

When rendering offscreen (no GLFW window required if preview uses OpenCV):

```python
import moderngl
import numpy as np

ctx = moderngl.create_standalone_context(require=330)
color_tex = ctx.texture((width, height), components=3)  # RGB uint8 for vcam
depth_rb = ctx.depth_renderbuffer((width, height))
fbo = ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_rb)
```

### Avoiding Inverted Video Frames (Critical)
- OpenCV frames have origin at **top-left** `(0, 0)` and **BGR** channel order.
- OpenGL textures and `fbo.read()` have origin at **bottom-left**.
- **Cleanest zero-copy convention:**
  1. Convert webcam BGR -> RGB once (`cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`).
  2. Upload top-left RGB directly via `cam_tex.write(frame_rgb.tobytes())`.
  3. Sample with `v_uv = vec2(uv.x, 1.0 - uv.y)` in the fullscreen composite shader, OR read back and flip once. Keep the flip rule consistent across webcam texture, background plate, mask texture, iris coordinates, and 3D projection so nothing mirrors unexpectedly.

---

## 3. Zero-Allocation Hardware Instancing Pattern

Pre-allocate a contiguous NumPy `float32` array matching the per-instance VBO layout. Never allocate per-frame Python lists.

```python
# Per-instance layout (12 floats = 48 bytes):
# pos(3f), vel(3f), scale(1f), phase(1f), alpha(1f), bank(1f), life(1f), kind(1f)
INST_FLOATS = 12
instance_data = np.zeros((max_instances, INST_FLOATS), dtype=np.float32)
inst_vbo = ctx.buffer(reserve=instance_data.nbytes, dynamic=True)

vao = ctx.vertex_array(
    crow_prog,
    [
        (mesh_vbo, "3f 3f 1f", "a_pos", "a_normal", "a_wing_weight"),
        (inst_vbo, "3f 3f 1f 1f 1f 1f 1f 1f /i",
         "i_pos", "i_vel", "i_scale", "i_phase", "i_alpha", "i_bank", "i_life", "i_kind"),
    ],
    index_buffer=mesh_ibo,
)

# Each frame:
inst_vbo.orphan()
inst_vbo.write(instance_data[:active_count].tobytes())
vao.render(instances=active_count)
```

---

## 4. Articulated Wing Flapping in Vertex Shader

Instead of skeletal skinning, store `a_wing_weight` in `[0.0, 1.0]` per vertex (`0.0` on torso/head/beak/tail, ramping smoothly to `1.0` at wingtips):

```glsl
#version 330 core
in vec3 a_pos;
in vec3 a_normal;
in float a_wing_weight;

in vec3 i_pos;
in vec3 i_vel;
in float i_scale;
in float i_phase;

uniform float u_time;
uniform mat4 u_proj;

void main() {
    float flap_freq = 11.5;
    float flap = sin(u_time * flap_freq + i_phase) * 0.55;
    vec3 local_pos = a_pos;
    // Bend outer wing vertically and slightly inward on downstroke
    local_pos.y += flap * a_wing_weight * abs(a_pos.x);
    local_pos.x *= 1.0 - 0.12 * abs(flap) * a_wing_weight;

    // Align local +Z with velocity vector, scale, translate to i_pos...
    // Project with u_proj.
}
```

---

## 5. Directional Motion Blur for Foreground Crows

For fast crows whipping close to the virtual lens (`abs(i_pos.z)` small and `length(i_vel)` high):
- Compute projected screen-space velocity `v_screen_vel` in the vertex shader.
- Stretch silhouette subtly along velocity OR render a 3-tap soft motion trail / feather-edge alpha decay along `v_screen_vel` in the fragment shader, gated by proximity to the camera (`smoothstep(2.5, 0.6, depth)`).
- Combine with near-black albedo (`#0c0d11`) + cool Fresnel rim light (`pow(1.0 - max(dot(N, V), 0.0), 3.0) * u_rim_intensity`).

---

## 6. Red Iris Glow Pass (Screen-Space Bloom)

Pass normalized MediaPipe left/right iris UV centers (`u_left_iris`, `u_right_iris` in `[0, 1]`) and `u_iris_intensity` into the post-composite pass:
- Compute aspect-corrected distance `d = length((uv - iris_uv) * vec2(u_aspect, 1.0))`.
- Layer a tight crimson core (`exp(-d * 180.0)`) + wider soft scarlet halo (`exp(-d * 38.0) * 0.45`) with additive blending (`col += glow * u_iris_intensity`).
- Gate by `u_iris_intensity > 0.001` so idle frames pay near-zero cost.

---

## 7. Multi-Pass Render Order & Readback

Execute strictly in this order inside `renderer.py`:
1. **Pass 1 (Composite + Dissolve):** Fullscreen quad blending webcam RGB over clean background plate via smoothed mask + Simplex/FBM dissolve threshold (`u_dissolve`) and dark smoky burn edge. Depth test OFF.
2. **Pass 2 (Iris Glow):** Additive screen-space crimson bloom on left/right iris coordinates while `u_iris_intensity > 0`.
3. **Pass 3a (Dark Smoke Billboards):** Instanced camera-facing soft FBM smoke puffs, depth test OFF, alpha blending ON.
4. **Pass 3b (3D Articulated Crows):** Instanced 3D crows sorted back-to-front or with depth test ON, alpha blending ON.
5. **Pass 3c (Fluttering Feathers):** Instanced curved feathers with soft alpha fade.
6. **Pass 4 (PostFX):** Brief crimson high-contrast Impact Pulse (`0.00–0.12s`, disabled when `reduced_motion = true`), subtle chromatic aberration, edge vignette, and optional monochrome grading (`M`).
7. **Readback:** Read clean RGB uint8 frame (`1280x720x3`) from final FBO -> send untouched to `vcam.py`; pass a copy to `hud.py` for preview overlays.
