"""GLSL 330 core vertex and fragment shaders for the 4-pass ModernGL pipeline."""

from __future__ import annotations

_NOISE_GLSL = """
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm3(vec2 p) {
    float val = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 3; i++) {
        val += amp * valueNoise(p);
        p = p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return val;
}
"""

FULLSCREEN_VERT = """
#version 330 core
in vec2 a_pos;
in vec2 a_uv;
out vec2 v_uv;

void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos * 2.0, 0.0, 1.0);
}
"""

COMPOSITE_FRAG = (
    """
#version 330 core
in vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_cam_tex;
uniform sampler2D u_bg_tex;
uniform sampler2D u_mask_tex;
uniform sampler2D u_erosion_tex;
uniform float u_dissolve;
uniform float u_bg_gain;
uniform float u_time;
uniform vec2 u_resolution;
uniform float u_use_erosion;
uniform float u_shadow_strength;
"""
    + _NOISE_GLSL
    + """
void main() {
    vec3 cam_col = texture(u_cam_tex, v_uv).rgb;
    if (u_dissolve <= 0.001 && u_use_erosion < 0.5 && u_shadow_strength <= 0.001) {
        f_color = vec4(cam_col, 1.0);
        return;
    }

    vec3 bg_col = clamp(texture(u_bg_tex, v_uv).rgb * u_bg_gain, 0.0, 1.0);
    if (u_dissolve >= 0.999 && u_use_erosion < 0.5 && u_shadow_strength <= 0.001) {
        f_color = vec4(bg_col, 1.0);
        return;
    }

    float mask = clamp(texture(u_mask_tex, v_uv).r, 0.0, 1.0);
    float aspect = u_resolution.x / max(1.0, u_resolution.y);

    float person_alpha = 0.0;
    float char_band = 0.0;

    if (u_use_erosion > 0.5) {
        float er = clamp(texture(u_erosion_tex, v_uv).r, 0.0, 1.0);
        float n = fbm3(vec2(v_uv.x * aspect, v_uv.y) * 4.2 + vec2(0.0, -u_time * 0.25));
        float edge_mask = smoothstep(0.0, 0.22, er) * smoothstep(1.0, 0.78, er);
        float warped_er = clamp(er + (n - 0.5) * 0.36 * edge_mask, 0.0, 1.0);

        float survive = smoothstep(0.62, 0.24, warped_er);
        person_alpha = mask * survive;
        char_band = mask * (1.0 - survive) * smoothstep(0.90, 0.28, warped_er);
    } else {
        vec2 noise_uv = vec2(v_uv.x * aspect, v_uv.y) * 4.6 + vec2(0.0, -u_time * 0.35);
        float n = fbm3(noise_uv);
        float threshold = clamp(u_dissolve * 1.18 - 0.09 + (1.0 - v_uv.y) * 0.06, 0.0, 1.12);
        float edge_w = 0.16;
        float survive = smoothstep(threshold - edge_w, threshold + edge_w, n);
        person_alpha = mask * survive;
        char_band = mask * (1.0 - survive) * smoothstep(threshold - edge_w * 2.2, threshold, n);
    }

    if (u_shadow_strength > 0.001) {
        float shadow_mask = mask * (1.0 - person_alpha);
        bg_col *= 1.0 - clamp(u_shadow_strength * shadow_mask * 0.48, 0.0, 0.55);
    }

    vec3 ink_edge = vec3(0.02, 0.02, 0.03);
    vec3 body_col = mix(cam_col, ink_edge, clamp(char_band * 0.95, 0.0, 1.0));
    vec3 comp = mix(bg_col, body_col, person_alpha);
    f_color = vec4(comp, 1.0);
}
"""
)

IRIS_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;

uniform vec2 u_left_iris;
uniform vec2 u_right_iris;
uniform float u_left_valid;
uniform float u_right_valid;
uniform float u_iris_intensity;
uniform vec2 u_resolution;

float iris_bloom(vec2 uv, vec2 center, float aspect) {
    vec2 diff = (uv - center) * vec2(aspect, 1.0);
    float d = length(diff);
    float core = exp(-d * 165.0);
    float halo = exp(-d * 34.0) * 0.55;
    float ring = exp(-pow((d - 0.011) * 240.0, 2.0)) * 0.42;
    return core + halo + ring;
}

void main() {
    if (u_iris_intensity <= 0.001) {
        discard;
    }
    float aspect = u_resolution.x / max(1.0, u_resolution.y);
    float g = 0.0;
    if (u_left_valid > 0.5) {
        g += iris_bloom(v_uv, u_left_iris, aspect);
    }
    if (u_right_valid > 0.5) {
        g += iris_bloom(v_uv, u_right_iris, aspect);
    }
    vec3 crimson = vec3(1.0, 0.06, 0.07) * g * u_iris_intensity;
    f_color = vec4(crimson, clamp(g * u_iris_intensity, 0.0, 1.0));
}
"""

SMOKE_VERT = """
#version 330 core
in vec2 a_pos;
in vec2 a_uv;

in vec3 i_pos;
in float i_scale;
in float i_phase;
in float i_alpha;
in float i_bank;
in float i_life;

uniform mat4 u_proj;

out vec2 v_uv;
out float v_alpha;
out float v_phase;
out float v_life;

void main() {
    v_uv = a_uv;
    v_alpha = i_alpha;
    v_phase = i_phase;
    v_life = i_life;

    float c = cos(i_bank);
    float s = sin(i_bank);
    vec2 rotated = vec2(a_pos.x * c - a_pos.y * s, a_pos.x * s + a_pos.y * c);
    vec3 world_pos = i_pos + vec3(rotated * i_scale, 0.0);
    gl_Position = u_proj * vec4(world_pos, 1.0);
}
"""

SMOKE_FRAG = (
    """
#version 330 core
in vec2 v_uv;
in float v_alpha;
in float v_phase;
in float v_life;
out vec4 f_color;

uniform float u_time;
"""
    + _NOISE_GLSL
    + """
void main() {
    if (v_alpha <= 0.002) {
        discard;
    }
    vec2 centered = v_uv - 0.5;
    float r = length(centered) * 2.0;
    if (r >= 1.0) {
        discard;
    }

    vec2 p = v_uv * 3.6 + vec2(v_phase * 3.1, -u_time * 0.22 + v_life * 1.4);
    float n = fbm3(p);
    float radial = smoothstep(1.0, 0.12, r + (n - 0.5) * 0.48);
    float alpha = radial * v_alpha;
    if (alpha <= 0.003) {
        discard;
    }

    vec3 ink_dark = vec3(0.015, 0.016, 0.024);
    vec3 ink_mid = vec3(0.055, 0.058, 0.075);
    vec3 col = mix(ink_dark, ink_mid, n * 0.55);
    f_color = vec4(col, alpha);
}
"""
)

CROW_VERT = """
#version 330 core
in vec3 a_pos;
in vec3 a_normal;
in float a_wing_weight;

in vec3 i_pos;
in vec3 i_vel;
in float i_scale;
in float i_phase;
in float i_alpha;
in float i_bank;

uniform float u_time;
uniform float u_shutter_dt;
uniform float u_motion_blur;
uniform mat4 u_proj;

out vec3 v_normal;
out vec3 v_world_pos;
out float v_alpha;

void main() {
    v_alpha = i_alpha;

    float sample_time = u_time + u_shutter_dt;
    float speed = length(i_vel);
    float flap_freq = 10.5 + min(speed, 3.0) * 1.6;
    float phase = sample_time * flap_freq + i_phase;
    float shoulder_angle = sin(phase) * 0.62 - 0.08;
    float wrist_lag = sin(phase - 0.65) * 0.34 * max(0.0, a_wing_weight - 0.35);

    vec3 local_pos = a_pos;
    vec3 local_norm = a_normal;
    if (a_wing_weight > 0.001) {
        float side = a_pos.x >= 0.0 ? 1.0 : -1.0;
        float hinge_x = side * 0.055;
        float hinge_y = 0.016;
        float angle = side * (shoulder_angle * min(1.0, a_wing_weight * 1.35) + wrist_lag);
        float c_a = cos(angle);
        float s_a = sin(angle);
        float rx = local_pos.x - hinge_x;
        float ry = local_pos.y - hinge_y;
        local_pos.x = hinge_x + rx * c_a - ry * s_a;
        local_pos.y = hinge_y + rx * s_a + ry * c_a;
        local_norm = normalize(vec3(
            local_norm.x * c_a - local_norm.y * s_a,
            local_norm.x * s_a + local_norm.y * c_a,
            local_norm.z
        ));
    }

    vec3 forward = speed > 0.01 ? normalize(i_vel) : vec3(0.0, 0.0, 1.0);
    vec3 world_up = abs(forward.y) > 0.94 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 right0 = normalize(cross(world_up, forward));
    vec3 up0 = cross(forward, right0);

    float cb = cos(i_bank);
    float sb = sin(i_bank);
    vec3 right = right0 * cb + up0 * sb;
    vec3 up = -right0 * sb + up0 * cb;

    mat3 rot = mat3(right, up, forward);
    vec3 sample_center = i_pos + i_vel * u_shutter_dt;
    vec3 world_pos = sample_center + rot * (local_pos * i_scale);
    vec3 world_norm = normalize(rot * local_norm);

    // Subtle velocity stretch only on close lens passes to blend shutter taps seamlessly.
    float depth = abs(sample_center.z);
    float prox = smoothstep(2.4, 0.65, depth);
    float blur_stretch = clamp(prox * smoothstep(0.8, 2.2, speed) * u_motion_blur, 0.0, 1.0);
    float along = dot(world_pos - sample_center, forward);
    world_pos += forward * along * blur_stretch * 0.14;

    v_normal = world_norm;
    v_world_pos = world_pos;
    gl_Position = u_proj * vec4(world_pos, 1.0);
}
"""

CROW_FRAG = """
#version 330 core
in vec3 v_normal;
in vec3 v_world_pos;
in float v_alpha;

out vec4 f_color;

uniform vec3 u_crow_albedo;
uniform float u_rim_intensity;
uniform float u_sample_weight;

void main() {
    float alpha = clamp(v_alpha * u_sample_weight, 0.0, 1.0);
    if (alpha <= 0.004) {
        discard;
    }

    vec3 N = normalize(v_normal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(-v_world_pos);
    float ndotv = max(dot(N, V), 0.0);

    // Subtle dark-graphite Fresnel rim keeps overlapping crows legible without looking plastic.
    float fresnel = pow(1.0 - ndotv, 3.2);
    vec3 key_dir = normalize(vec3(0.30, 0.75, 0.55));
    float diff = max(dot(N, key_dir), 0.0) * 0.12;

    vec3 rim_color = vec3(0.20, 0.22, 0.26);
    vec3 col = u_crow_albedo + vec3(0.02, 0.022, 0.03) * diff + rim_color * fresnel * u_rim_intensity;
    f_color = vec4(col, alpha);
}
"""

FEATHER_VERT = """
#version 330 core
in vec3 a_pos;
in vec3 a_normal;
in vec2 a_uv;

in vec3 i_pos;
in float i_scale;
in float i_phase;
in float i_alpha;
in float i_bank;

uniform float u_time;
uniform mat4 u_proj;

out vec2 v_uv;
out vec3 v_normal;
out vec3 v_world_pos;
out float v_alpha;

mat3 rot_y(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

mat3 rot_x(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c);
}

mat3 rot_z(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0);
}

void main() {
    v_uv = a_uv;
    v_alpha = i_alpha;

    float spin_y = i_phase + u_time * 1.15;
    float pitch_x = sin(u_time * 1.85 + i_phase) * 0.75;
    mat3 rot = rot_y(spin_y) * rot_z(i_bank) * rot_x(pitch_x);

    vec3 world_pos = i_pos + rot * (a_pos * i_scale);
    v_normal = normalize(rot * a_normal);
    v_world_pos = world_pos;
    gl_Position = u_proj * vec4(world_pos, 1.0);
}
"""

FEATHER_FRAG = """
#version 330 core
in vec2 v_uv;
in vec3 v_normal;
in vec3 v_world_pos;
in float v_alpha;

out vec4 f_color;

uniform vec3 u_crow_albedo;
uniform float u_rim_intensity;

void main() {
    if (v_alpha <= 0.005) {
        discard;
    }

    float u = abs(v_uv.x - 0.5) * 2.0;
    float v = v_uv.y;
    float envelope = sin(clamp(v, 0.0, 1.0) * 3.14159265);
    float edge = smoothstep(envelope, max(0.0, envelope - 0.22), u);
    if (edge <= 0.02) {
        discard;
    }

    float quill = exp(-pow(u * 14.0, 2.0)) * 0.04;
    vec3 N = normalize(v_normal) * (gl_FrontFacing ? 1.0 : -1.0);
    vec3 V = normalize(-v_world_pos);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);

    vec3 col = u_crow_albedo + vec3(quill) + vec3(0.20, 0.22, 0.26) * fresnel * (u_rim_intensity * 0.65);
    f_color = vec4(col, v_alpha * edge);
}
"""

POSTFX_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_scene_tex;
uniform float u_impact_pulse;
uniform float u_chromatic_aberration;
uniform float u_vignette;
uniform float u_monochrome;

void main() {
    vec2 centered = v_uv - 0.5;
    float dist = length(centered);

    vec3 col;
    if (u_chromatic_aberration > 0.0001) {
        vec2 offset = centered * u_chromatic_aberration * (0.4 + dist);
        col.r = texture(u_scene_tex, clamp(v_uv + offset, 0.0, 1.0)).r;
        col.g = texture(u_scene_tex, v_uv).g;
        col.b = texture(u_scene_tex, clamp(v_uv - offset, 0.0, 1.0)).b;
    } else {
        col = texture(u_scene_tex, v_uv).rgb;
    }

    // Tsukuyomi Genjutsu flash: dark silhouettes invert to vivid blood red on slate gray.
    if (u_impact_pulse > 0.001) {
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        float dark_factor = smoothstep(0.56, 0.14, luma);
        vec3 slate_wall = vec3(0.36, 0.34, 0.36) * (0.65 + 0.50 * luma);
        vec3 blood_crimson = vec3(0.95, 0.03, 0.04);
        vec3 tsukuyomi = mix(slate_wall, blood_crimson, dark_factor);
        col = mix(col, tsukuyomi, clamp(u_impact_pulse, 0.0, 1.0));
    }

    if (u_monochrome > 0.5) {
        float gray = dot(col, vec3(0.299, 0.587, 0.114));
        float moody = clamp((gray - 0.5) * 1.12 + 0.5, 0.0, 1.0);
        col = mix(col * 0.22, vec3(moody), 0.85);
    }

    if (u_vignette > 0.001) {
        float vig = smoothstep(0.92, 0.28, dist * (0.85 + u_vignette * 0.75));
        col *= mix(1.0, vig, clamp(u_vignette, 0.0, 1.0));
    }

    f_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
