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
uniform vec2 u_erosion_offset;
uniform float u_erosion_scale;
uniform float u_layer_mode;
"""
    + _NOISE_GLSL
    + """
void main() {
    vec3 bg_col = clamp(texture(u_bg_tex, v_uv).rgb * u_bg_gain, 0.0, 1.0);
    if (u_layer_mode > 0.5 && u_layer_mode < 1.5) {
        f_color = vec4(bg_col, 1.0);
        return;
    }

    vec3 cam_col = texture(u_cam_tex, v_uv).rgb;
    if (u_dissolve <= 0.001 && u_use_erosion < 0.5 && u_shadow_strength <= 0.001 && u_layer_mode < 0.5) {
        f_color = vec4(cam_col, 1.0);
        return;
    }

    if (u_dissolve >= 0.999 && u_use_erosion < 0.5 && u_shadow_strength <= 0.001) {
        if (u_layer_mode >= 1.5) {
            discard;
        }
        f_color = vec4(bg_col, 1.0);
        return;
    }

    float mask = clamp(texture(u_mask_tex, v_uv).r, 0.0, 1.0);
    float aspect = u_resolution.x / max(1.0, u_resolution.y);

    float person_alpha = 0.0;
    float char_band = 0.0;

    if (u_use_erosion > 0.5) {
        vec2 er_uv = (v_uv - u_erosion_offset - 0.5) / max(0.25, u_erosion_scale) + 0.5;
        float er = (er_uv.x >= 0.0 && er_uv.x <= 1.0 && er_uv.y >= 0.0 && er_uv.y <= 1.0)
            ? clamp(texture(u_erosion_tex, er_uv).r, 0.0, 1.0)
            : (u_dissolve > 0.5 ? 1.0 : 0.0);
        float n = fbm3(vec2(v_uv.x * aspect, v_uv.y) * 6.4 + vec2(0.0, -u_time * 0.25));
        float streak = fbm3(vec2(v_uv.x * aspect * 13.5, v_uv.y * 8.5 + u_time * 0.35));
        float comb = mix(n, streak, 0.38);
        float edge_mask = smoothstep(0.0, 0.30, er) * smoothstep(1.0, 0.70, er);
        float warped_er = clamp(er + (comb - 0.5) * 0.68 * edge_mask, 0.0, 1.0);

        float survive = smoothstep(0.60, 0.24, warped_er);
        person_alpha = mask * survive;
        char_band = mask * (1.0 - survive * 0.55) * smoothstep(0.98, 0.14, warped_er);
    } else if (u_dissolve <= 0.001) {
        person_alpha = mask;
        char_band = 0.0;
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

    vec3 ink_edge = vec3(0.012, 0.012, 0.018);
    vec3 body_col = mix(cam_col, ink_edge, clamp(char_band * 0.98, 0.0, 1.0));
    if (u_layer_mode >= 1.5) {
        if (person_alpha <= 0.003) {
            discard;
        }
        f_color = vec4(body_col, person_alpha);
        return;
    }
    vec3 comp = mix(bg_col, body_col, person_alpha);
    f_color = vec4(comp, 1.0);
}
"""
)

IRIS_FRAG = (
    """
#version 330 core
in vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_mask_tex;
uniform sampler2D u_erosion_tex;
uniform vec2 u_left_iris;
uniform vec2 u_right_iris;
uniform float u_left_valid;
uniform float u_right_valid;
uniform float u_left_radius;
uniform float u_right_radius;
uniform vec4 u_left_eye_box;
uniform vec4 u_right_eye_box;
uniform float u_iris_intensity;
uniform float u_time;
uniform vec2 u_resolution;
uniform float u_dissolve;
uniform float u_use_erosion;
uniform float u_has_mask;
uniform vec2 u_erosion_offset;
uniform float u_erosion_scale;
"""
    + _NOISE_GLSL
    + """
float eval_eye_survival(vec2 uv, float aspect) {
    float mask = u_has_mask > 0.5 ? clamp(texture(u_mask_tex, uv).r, 0.0, 1.0) : 1.0;
    if (u_use_erosion > 0.5) {
        vec2 er_uv = (uv - u_erosion_offset - 0.5) / max(0.25, u_erosion_scale) + 0.5;
        float er = (er_uv.x >= 0.0 && er_uv.x <= 1.0 && er_uv.y >= 0.0 && er_uv.y <= 1.0)
            ? clamp(texture(u_erosion_tex, er_uv).r, 0.0, 1.0)
            : (u_dissolve > 0.5 ? 1.0 : 0.0);
        float n = fbm3(vec2(uv.x * aspect, uv.y) * 6.4 + vec2(0.0, -u_time * 0.25));
        float streak = fbm3(vec2(uv.x * aspect * 13.5, uv.y * 8.5 + u_time * 0.35));
        float comb = mix(n, streak, 0.38);
        float edge_mask = smoothstep(0.0, 0.30, er) * smoothstep(1.0, 0.70, er);
        float warped_er = clamp(er + (comb - 0.5) * 0.68 * edge_mask, 0.0, 1.0);
        return mask * smoothstep(0.60, 0.24, warped_er);
    }
    if (u_dissolve <= 0.001) {
        return mask;
    }
    if (u_dissolve >= 0.999) {
        return 0.0;
    }
    vec2 noise_uv = vec2(uv.x * aspect, uv.y) * 4.6 + vec2(0.0, -u_time * 0.35);
    float n = fbm3(noise_uv);
    float threshold = clamp(u_dissolve * 1.18 - 0.09 + (1.0 - uv.y) * 0.06, 0.0, 1.12);
    return mask * smoothstep(threshold - 0.16, threshold + 0.16, n);
}

vec4 eval_sharingan(
    vec2 uv,
    vec2 iris_c,
    float iris_r,
    vec4 eye_box,
    float aspect,
    float t,
    float intensity
) {
    float r_safe = max(0.002, iris_r);
    vec4 box = eye_box;
    if (box.z <= 0.0001 || box.w <= 0.0001) {
        box = vec4(iris_c, (r_safe * 1.85) / aspect, r_safe * 0.92);
    }

    vec2 rel_eye = (uv - box.xy) / vec2(max(1e-4, box.z), max(1e-4, box.w));
    float x_clamped = clamp(abs(rel_eye.x), 0.0, 1.0);
    float almond_h = sqrt(max(0.0, 1.0 - x_clamped * x_clamped)) * (1.0 - 0.12 * x_clamped);
    float open_factor = smoothstep(0.0018, 0.0055, box.w);
    float eyelid_mask = smoothstep(almond_h + 0.14, almond_h - 0.12, abs(rel_eye.y))
        * smoothstep(1.06, 0.88, abs(rel_eye.x))
        * open_factor;

    vec2 d_uv = (uv - iris_c) * vec2(aspect, 1.0);
    vec2 p_norm = d_uv / r_safe;
    float r = length(p_norm);
    float iris_disc = smoothstep(1.06, 0.86, r);

    // 3D eyeball shading: limbal ring + upper eyelid cast shadow + glossy catchlight.
    float limbal = smoothstep(0.76, 0.96, r);
    float lid_shadow = mix(0.55, 1.0, smoothstep(-0.85, 0.18, rel_eye.y));
    float ang = atan(d_uv.y, d_uv.x);
    float fibers = 0.88 + 0.12 * sin(ang * 22.0 + r * 6.0);
    vec3 iris_col = mix(vec3(0.95, 0.05, 0.06), vec3(0.45, 0.01, 0.02), smoothstep(0.25, 0.95, r))
        * fibers;

    // Rotating Itachi 3-blade Mangekyou pinwheel.
    float rot_ang = ang + t * 1.15 + 0.55 * r;
    float blades = smoothstep(0.32, 0.58, sin(rot_ang * 3.0))
        * smoothstep(0.20, 0.34, r)
        * smoothstep(0.86, 0.66, r);
    float inner_ring = exp(-pow((r - 0.56) * 16.0, 2.0)) * 0.75;
    float pupil = smoothstep(0.26, 0.16, r);
    float center_dot = smoothstep(0.10, 0.05, r);

    float ink = clamp(max(max(blades * 0.92, inner_ring), max(limbal * 0.88, pupil)), 0.0, 1.0);
    iris_col = mix(iris_col, vec3(0.03, 0.01, 0.01), ink);
    iris_col = mix(iris_col, vec3(0.92, 0.05, 0.06), center_dot);
    iris_col *= lid_shadow;

    float catchlight = exp(-dot(p_norm - vec2(-0.28, -0.32), p_norm - vec2(-0.28, -0.32)) * 28.0);
    iris_col += vec3(0.85, 0.78, 0.78) * catchlight * 0.65;

    float d_socket = length((uv - box.xy) * vec2(aspect, 1.0));
    float tight_glow = exp(-d_socket / max(0.006, r_safe * 1.65)) * 0.34 * open_factor;

    float iris_a = clamp(iris_disc * eyelid_mask * intensity * 0.94, 0.0, 0.95);
    float glow_a = clamp(tight_glow * intensity, 0.0, 0.42);
    vec3 glow_col = vec3(0.85, 0.04, 0.05);

    float total_a = max(iris_a, glow_a);
    vec3 total_col = mix(glow_col, iris_col, smoothstep(0.02, 0.25, iris_a));
    return vec4(total_col, total_a);
}

void main() {
    if (u_iris_intensity <= 0.001) {
        discard;
    }
    float aspect = u_resolution.x / max(1.0, u_resolution.y);
    float survival = smoothstep(0.20, 0.72, eval_eye_survival(v_uv, aspect));
    if (survival <= 0.004) {
        discard;
    }
    vec4 res = vec4(0.0);
    if (u_left_valid > 0.5) {
        vec4 left_c = eval_sharingan(
            v_uv, u_left_iris, u_left_radius, u_left_eye_box, aspect, u_time, u_iris_intensity
        );
        res = mix(res, left_c, left_c.a);
        res.a = max(res.a, left_c.a);
    }
    if (u_right_valid > 0.5) {
        vec4 right_c = eval_sharingan(
            v_uv, u_right_iris, u_right_radius, u_right_eye_box, aspect, u_time, u_iris_intensity
        );
        res = mix(res, right_c, right_c.a);
        res.a = max(res.a, right_c.a);
    }
    res.a *= survival;
    if (res.a <= 0.004) {
        discard;
    }
    f_color = vec4(clamp(res.rgb, 0.0, 1.0), clamp(res.a, 0.0, 1.0));
}
"""
)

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

    vec3 vel_dir = speed > 0.01 ? normalize(i_vel) : vec3(0.0, 0.3, 0.95);
    vec3 forward = normalize(mix(
        vel_dir,
        normalize(vec3(vel_dir.x * 0.55, max(0.32, vel_dir.y + 0.38), 0.62)),
        0.42
    ));
    vec3 up_ref = normalize(vec3(0.0, 0.55, 0.84));
    vec3 up_safe = abs(dot(up_ref, forward)) > 0.96 ? vec3(0.0, 1.0, 0.0) : up_ref;
    vec3 right0 = normalize(cross(up_safe, forward));
    vec3 up0 = cross(forward, right0);

    float cb = cos(i_bank);
    float sb = sin(i_bank);
    vec3 right = right0 * cb + up0 * sb;
    vec3 up = -right0 * sb + up0 * cb;

    mat3 rot = mat3(right, up, forward);
    vec3 sample_center = i_pos + i_vel * u_shutter_dt;
    vec3 world_pos = sample_center + rot * (local_pos * i_scale);
    vec3 world_norm = normalize(rot * local_norm);

    float depth = abs(sample_center.z);
    v_alpha *= mix(0.45, 1.0, smoothstep(0.35, 1.15, depth));
    float prox = smoothstep(2.4, 0.65, depth);
    float blur_stretch = clamp(prox * smoothstep(0.8, 2.2, speed) * u_motion_blur, 0.0, 1.0);
    float along = dot(world_pos - sample_center, forward);
    world_pos += forward * along * blur_stretch * 0.14;

    v_normal = world_norm;
    v_world_pos = world_pos;
    gl_Position = u_proj * vec4(world_pos, 1.0);
}
"""

CROW_VAT_VERT = """
#version 330 core
in float a_vid;

in vec3 i_pos;
in vec3 i_vel;
in float i_scale;
in float i_phase;
in float i_alpha;
in float i_bank;
in float i_life;

uniform sampler2D u_vat_pos_tex;
uniform sampler2D u_vat_norm_tex;
uniform int u_loop_frames;
uniform int u_tuck_frame;
uniform float u_anim_fps;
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
    float speed_mul = 0.88 + min(speed, 3.0) * 0.26;
    float loop_len = float(max(1, u_loop_frames));
    float phase_frames = (sample_time * u_anim_fps * speed_mul) + i_phase * (loop_len / 6.2831853);
    float cycle_f = mod(phase_frames, loop_len);
    if (cycle_f < 0.0) {
        cycle_f += loop_len;
    }

    int f0 = int(floor(cycle_f)) % u_loop_frames;
    int f1 = (f0 + 1) % u_loop_frames;
    float blend_f = fract(cycle_f);
    int vid = int(a_vid + 0.5);

    vec3 pos_fly = mix(
        texelFetch(u_vat_pos_tex, ivec2(vid, f0), 0).xyz,
        texelFetch(u_vat_pos_tex, ivec2(vid, f1), 0).xyz,
        blend_f
    );
    vec3 norm_fly = normalize(mix(
        texelFetch(u_vat_norm_tex, ivec2(vid, f0), 0).xyz,
        texelFetch(u_vat_norm_tex, ivec2(vid, f1), 0).xyz,
        blend_f
    ));
    vec3 pos_tuck = texelFetch(u_vat_pos_tex, ivec2(vid, u_tuck_frame), 0).xyz;
    vec3 norm_tuck = normalize(texelFetch(u_vat_norm_tex, ivec2(vid, u_tuck_frame), 0).xyz);

    // Crows emerge from the silhouette with tucked wings (i_life ~ 1.0), then open into full flight.
    float open_wing = smoothstep(0.98, 0.80, i_life);
    vec3 local_pos = mix(pos_tuck, pos_fly, open_wing);
    vec3 local_norm = normalize(mix(norm_tuck, norm_fly, open_wing));

    vec3 vel_dir = speed > 0.01 ? normalize(i_vel) : vec3(0.0, 0.3, 0.95);
    vec3 forward = normalize(mix(
        vel_dir,
        normalize(vec3(vel_dir.x * 0.55, max(0.32, vel_dir.y + 0.38), 0.62)),
        0.42
    ));
    vec3 up_ref = normalize(vec3(0.0, 0.55, 0.84));
    vec3 up_safe = abs(dot(up_ref, forward)) > 0.96 ? vec3(0.0, 1.0, 0.0) : up_ref;
    vec3 right0 = normalize(cross(up_safe, forward));
    vec3 up0 = cross(forward, right0);

    float cb = cos(i_bank);
    float sb = sin(i_bank);
    vec3 right = right0 * cb + up0 * sb;
    vec3 up = -right0 * sb + up0 * cb;

    mat3 rot = mat3(right, up, forward);
    vec3 sample_center = i_pos + i_vel * u_shutter_dt;
    vec3 world_pos = sample_center + rot * (local_pos * i_scale);
    vec3 world_norm = normalize(rot * local_norm);

    float depth = abs(sample_center.z);
    v_alpha *= mix(0.45, 1.0, smoothstep(0.35, 1.15, depth));
    float prox = smoothstep(2.4, 0.65, depth);
    float blur_stretch = clamp(prox * smoothstep(0.8, 2.2, speed) * u_motion_blur, 0.0, 1.0);
    float along = dot(world_pos - sample_center, forward);
    world_pos += forward * along * blur_stretch * 0.12;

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

    vec3 rim_color = vec3(0.16, 0.20, 0.28);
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

POSTFX_FRAG = (
    """
#version 330 core
in vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_scene_tex;
uniform float u_impact_pulse;
uniform float u_chromatic_aberration;
uniform float u_vignette;
uniform float u_monochrome;
uniform float u_time;
uniform float u_camera_shake;
uniform float u_film_grain;
uniform float u_aura;
uniform float u_camera_zoom;
"""
    + _NOISE_GLSL
    + """
void main() {
    vec2 zoom_pivot = vec2(0.5, 0.45);
    float total_zoom = 1.0 - clamp(u_camera_zoom, 0.0, 0.08) - 0.016 * clamp(u_camera_shake, 0.0, 1.0);
    vec2 shake_off = vec2(0.0);
    if (u_camera_shake > 0.001) {
        float sx = sin(u_time * 57.0) * 0.65 + cos(u_time * 93.0) * 0.35;
        float sy = cos(u_time * 63.0) * 0.65 + sin(u_time * 87.0) * 0.35;
        shake_off = vec2(sx, sy) * 0.0075 * u_camera_shake;
    }
    vec2 sample_uv = clamp((v_uv - zoom_pivot) * total_zoom + zoom_pivot + shake_off, 0.0, 1.0);

    vec2 centered = sample_uv - 0.5;
    float dist = length(centered);

    vec3 col;
    if (u_chromatic_aberration > 0.0001) {
        vec2 offset = centered * u_chromatic_aberration * (0.4 + dist);
        col.r = texture(u_scene_tex, clamp(sample_uv + offset, 0.0, 1.0)).r;
        col.g = texture(u_scene_tex, sample_uv).g;
        col.b = texture(u_scene_tex, clamp(sample_uv - offset, 0.0, 1.0)).b;
    } else {
        col = texture(u_scene_tex, sample_uv).rgb;
    }

    // Genjutsu Aura: moody cinema S-curve + cool dark shadows while preserving crimson Sharingan glow.
    if (u_aura > 0.001) {
        float luma_a = dot(col, vec3(0.299, 0.587, 0.114));
        float red_dom = smoothstep(0.10, 0.34, col.r - max(col.g, col.b));
        vec3 s_curve = smoothstep(vec3(0.04), vec3(0.96), col) * vec3(0.92, 0.94, 0.99);
        vec3 cool_mood = mix(vec3(luma_a) * vec3(0.84, 0.87, 0.95), s_curve, 0.62);
        vec3 aura_graded = mix(cool_mood, col * vec3(1.10, 0.96, 0.96), red_dom);
        col = mix(col, aura_graded, clamp(u_aura, 0.0, 1.0) * 0.68);
        float aura_vig = mix(1.0, smoothstep(0.98, 0.24, dist), 0.38 * clamp(u_aura, 0.0, 1.0));
        col *= aura_vig;
    }

    // Tsukuyomi Genjutsu flash: crisp silver-ash & blood-crimson silhouette inversion + transition rim.
    if (u_impact_pulse > 0.001) {
        float luma = dot(col, vec3(0.299, 0.587, 0.114));
        float dark_factor = smoothstep(0.62, 0.16, luma);
        float rim_band = smoothstep(0.12, 0.38, luma) * smoothstep(0.66, 0.38, luma);
        vec3 silver_wall = vec3(0.44, 0.43, 0.46) * (0.55 + 0.55 * luma);
        vec3 blood_crimson = vec3(0.92, 0.02, 0.04);
        vec3 tsukuyomi = mix(silver_wall, blood_crimson, dark_factor) + vec3(0.22, 0.01, 0.02) * rim_band;
        col = mix(col, clamp(tsukuyomi, 0.0, 1.0), clamp(u_impact_pulse, 0.0, 1.0));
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

    if (u_film_grain > 0.0005) {
        float g = hash12(v_uv * vec2(1280.0, 720.0) + fract(u_time * 37.3) * 197.0) - 0.5;
        float luma_g = dot(col, vec3(0.299, 0.587, 0.114));
        col += vec3(g * u_film_grain * (0.6 + 0.8 * luma_g));
    }

    f_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)

PLATE_OVERLAY_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;

uniform sampler2D u_plate_rgb_tex;
uniform sampler2D u_plate_alpha_tex;
uniform vec2 u_plate_offset;
uniform float u_plate_scale;
uniform float u_bg_gain;
uniform vec3 u_black_floor;
uniform vec3 u_color_tint;
uniform float u_shadow_mode;
uniform vec2 u_shadow_offset;

void main() {
    vec2 puv = (v_uv - u_plate_offset - 0.5) / max(0.25, u_plate_scale) + 0.5;
    if (u_shadow_mode > 0.5) {
        vec2 suv = puv - u_shadow_offset;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            discard;
        }
        float sa = clamp(texture(u_plate_alpha_tex, suv).r, 0.0, 1.0);
        if (sa <= 0.02) {
            discard;
        }
        f_color = vec4(0.0, 0.0, 0.0, sa * 0.26);
        return;
    }

    if (puv.x < 0.0 || puv.x > 1.0 || puv.y < 0.0 || puv.y > 1.0) {
        discard;
    }
    float a = clamp(texture(u_plate_alpha_tex, puv).r, 0.0, 1.0);
    if (a <= 0.004) {
        discard;
    }
    vec3 rgb_premul = texture(u_plate_rgb_tex, puv).rgb;
    vec3 straight = clamp(rgb_premul / max(0.004, a), 0.0, 1.0);
    vec3 obsidian = pow(straight, vec3(1.12));
    vec3 graded = clamp(
        obsidian * u_color_tint * mix(1.0, u_bg_gain, 0.5) + u_black_floor * 0.42 * (1.0 - obsidian),
        0.0,
        1.0
    );
    f_color = vec4(graded * a, a);
}
"""
