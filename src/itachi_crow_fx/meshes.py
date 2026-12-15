"""Procedural 3D meshes and optional CC0 .obj loader for itachi-crow-fx.

Pure Python + NumPy geometry module with zero OpenGL imports so mesh topology,
coordinate contracts, and vertex weights can be unit-tested headlessly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from itachi_crow_fx.config import resolve_path


@dataclass(frozen=True, slots=True)
class MeshData:
    """Interleaved vertex and triangle index buffers ready for ModernGL upload."""

    vertices: np.ndarray
    indices: np.ndarray
    layout: str
    attributes: tuple[str, ...]

    @property
    def triangle_count(self) -> int:
        return int(self.indices.size // 3)


@dataclass(frozen=True, slots=True)
class CrowAnimData:
    """Pre-baked Vertex Animation Texture (VAT) clip for instanced 3D crows."""

    positions: np.ndarray
    normals: np.ndarray
    indices: np.ndarray
    loop_frames: int
    tuck_frame: int
    anim_fps: float
    attribution: str = ""

    @property
    def frame_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[1])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.size // 3)


def load_crow_anim_npz(path: Path) -> CrowAnimData:
    """Load and validate a compressed VAT .npz clip exported from Blender."""
    if not path.is_file():
        raise FileNotFoundError(f"Crow VAT archive not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        for key in ("positions", "normals", "indices", "loop_frames", "tuck_frame", "anim_fps"):
            if key not in data:
                raise ValueError(f"Missing required VAT key '{key}' in {path}")

        positions = np.ascontiguousarray(data["positions"], dtype=np.float32)
        normals = np.ascontiguousarray(data["normals"], dtype=np.float32)
        indices = np.ascontiguousarray(data["indices"], dtype=np.uint32).ravel()
        loop_frames = int(np.asarray(data["loop_frames"]).item())
        tuck_frame = int(np.asarray(data["tuck_frame"]).item())
        anim_fps = float(np.asarray(data["anim_fps"]).item())
        attribution = str(np.asarray(data["attribution"]).item()) if "attribution" in data else ""

    if (
        positions.ndim != 3
        or positions.shape[2] != 3
        or positions.shape[0] < 1
        or positions.shape[1] < 3
    ):
        raise ValueError(f"Invalid VAT positions shape {positions.shape} in {path}")
    if normals.shape != positions.shape:
        raise ValueError(f"VAT normals shape {normals.shape} != positions {positions.shape}")
    if indices.size == 0 or indices.size % 3 != 0:
        raise ValueError(f"VAT indices length {indices.size} must be a positive multiple of 3")
    if int(np.max(indices)) >= positions.shape[1]:
        raise ValueError(f"VAT index out of range for {positions.shape[1]} vertices")
    if not (1 <= loop_frames <= positions.shape[0]):
        raise ValueError(f"Invalid loop_frames={loop_frames} for {positions.shape[0]} VAT frames")
    if not (0 <= tuck_frame < positions.shape[0]):
        raise ValueError(f"Invalid tuck_frame={tuck_frame} for {positions.shape[0]} VAT frames")
    if anim_fps <= 0.0:
        raise ValueError(f"VAT anim_fps must be > 0, got {anim_fps}")

    norm_lens = np.linalg.norm(normals, axis=2, keepdims=True)
    safe = norm_lens[:, :, 0] > 1e-6
    normals = normals.copy()
    normals[safe] /= norm_lens[safe]
    normals[~safe] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    return CrowAnimData(
        positions=positions,
        normals=normals,
        indices=indices,
        loop_frames=loop_frames,
        tuck_frame=tuck_frame,
        anim_fps=anim_fps,
        attribution=attribution,
    )


def try_load_crow_anim(
    npz_path: str = "assets/meshes/crow_anim.npz",
    base_dir: Path | None = None,
) -> CrowAnimData | None:
    """Load VAT animation clip if configured and present on disk, else return None."""
    stripped = npz_path.strip()
    if not stripped:
        return None
    candidate = resolve_path(stripped, base_dir)
    if not candidate.is_file() and base_dir is None and not Path(stripped).is_absolute():
        repo_candidate = Path(__file__).resolve().parents[2] / stripped
        if repo_candidate.is_file():
            candidate = repo_candidate
    if not candidate.is_file():
        return None
    return load_crow_anim_npz(candidate)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals with safe zero-length fallback."""
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    for corner in range(3):
        np.add.at(normals, tris[:, corner], face_normals)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = lengths[:, 0] > 1e-6
    normals[safe] /= lengths[safe]
    normals[~safe] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return normals


def build_procedural_crow_mesh() -> MeshData:
    """Build an articulated low-poly 3D crow mesh following assets/meshes/README.md.

    Coordinate convention:
    - +Z = forward (beak)
    - +Y = up (dorsal)
    - +/-X = symmetric wingspan normalized strictly to [-0.5, +0.5]
    Vertex layout: 3f 3f 1f -> (a_pos, a_normal, a_wing_weight).
    """
    positions: list[list[float]] = []
    tris: list[list[int]] = []

    def add_vertex(x: float, y: float, z: float) -> int:
        positions.append([float(x), float(y), float(z)])
        return len(positions) - 1

    def add_tri(a: int, b: int, c: int) -> None:
        tris.append([a, b, c])

    def add_quad(a: int, b: int, c: int, d: int) -> None:
        tris.append([a, b, c])
        tris.append([a, c, d])

    # 1. Fuselage / Torso + Head + Pointed Beak along Z
    ring_specs = [
        # (z, rx, ry, y_offset)
        (-0.14, 0.022, 0.018, 0.004),  # tail root
        (-0.07, 0.050, 0.042, 0.002),  # aft torso
        (0.02, 0.056, 0.048, 0.000),  # chest / wing root
        (0.10, 0.042, 0.040, 0.012),  # shoulders / neck base
        (0.15, 0.032, 0.034, 0.028),  # head
        (0.20, 0.020, 0.022, 0.024),  # brow / beak base
    ]
    n_seg = 6
    rings: list[list[int]] = []
    for z, rx, ry, y_off in ring_specs:
        ring: list[int] = []
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / n_seg
            ring.append(add_vertex(rx * math.sin(ang), y_off + ry * math.cos(ang), z))
        rings.append(ring)

    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            add_quad(r0[s], r1[s], r1[sn], r0[sn])

    # Close tail root
    tail_cap = add_vertex(0.0, 0.004, -0.155)
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        add_tri(tail_cap, rings[0][sn], rings[0][s])

    # Pointed beak tip (+Z)
    beak_tip = add_vertex(0.0, 0.016, 0.285)
    last_ring = rings[-1]
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        add_tri(last_ring[s], beak_tip, last_ring[sn])

    # 2. Flared Tail Fan (5 feather tips, kept inside |x| <= 0.08 so wing_weight == 0.0)
    tail_root_l = add_vertex(-0.026, 0.006, -0.125)
    tail_root_cl = add_vertex(-0.012, 0.009, -0.125)
    tail_root_c = add_vertex(0.000, 0.011, -0.125)
    tail_root_cr = add_vertex(0.012, 0.009, -0.125)
    tail_root_r = add_vertex(0.026, 0.006, -0.125)

    tail_tips = [
        add_vertex(-0.080, 0.014, -0.320),
        add_vertex(-0.042, 0.018, -0.345),
        add_vertex(0.000, 0.021, -0.355),
        add_vertex(0.042, 0.018, -0.345),
        add_vertex(0.080, 0.014, -0.320),
    ]
    tail_roots = [tail_root_l, tail_root_cl, tail_root_c, tail_root_cr, tail_root_r]
    for k in range(4):
        add_quad(tail_roots[k], tail_tips[k], tail_tips[k + 1], tail_roots[k + 1])

    # 3. Articulated 2-Segment Wings with 5 serrated primary wingtip feathers ("fingers")
    # Symmetric across X = 0, wingspan normalized strictly to [-0.5, +0.5].
    wing_stations = [
        # (abs_x, y_camber, z_leading, z_trailing)
        (0.045, 0.015, 0.115, -0.105),
        (0.145, 0.036, 0.132, -0.135),
        (0.250, 0.042, 0.118, -0.155),
        (0.355, 0.030, 0.068, -0.175),
    ]

    # 5 primary wingtip fingers extending from |x| = 0.355 out to 0.500
    primary_fingers = [
        # (z_base_lead, z_base_trail, tip_x, tip_y, tip_z)
        (0.068, 0.016, 0.500, 0.022, 0.022),
        (0.024, -0.032, 0.495, 0.020, -0.042),
        (-0.024, -0.082, 0.482, 0.017, -0.112),
        (-0.072, -0.130, 0.465, 0.014, -0.180),
        (-0.120, -0.175, 0.440, 0.010, -0.242),
    ]

    for sign in (-1.0, 1.0):
        wing_cols: list[tuple[int, int, int]] = []
        for ax, yc, z_lead, z_trail in wing_stations:
            x = sign * ax
            z_mid = 0.55 * z_lead + 0.45 * z_trail
            i_lead = add_vertex(x, yc - 0.003, z_lead)
            i_mid = add_vertex(x, yc + 0.012, z_mid)
            i_trail = add_vertex(x, yc - 0.005, z_trail)
            wing_cols.append((i_lead, i_mid, i_trail))

        for k in range(len(wing_cols) - 1):
            l0, m0, t0 = wing_cols[k]
            l1, m1, t1 = wing_cols[k + 1]
            if sign > 0:
                add_quad(l0, l1, m1, m0)
                add_quad(m0, m1, t1, t0)
            else:
                add_quad(l0, m0, m1, l1)
                add_quad(m0, t0, t1, m1)

        # Attach 5 individual notched primary feathers along the outer edge (|x|=0.355 -> 0.500)
        outer_y = 0.030
        for z_bl, z_bt, tip_ax, tip_y, tip_z in primary_fingers:
            b_lead = add_vertex(sign * 0.355, outer_y + 0.002, z_bl)
            b_trail = add_vertex(sign * 0.355, outer_y - 0.004, z_bt)
            tip_pt = add_vertex(sign * tip_ax, tip_y, tip_z)
            if sign > 0:
                add_tri(b_lead, tip_pt, b_trail)
            else:
                add_tri(b_lead, b_trail, tip_pt)

    pos_arr = np.asarray(positions, dtype=np.float32)
    idx_arr = np.asarray(tris, dtype=np.uint32).ravel()
    norm_arr = _compute_vertex_normals(pos_arr, idx_arr)
    wing_weight = _smoothstep(0.08, 0.45, np.abs(pos_arr[:, 0])).astype(np.float32)[:, None]

    vertices = np.hstack([pos_arr, norm_arr, wing_weight]).astype(np.float32)
    return MeshData(
        vertices=np.ascontiguousarray(vertices),
        indices=np.ascontiguousarray(idx_arr),
        layout="3f 3f 1f",
        attributes=("a_pos", "a_normal", "a_wing_weight"),
    )


def _parse_obj_index(token: str, count: int) -> int:
    raw = int(token)
    return raw - 1 if raw > 0 else count + raw


def load_crow_obj_mesh(path: Path) -> MeshData:
    """Load and normalize a CC0/permissive .obj crow mesh to the project contract."""
    if not path.is_file():
        raise FileNotFoundError(f"Custom crow mesh not found: {path}")

    raw_positions: list[list[float]] = []
    raw_normals: list[list[float]] = []
    vert_map: dict[tuple[int, int], int] = {}
    out_positions: list[list[float]] = []
    out_normals: list[list[float]] = []
    out_indices: list[int] = []
    has_explicit_normals = True

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            raw_positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "vn" and len(parts) >= 4:
            raw_normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "f" and len(parts) >= 4:
            face_verts: list[int] = []
            for spec in parts[1:]:
                comps = spec.split("/")
                v_idx = _parse_obj_index(comps[0], len(raw_positions))
                vn_idx = -1
                if len(comps) >= 3 and comps[2]:
                    vn_idx = _parse_obj_index(comps[2], len(raw_normals))
                else:
                    has_explicit_normals = False

                key = (v_idx, vn_idx)
                mapped = vert_map.get(key)
                if mapped is None:
                    mapped = len(out_positions)
                    vert_map[key] = mapped
                    out_positions.append(raw_positions[v_idx])
                    if 0 <= vn_idx < len(raw_normals):
                        out_normals.append(raw_normals[vn_idx])
                    else:
                        out_normals.append([0.0, 1.0, 0.0])
                face_verts.append(mapped)

            # Fan-triangulate polygons with 3 or more vertices.
            for k in range(1, len(face_verts) - 1):
                out_indices.extend([face_verts[0], face_verts[k], face_verts[k + 1]])

    if not out_positions or not out_indices:
        raise ValueError(f"OBJ file contains no valid triangulated geometry: {path}")

    pos_arr = np.asarray(out_positions, dtype=np.float32)
    idx_arr = np.asarray(out_indices, dtype=np.uint32)

    # Center at bounding-box midpoint and normalize wingspan X to [-0.5, +0.5].
    bbox_min = pos_arr.min(axis=0)
    bbox_max = pos_arr.max(axis=0)
    pos_arr -= 0.5 * (bbox_min + bbox_max)
    half_span_x = float(np.max(np.abs(pos_arr[:, 0])))
    if half_span_x > 1e-6:
        pos_arr *= 0.5 / half_span_x

    if has_explicit_normals and len(out_normals) == len(out_positions):
        norm_arr = np.asarray(out_normals, dtype=np.float32)
        norms = np.linalg.norm(norm_arr, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-6
        norm_arr[valid] /= norms[valid]
        norm_arr[~valid] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        norm_arr = _compute_vertex_normals(pos_arr, idx_arr)

    wing_weight = _smoothstep(0.08, 0.45, np.abs(pos_arr[:, 0])).astype(np.float32)[:, None]
    vertices = np.hstack([pos_arr, norm_arr, wing_weight]).astype(np.float32)

    return MeshData(
        vertices=np.ascontiguousarray(vertices),
        indices=np.ascontiguousarray(idx_arr),
        layout="3f 3f 1f",
        attributes=("a_pos", "a_normal", "a_wing_weight"),
    )


def load_crow_mesh(custom_obj_path: str = "", base_dir: Path | None = None) -> MeshData:
    """Return custom CC0 .obj crow mesh if configured, else the procedural crow."""
    if custom_obj_path.strip():
        resolved = resolve_path(custom_obj_path, base_dir)
        return load_crow_obj_mesh(resolved)
    return build_procedural_crow_mesh()


def build_feather_mesh() -> MeshData:
    """Build a gently curved low-poly feather ribbon with UVs.

    Vertex layout: 3f 3f 2f -> (a_pos, a_normal, a_uv).
    """
    rows = 6  # along feather length (Z in [-0.55, 0.55])
    cols = 3  # across feather width (X in [-0.14, 0.14])
    positions: list[list[float]] = []
    uvs: list[list[float]] = []
    tris: list[int] = []

    for r in range(rows):
        v = r / (rows - 1)
        z = (v - 0.5) * 1.10
        # Organic longitudinal arch + gentle tip curve.
        arch_y = 0.075 * (1.0 - (2.0 * (v - 0.5)) ** 2)
        taper = 0.35 + 0.65 * math.sin(v * math.pi)
        curve_x = 0.03 * ((v - 0.5) ** 2)
        for c in range(cols):
            u = c / (cols - 1)
            x = (u - 0.5) * 0.28 * taper + curve_x
            cup_y = -0.020 * abs(u - 0.5)
            positions.append([x, arch_y + cup_y, z])
            uvs.append([u, v])

    for r in range(rows - 1):
        for c in range(cols - 1):
            i0 = r * cols + c
            i1 = i0 + 1
            i2 = i0 + cols
            i3 = i2 + 1
            tris.extend([i0, i2, i1, i1, i2, i3])

    pos_arr = np.asarray(positions, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    idx_arr = np.asarray(tris, dtype=np.uint32)
    norm_arr = _compute_vertex_normals(pos_arr, idx_arr)

    vertices = np.hstack([pos_arr, norm_arr, uv_arr]).astype(np.float32)
    return MeshData(
        vertices=np.ascontiguousarray(vertices),
        indices=np.ascontiguousarray(idx_arr),
        layout="3f 3f 2f",
        attributes=("a_pos", "a_normal", "a_uv"),
    )


def build_billboard_quad_mesh() -> MeshData:
    """Build a unit quad in [-0.5, 0.5]^2 with UVs for fullscreen/billboard passes.

    Vertex layout: 2f 2f -> (a_pos, a_uv).
    """
    vertices = np.array(
        [
            [-0.5, -0.5, 0.0, 0.0],
            [0.5, -0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0, 1.0],
            [-0.5, 0.5, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return MeshData(
        vertices=np.ascontiguousarray(vertices),
        indices=np.ascontiguousarray(indices),
        layout="2f 2f",
        attributes=("a_pos", "a_uv"),
    )
