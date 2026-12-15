"""Decoupled 3-layer particle pool simulation with crow-coupled body erosion.

Pure Python + NumPy module with zero OpenGL, webcam, audio, or OS GUI
dependencies. All particle arrays, GPU instance buffers, and the spatial-temporal
erosion/reveal bite-map are pre-allocated at initialization for zero per-frame
heap allocations in hot loops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from itachi_crow_fx.config import SwarmConfig
from itachi_crow_fx.timeline import EffectPhase, TimelineSnapshot

INSTANCE_FLOATS = 12
EROSION_WIDTH = 160
EROSION_HEIGHT = 90
_DEFAULT_Z = -2.4


def mask_uv_to_world(
    u: float | np.ndarray,
    v: float | np.ndarray,
    z: float | np.ndarray = _DEFAULT_Z,
    fov_y_deg: float = 45.0,
    aspect: float = 16.0 / 9.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project normalized top-left mask UV coordinates onto 3D camera space at depth `z`."""
    tan_half = math.tan(math.radians(fov_y_deg) * 0.5)
    depth = np.abs(np.asarray(z, dtype=np.float32))
    half_h = depth * tan_half
    half_w = half_h * aspect
    x = (2.0 * np.asarray(u, dtype=np.float32) - 1.0) * half_w
    y = (1.0 - 2.0 * np.asarray(v, dtype=np.float32)) * half_h
    return x, y, np.asarray(z, dtype=np.float32)


def world_to_mask_uv(
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray = _DEFAULT_Z,
    fov_y_deg: float = 45.0,
    aspect: float = 16.0 / 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D camera-space coordinates back to normalized top-left UV coordinates."""
    tan_half = math.tan(math.radians(fov_y_deg) * 0.5)
    depth = np.maximum(0.1, np.abs(np.asarray(z, dtype=np.float32)))
    half_h = depth * tan_half
    half_w = half_h * aspect
    u = 0.5 * (1.0 + np.asarray(x, dtype=np.float32) / half_w)
    v = 0.5 * (1.0 - np.asarray(y, dtype=np.float32) / half_h)
    return u, v


@dataclass
class _ParticleLayer:
    """Pre-allocated Structure-of-Arrays pool + contiguous GPU instance buffer."""

    capacity: int
    kind_id: float
    pos: np.ndarray
    vel: np.ndarray
    life: np.ndarray
    max_life: np.ndarray
    base_scale: np.ndarray
    scale: np.ndarray
    phase: np.ndarray
    alpha: np.ndarray
    bank: np.ndarray
    alive: np.ndarray
    dormant: np.ndarray
    release_t: np.ndarray
    anchor_uv: np.ndarray
    target_world: np.ndarray
    stamped: np.ndarray
    sub_timer: np.ndarray
    out_buf: np.ndarray
    scratch_a: np.ndarray
    scratch_b: np.ndarray
    scratch_s: np.ndarray
    active_count: int = 0

    @classmethod
    def create(cls, capacity: int, kind_id: float) -> _ParticleLayer:
        cap = max(1, int(capacity))
        return cls(
            capacity=cap,
            kind_id=float(kind_id),
            pos=np.zeros((cap, 3), dtype=np.float32),
            vel=np.zeros((cap, 3), dtype=np.float32),
            life=np.zeros(cap, dtype=np.float32),
            max_life=np.ones(cap, dtype=np.float32),
            base_scale=np.ones(cap, dtype=np.float32),
            scale=np.ones(cap, dtype=np.float32),
            phase=np.zeros(cap, dtype=np.float32),
            alpha=np.zeros(cap, dtype=np.float32),
            bank=np.zeros(cap, dtype=np.float32),
            alive=np.zeros(cap, dtype=bool),
            dormant=np.zeros(cap, dtype=bool),
            release_t=np.zeros(cap, dtype=np.float32),
            anchor_uv=np.zeros((cap, 2), dtype=np.float32),
            target_world=np.zeros((cap, 3), dtype=np.float32),
            stamped=np.zeros(cap, dtype=bool),
            sub_timer=np.zeros(cap, dtype=np.float32),
            out_buf=np.zeros((cap, INSTANCE_FLOATS), dtype=np.float32),
            scratch_a=np.zeros((cap, 3), dtype=np.float32),
            scratch_b=np.zeros((cap, 3), dtype=np.float32),
            scratch_s=np.zeros(cap, dtype=np.float32),
        )

    def clear(self) -> None:
        self.alive.fill(False)
        self.dormant.fill(False)
        self.stamped.fill(False)
        self.life.fill(0.0)
        self.alpha.fill(0.0)
        self.active_count = 0

    def pack(self, *, sort_back_to_front: bool = False) -> int:
        idx = np.flatnonzero(self.alive)
        n = int(idx.size)
        self.active_count = n
        if n == 0:
            return 0
        if sort_back_to_front and n > 1:
            order = np.argsort(self.pos[idx, 2], kind="mergesort")
            idx = idx[order]

        out = self.out_buf[:n]
        out[:, 0:3] = self.pos[idx]
        out[:, 3:6] = self.vel[idx]
        out[:, 6] = self.scale[idx]
        out[:, 7] = self.phase[idx]
        out[:, 8] = self.alpha[idx]
        out[:, 9] = self.bank[idx]
        out[:, 10] = np.clip(self.life[idx] / np.maximum(1e-4, self.max_life[idx]), 0.0, 1.0)
        out[:, 11] = self.kind_id
        return n


class CrowSwarmSimulation:
    """Headless 3-layer particle simulation with wave-staggered body erosion."""

    def __init__(
        self,
        config: SwarmConfig,
        *,
        fov_y_deg: float = 45.0,
        aspect: float = 16.0 / 9.0,
        seed: int | None = None,
    ) -> None:
        self._config = config
        self._fov_y_deg = fov_y_deg
        self._aspect = aspect
        self._rng = np.random.default_rng(seed)
        self._time_s = 0.0
        self._mode = "idle"
        self._centroid_world = np.array([0.0, -0.1, _DEFAULT_Z], dtype=np.float32)

        self._crows = _ParticleLayer.create(config.crow_pool_size, kind_id=0.0)
        self._feathers = _ParticleLayer.create(config.feather_pool_size, kind_id=1.0)
        self._smoke = _ParticleLayer.create(config.smoke_pool_size, kind_id=2.0)

        # Pre-allocated low-res spatial-temporal erosion/reveal mask (0=visible, 1=eroded).
        self._erosion_mask = np.zeros((EROSION_HEIGHT, EROSION_WIDTH), dtype=np.float32)
        self._erosion_scratch = np.zeros((EROSION_HEIGHT, EROSION_WIDTH), dtype=np.float32)
        self._erosion_dx = np.zeros((1, EROSION_WIDTH), dtype=np.float32)
        self._erosion_dy = np.zeros((EROSION_HEIGHT, 1), dtype=np.float32)
        self._grid_u = np.linspace(0.0, 1.0, EROSION_WIDTH, dtype=np.float32)[None, :]
        self._grid_v = np.linspace(0.0, 1.0, EROSION_HEIGHT, dtype=np.float32)[:, None]

    @property
    def active_counts(self) -> dict[str, int]:
        return {
            "crows": self._crows.active_count,
            "feathers": self._feathers.active_count,
            "smoke": self._smoke.active_count,
        }

    @property
    def dormant_crow_count(self) -> int:
        return int(np.count_nonzero(self._crows.dormant))

    @property
    def use_erosion_mask(self) -> bool:
        return self._mode in ("vanish", "reappear")

    @property
    def centroid_world(self) -> np.ndarray:
        return self._centroid_world.copy()

    def get_erosion_mask(self) -> np.ndarray:
        return self._erosion_mask

    def clear(self) -> None:
        """Kill all particles in all 3 pools and reset erosion state."""
        self._crows.clear()
        self._feathers.clear()
        self._smoke.clear()
        self._mode = "idle"

    def get_crow_instances(self) -> tuple[np.ndarray, int]:
        return self._crows.out_buf, self._crows.active_count

    def get_feather_instances(self) -> tuple[np.ndarray, int]:
        return self._feathers.out_buf, self._feathers.active_count

    def get_smoke_instances(self) -> tuple[np.ndarray, int]:
        return self._smoke.out_buf, self._smoke.active_count

    def _stamp_erosion(self, u: float, v: float, radius: float, *, reveal: bool) -> None:
        """Stamp an aspect-corrected organic disk into _erosion_mask with zero allocations."""
        r_sq = max(1e-5, float(radius) * float(radius))
        np.subtract(self._grid_u, float(u), out=self._erosion_dx)
        self._erosion_dx *= self._aspect
        np.subtract(self._grid_v, float(v), out=self._erosion_dy)

        np.multiply(self._erosion_dx, self._erosion_dx, out=self._erosion_scratch)
        self._erosion_scratch += self._erosion_dy * self._erosion_dy
        self._erosion_scratch /= r_sq
        np.subtract(1.0, self._erosion_scratch, out=self._erosion_scratch)
        np.clip(self._erosion_scratch, 0.0, 1.0, out=self._erosion_scratch)
        self._erosion_scratch *= self._erosion_scratch

        if reveal:
            np.subtract(1.0, self._erosion_scratch, out=self._erosion_scratch)
            self._erosion_mask *= self._erosion_scratch
        else:
            np.maximum(self._erosion_mask, self._erosion_scratch, out=self._erosion_mask)

    def _sample_mask_uvs(
        self,
        person_mask: np.ndarray | None,
        count: int,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
        """Sample (u, v) coordinates inside the person silhouette and compute centroid."""
        if person_mask is not None and person_mask.size > 0:
            step = max(1, min(person_mask.shape[0], person_mask.shape[1]) // 180)
            sub = person_mask[::step, ::step]
            ys, xs = np.nonzero(sub >= 0.5)
            if ys.size > 0:
                sh, sw = sub.shape
                cu = float(np.mean(xs)) / max(1.0, float(sw - 1))
                cv = float(np.mean(ys)) / max(1.0, float(sh - 1))
                chosen = self._rng.integers(0, ys.size, size=count)
                jitter_u = self._rng.uniform(-0.010, 0.010, size=count)
                jitter_v = self._rng.uniform(-0.010, 0.010, size=count)
                u = np.clip(xs[chosen] / max(1.0, float(sw - 1)) + jitter_u, 0.02, 0.98).astype(
                    np.float32
                )
                v = np.clip(ys[chosen] / max(1.0, float(sh - 1)) + jitter_v, 0.02, 0.98).astype(
                    np.float32
                )
                return u, v, (cu, cv)

        angles = self._rng.uniform(0.0, 2.0 * math.pi, size=count)
        radii = np.sqrt(self._rng.uniform(0.0, 1.0, size=count))
        u = np.clip(0.5 + 0.14 * radii * np.cos(angles), 0.1, 0.9).astype(np.float32)
        v = np.clip(0.60 + 0.30 * radii * np.sin(angles), 0.1, 0.95).astype(np.float32)
        return u, v, (0.5, 0.60)

    def _update_centroid_from_mask(self, person_mask: np.ndarray | None) -> None:
        if person_mask is None or person_mask.size == 0:
            return
        step = max(1, min(person_mask.shape[0], person_mask.shape[1]) // 120)
        sub = person_mask[::step, ::step]
        ys, xs = np.nonzero(sub >= 0.5)
        if ys.size == 0:
            return
        sh, sw = sub.shape
        cu = float(np.mean(xs)) / max(1.0, float(sw - 1))
        cv = float(np.mean(ys)) / max(1.0, float(sh - 1))
        wx, wy, wz = mask_uv_to_world(
            cu,
            cv,
            _DEFAULT_Z,
            fov_y_deg=self._fov_y_deg,
            aspect=self._aspect,
        )
        self._centroid_world[0] = float(wx)
        self._centroid_world[1] = float(wy)
        self._centroid_world[2] = float(wz)

    def _spawn_smoke_at(self, wx: float, wy: float, wz: float, vx: float, vy: float) -> None:
        free = np.flatnonzero(~self._smoke.alive)
        if free.size == 0:
            return
        si = int(free[0])
        s = self._smoke
        s.pos[si] = (wx, wy, wz)
        s.vel[si] = (vx * 0.55, vy * 0.55 + 0.15, float(self._rng.uniform(-0.1, 0.15)))
        s.max_life[si] = float(self._rng.uniform(0.65, 1.05))
        s.life[si] = s.max_life[si]
        s.base_scale[si] = float(self._rng.uniform(0.28, 0.52))
        s.scale[si] = s.base_scale[si]
        s.phase[si] = float(self._rng.uniform(0.0, 2.0 * math.pi))
        s.alpha[si] = 0.0
        s.bank[si] = float(self._rng.uniform(0.0, 2.0 * math.pi))
        s.alive[si] = True

    def _spawn_feather_at(
        self,
        wx: float,
        wy: float,
        wz: float,
        vx: float,
        vy: float,
        vz: float,
        *,
        max_life_range: tuple[float, float] = (2.5, 3.5),
    ) -> None:
        free = np.flatnonzero(~self._feathers.alive)
        if free.size == 0:
            return
        fi = int(free[0])
        f = self._feathers
        f.pos[fi] = (wx, wy, wz)
        f.vel[fi] = (
            vx * 0.25 + float(self._rng.uniform(-0.45, 0.45)),
            vy * 0.25 + float(self._rng.uniform(0.10, 0.65)),
            vz * 0.20 + float(self._rng.uniform(-0.20, 0.25)),
        )
        f.max_life[fi] = float(self._rng.uniform(max_life_range[0], max_life_range[1]))
        f.life[fi] = f.max_life[fi]
        f.base_scale[fi] = float(self._rng.uniform(0.16, 0.28))
        f.scale[fi] = f.base_scale[fi]
        f.phase[fi] = float(self._rng.uniform(0.0, 2.0 * math.pi))
        f.alpha[fi] = 0.0
        f.bank[fi] = float(self._rng.uniform(-1.0, 1.0))
        f.alive[fi] = True

    def spawn_vanish_burst(self, person_mask: np.ndarray | None = None) -> None:
        """Prepare staggered wave-by-wave crow detachment & body erosion."""
        self.clear()
        self._mode = "vanish"
        self._erosion_mask.fill(0.0)

        n_crows = self._crows.capacity
        u_c, v_c, (cu, cv) = self._sample_mask_uvs(person_mask, n_crows)
        cx, cy, cz = mask_uv_to_world(cu, cv, _DEFAULT_Z, self._fov_y_deg, self._aspect)
        self._centroid_world[:] = (float(cx), float(cy), float(cz))

        # Pioneer crows peel from upper-right face/hand edge first (0.32..0.52s), then body wave (0.54..1.25s).
        cluster = np.sin(u_c * 13.0 + 0.4) * np.cos(v_c * 11.0 - 0.3) * 0.26 + self._rng.uniform(
            -0.16, 0.16, size=n_crows
        )
        wave_score = 0.55 * (1.0 - u_c) + 0.45 * v_c + cluster
        order = np.argsort(wave_score)
        release_times = np.empty(n_crows, dtype=np.float32)
        n_pioneer = min(3, n_crows)
        if n_pioneer > 0:
            release_times[order[:n_pioneer]] = np.linspace(0.32, 0.52, n_pioneer, dtype=np.float32)
        if n_crows > n_pioneer:
            release_times[order[n_pioneer:]] = np.linspace(
                0.54, 1.25, n_crows - n_pioneer, dtype=np.float32
            )

        z_c = _DEFAULT_Z + self._rng.uniform(-0.20, 0.20, size=n_crows).astype(np.float32)
        x_c, y_c, z_c = mask_uv_to_world(u_c, v_c, z_c, self._fov_y_deg, self._aspect)

        dx = x_c - cx
        dy = y_c - cy
        radial_len = np.maximum(0.08, np.hypot(dx, dy))
        dir_x = dx / radial_len + self._rng.uniform(-0.55, 0.55, size=n_crows).astype(np.float32)
        dir_y = (
            dy / radial_len + 0.48 + self._rng.uniform(-0.20, 0.48, size=n_crows).astype(np.float32)
        )
        # ~55% burst upward and toward the camera lens so spread-wing silhouettes fill the frame.
        forward_mask = self._rng.random(n_crows) < 0.55
        dir_z = np.where(
            forward_mask,
            self._rng.uniform(0.55, 1.15, size=n_crows),
            self._rng.uniform(-0.55, 0.25, size=n_crows),
        ).astype(np.float32)

        dir_norm = np.maximum(1e-4, np.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z))
        speeds = self._rng.uniform(
            self._config.crow_speed_min,
            self._config.crow_speed_max,
            size=n_crows,
        ).astype(np.float32)

        c = self._crows
        c.pos[:, 0] = x_c
        c.pos[:, 1] = y_c
        c.pos[:, 2] = z_c
        c.vel[:, 0] = (dir_x / dir_norm) * speeds
        c.vel[:, 1] = (dir_y / dir_norm) * speeds
        c.vel[:, 2] = (dir_z / dir_norm) * speeds
        c.anchor_uv[:, 0] = u_c
        c.anchor_uv[:, 1] = v_c
        c.release_t[:] = release_times
        c.max_life[:] = self._rng.uniform(1.65, 2.25, size=n_crows).astype(np.float32)
        c.life[:] = c.max_life
        c.base_scale[:] = self._rng.uniform(0.42, 0.78, size=n_crows).astype(np.float32)
        c.scale[:] = c.base_scale * 0.35
        c.phase[:] = self._rng.uniform(0.0, 2.0 * math.pi, size=n_crows).astype(np.float32)
        c.alpha[:] = 0.0
        c.bank[:] = 0.0
        c.sub_timer[:] = self._rng.uniform(0.12, 0.32, size=n_crows).astype(np.float32)
        c.alive[:] = False
        c.dormant[:] = True
        c.stamped[:] = False
        c.active_count = 0

    def spawn_reappear_vortex(self, person_mask: np.ndarray | None = None) -> None:
        """Stage 3-act reappear: Act 1 feathers, Act 2 targeted crows, Act 3 stamp reveal."""
        self.clear()
        self._mode = "reappear"
        self._erosion_mask.fill(1.0)
        self._update_centroid_from_mask(person_mask)
        cx, cy, cz = self._centroid_world

        # Act 1 (t=0.00s): ~70 feathers swirling across the room before crows swoop in.
        n_f = min(70, int(self._feathers.capacity * 0.50))
        f_ang = self._rng.uniform(0.0, 2.0 * math.pi, size=n_f).astype(np.float32)
        f_rad = self._rng.uniform(1.1, 2.6, size=n_f).astype(np.float32)
        f = self._feathers
        f.pos[:n_f, 0] = cx + f_rad * np.cos(f_ang)
        f.pos[:n_f, 1] = cy + f_rad * np.sin(f_ang) * 0.72
        f.pos[:n_f, 2] = cz + self._rng.uniform(-0.5, 0.4, size=n_f).astype(np.float32)
        f.vel[:n_f, 0] = -np.sin(f_ang) * 1.25
        f.vel[:n_f, 1] = np.cos(f_ang) * 1.25
        f.vel[:n_f, 2] = 0.0
        f.max_life[:n_f] = self._rng.uniform(1.65, 2.35, size=n_f).astype(np.float32)
        f.life[:n_f] = f.max_life[:n_f]
        f.base_scale[:n_f] = self._rng.uniform(0.14, 0.25, size=n_f).astype(np.float32)
        f.scale[:n_f] = f.base_scale[:n_f]
        f.phase[:n_f] = self._rng.uniform(0.0, 2.0 * math.pi, size=n_f).astype(np.float32)
        f.alpha[:n_f] = 0.0
        f.bank[:n_f] = self._rng.uniform(-1.0, 1.0, size=n_f).astype(np.float32)
        f.alive[:n_f] = True
        f.pack()

        # Act 2 (t=0.22s..1.15s): Target head cluster tightly first, then shoulders/torso, then hands.
        n_crows = self._crows.capacity
        tu, tv, _ = self._sample_mask_uvs(person_mask, n_crows)
        head_priority = (
            tv * 1.2 + np.abs(tu - 0.5) * 0.9 + self._rng.uniform(-0.06, 0.06, size=n_crows)
        )
        order = np.argsort(head_priority)
        release_times = np.empty(n_crows, dtype=np.float32)
        release_times[order] = np.linspace(0.22, 1.15, n_crows, dtype=np.float32)

        tx, ty, tz = mask_uv_to_world(tu, tv, _DEFAULT_Z, self._fov_y_deg, self._aspect)
        angles = self._rng.uniform(0.0, 2.0 * math.pi, size=n_crows).astype(np.float32)
        radii = self._rng.uniform(1.8, 3.1, size=n_crows).astype(np.float32)
        z_off = self._rng.uniform(-0.5, 0.6, size=n_crows).astype(np.float32)

        # First 14 head-priority crows spawn deep in the room behind the silhouette and swoop forward.
        deep_count = min(14, n_crows)
        deep_idx = order[:deep_count]
        radii[deep_idx] = self._rng.uniform(0.35, 1.05, size=deep_count).astype(np.float32)
        z_off[deep_idx] = self._rng.uniform(-1.8, -0.8, size=deep_count).astype(np.float32)

        c = self._crows
        c.pos[:, 0] = cx + radii * np.cos(angles)
        c.pos[:, 1] = cy + radii * np.sin(angles) * 0.72
        c.pos[:, 2] = cz + z_off
        c.vel[:, 0] = -np.sin(angles) * 1.4 - np.cos(angles) * 0.7
        c.vel[:, 1] = np.cos(angles) * 1.4 - np.sin(angles) * 0.7
        c.vel[:, 2] = -z_off * 0.65
        c.anchor_uv[:, 0] = tu
        c.anchor_uv[:, 1] = tv
        c.target_world[:, 0] = tx
        c.target_world[:, 1] = ty
        c.target_world[:, 2] = tz
        c.release_t[:] = release_times
        c.max_life[:] = self._rng.uniform(0.95, 1.30, size=n_crows).astype(np.float32)
        c.life[:] = c.max_life
        c.base_scale[:] = self._rng.uniform(0.40, 0.74, size=n_crows).astype(np.float32)
        c.scale[:] = c.base_scale
        c.phase[:] = self._rng.uniform(0.0, 2.0 * math.pi, size=n_crows).astype(np.float32)
        c.alpha[:] = 0.0
        c.bank[:] = 0.0
        c.alive[:] = False
        c.dormant[:] = True
        c.stamped[:] = False
        c.active_count = 0

    def _apply_curl_field(self, layer: _ParticleLayer, dt: float, strength: float) -> None:
        """Vectorized zero-allocation 3D trigonometric curl-noise flow field."""
        alive = layer.alive
        if not np.any(alive):
            return
        pos = layer.pos
        vel = layer.vel
        t = self._time_s * 1.15
        px = pos[:, 0] * 1.2 + t * 0.30
        py = pos[:, 1] * 1.2 - t * 0.22
        pz = pos[:, 2] * 1.2 + t * 0.18

        ax = np.sin(py) * np.cos(pz) - np.cos(pz * 1.1) * 0.5
        ay = np.sin(pz) * np.cos(px) + np.sin(px * 0.9) * 0.5
        az = np.sin(px) * np.cos(py) - np.cos(py * 1.1) * 0.4

        dt_s = dt * strength
        vel[alive, 0] += ax[alive] * dt_s
        vel[alive, 1] += ay[alive] * dt_s
        vel[alive, 2] += az[alive] * dt_s

    def _apply_vortex_attractor(
        self,
        layer: _ParticleLayer,
        dt: float,
        orbit_strength: float,
        pull_strength: float,
        *,
        retire_radius: float,
        use_per_particle_target: bool = False,
    ) -> None:
        """Apply XY orbit + 3D point attractor pulling particles to target or centroid."""
        alive = layer.alive
        if not np.any(alive):
            return

        diff = layer.scratch_a
        if use_per_particle_target:
            np.subtract(layer.pos, layer.target_world, out=diff)
        else:
            np.subtract(layer.pos, self._centroid_world, out=diff)

        dist_sq = layer.scratch_s
        np.einsum("ij,ij->i", diff, diff, out=dist_sq)
        dist = np.sqrt(np.maximum(1e-6, dist_sq))

        converged = alive & (dist < retire_radius)
        if np.any(converged):
            layer.life[converged] = np.minimum(layer.life[converged], 0.18)

        active = alive & (dist > 0.04)
        if not np.any(active):
            return

        inv_d = 1.0 / dist[active]
        dx = diff[active, 0] * inv_d
        dy = diff[active, 1] * inv_d
        dz = diff[active, 2] * inv_d

        tan_x = -dy
        tan_y = dx
        # Reduce tangential swirl near target so crows dive cleanly onto their body patch.
        swirl_fade = np.clip(dist[active] / 1.4, 0.15, 1.0)
        layer.vel[active, 0] += (tan_x * orbit_strength * swirl_fade - dx * pull_strength) * dt
        layer.vel[active, 1] += (tan_y * orbit_strength * swirl_fade - dy * pull_strength) * dt
        layer.vel[active, 2] += (-dz * pull_strength * 1.25) * dt

        damp = max(0.0, 1.0 - 1.45 * dt)
        layer.vel[active] *= damp

    def _release_dormant_crows(self, snapshot: TimelineSnapshot) -> None:
        c = self._crows
        ready = c.dormant & (snapshot.phase_elapsed_s >= c.release_t)
        if not np.any(ready):
            return

        is_reappear = snapshot.phase == EffectPhase.REAPPEARING
        for ci in np.flatnonzero(ready):
            c.dormant[ci] = False
            c.alive[ci] = True
            if not is_reappear:
                px, py, pz = float(c.pos[ci, 0]), float(c.pos[ci, 1]), float(c.pos[ci, 2])
                vx, vy, vz = float(c.vel[ci, 0]), float(c.vel[ci, 1]), float(c.vel[ci, 2])
                if self._rng.random() < 0.65:
                    self._spawn_smoke_at(px, py, pz, vx, vy)
                self._spawn_feather_at(px, py, pz, vx, vy, vz)
                if self._rng.random() < 0.45:
                    self._spawn_feather_at(px, py, pz, vx * 0.7, vy * 0.8, vz)

    def _update_crows(self, dt: float, snapshot: TimelineSnapshot) -> None:
        c = self._crows
        self._release_dormant_crows(snapshot)

        if not np.any(c.alive):
            c.active_count = 0
            return

        c.life[c.alive] -= dt
        expired = c.alive & (c.life <= 0.0)
        if np.any(expired):
            if snapshot.phase in (EffectPhase.VANISHING, EffectPhase.REAPPEARING):
                reveal = snapshot.phase == EffectPhase.REAPPEARING
                for ci in np.flatnonzero(expired & (~c.stamped)):
                    c.stamped[ci] = True
                    self._stamp_erosion(
                        float(c.anchor_uv[ci, 0]),
                        float(c.anchor_uv[ci, 1]),
                        float(self._rng.uniform(0.11, 0.16)),
                        reveal=reveal,
                    )
            c.alive[expired] = False
            c.alpha[expired] = 0.0

        alive = c.alive
        if not np.any(alive):
            c.active_count = 0
            return

        if snapshot.phase == EffectPhase.REAPPEARING:
            self._apply_vortex_attractor(
                c,
                dt,
                self._config.vortex_angular_strength * max(0.15, snapshot.vortex_strength),
                self._config.vortex_pull_strength * 1.45,
                retire_radius=0.28,
                use_per_particle_target=True,
            )

            # Stamp reveal patches as soon as crows land on their target body region.
            arriving = alive & (~c.stamped)
            if np.any(arriving):
                diff = c.pos - c.target_world
                dists = np.linalg.norm(diff, axis=1)
                landed = arriving & ((dists <= 0.30) | (c.life <= 0.35))
                for ci in np.flatnonzero(landed):
                    c.stamped[ci] = True
                    tu = float(c.anchor_uv[ci, 0])
                    tv = float(c.anchor_uv[ci, 1])
                    self._stamp_erosion(
                        tu,
                        tv,
                        float(self._rng.uniform(0.11, 0.16)),
                        reveal=True,
                    )
                    self._spawn_smoke_at(
                        float(c.target_world[ci, 0]),
                        float(c.target_world[ci, 1]),
                        float(c.target_world[ci, 2]),
                        float(c.vel[ci, 0] * 0.25),
                        float(c.vel[ci, 1] * 0.25),
                    )
        else:
            self._apply_curl_field(c, dt, self._config.curl_noise_strength)
            # Delay body hole stamping by ~0.11s so emerging crow wings cover the bite as it opens.
            if snapshot.phase == EffectPhase.VANISHING:
                to_stamp = alive & (~c.stamped) & ((c.max_life - c.life) >= 0.11)
                if np.any(to_stamp):
                    for ci in np.flatnonzero(to_stamp):
                        c.stamped[ci] = True
                        self._stamp_erosion(
                            float(c.anchor_uv[ci, 0]),
                            float(c.anchor_uv[ci, 1]),
                            float(self._rng.uniform(0.095, 0.135)),
                            reveal=False,
                        )

        speeds = np.linalg.norm(c.vel[alive], axis=1)
        s_min = self._config.crow_speed_min
        s_max = self._config.crow_speed_max
        clamped = np.clip(speeds, s_min, s_max)
        safe = speeds > 1e-4
        scale_v = np.ones_like(speeds)
        scale_v[safe] = clamped[safe] / speeds[safe]
        c.vel[alive] *= scale_v[:, None]

        c.pos[alive] += c.vel[alive] * dt
        target_bank = np.clip(-c.vel[alive, 0] * 0.30, -0.80, 0.80)
        c.bank[alive] += (target_bank - c.bank[alive]) * min(1.0, 5.5 * dt)

        age = 1.0 - (c.life[alive] / np.maximum(1e-4, c.max_life[alive]))
        fade_in = np.clip(age / 0.10, 0.0, 1.0)
        fade_out = np.clip((1.0 - age) / 0.25, 0.0, 1.0)
        c.alpha[alive] = fade_in * fade_out
        c.scale[alive] = c.base_scale[alive] * (0.58 + 0.42 * fade_in)

        if snapshot.phase == EffectPhase.VANISHING:
            c.sub_timer[alive] -= dt
            emit_mask = c.alive & (c.sub_timer <= 0.0) & (c.life > 0.38 * c.max_life)
            if np.any(emit_mask):
                for ci in np.flatnonzero(emit_mask):
                    self._spawn_feather_at(
                        float(c.pos[ci, 0]),
                        float(c.pos[ci, 1]),
                        float(c.pos[ci, 2]),
                        float(c.vel[ci, 0]),
                        float(c.vel[ci, 1]),
                        float(c.vel[ci, 2]),
                        max_life_range=(2.2, 3.1),
                    )
                    c.sub_timer[ci] = float(self._rng.uniform(0.24, 0.42))

        c.pack(sort_back_to_front=True)

    def _update_feathers(self, dt: float, snapshot: TimelineSnapshot) -> None:
        f = self._feathers
        if not np.any(f.alive):
            f.active_count = 0
            return

        f.life[f.alive] -= dt
        expired = f.alive & (f.life <= 0.0)
        if np.any(expired):
            f.alive[expired] = False
            f.alpha[expired] = 0.0

        alive = f.alive
        if not np.any(alive):
            f.active_count = 0
            return

        if snapshot.phase == EffectPhase.REAPPEARING and snapshot.vortex_strength > 0.0:
            self._apply_vortex_attractor(
                f,
                dt,
                self._config.vortex_angular_strength * 0.80 * snapshot.vortex_strength,
                self._config.vortex_pull_strength * 0.72,
                retire_radius=0.18,
            )
        else:
            f.vel[alive, 1] += self._config.feather_gravity * dt
            drag_factor = math.exp(-self._config.feather_drag * dt)
            f.vel[alive] *= drag_factor
            flutter = np.sin(
                self._time_s * (2.0 * math.pi * self._config.feather_flutter_hz) + f.phase[alive]
            )
            f.vel[alive, 0] += flutter * 0.65 * dt
            f.bank[alive] = flutter * 0.90

        f.pos[alive] += f.vel[alive] * dt
        age = 1.0 - (f.life[alive] / np.maximum(1e-4, f.max_life[alive]))
        fade_in = np.clip(age / 0.12, 0.0, 1.0)
        fade_out = np.clip((1.0 - age) / 0.30, 0.0, 1.0)
        f.alpha[alive] = 0.94 * fade_in * fade_out
        f.scale[alive] = f.base_scale[alive]
        f.pack()

    def _update_smoke(self, dt: float, snapshot: TimelineSnapshot) -> None:
        s = self._smoke
        if not np.any(s.alive):
            s.active_count = 0
            return

        s.life[s.alive] -= dt
        expired = s.alive & (s.life <= 0.0)
        if np.any(expired):
            s.alive[expired] = False
            s.alpha[expired] = 0.0

        alive = s.alive
        if not np.any(alive):
            s.active_count = 0
            return

        if snapshot.phase == EffectPhase.REAPPEARING:
            self._apply_vortex_attractor(
                s,
                dt,
                self._config.vortex_angular_strength * 0.45,
                self._config.vortex_pull_strength * 0.35,
                retire_radius=0.14,
            )
        else:
            damp = math.exp(-2.6 * dt)
            s.vel[alive] *= damp
            s.vel[alive, 1] += 0.28 * dt

        s.pos[alive] += s.vel[alive] * dt
        s.bank[alive] += 0.30 * dt

        age = 1.0 - (s.life[alive] / np.maximum(1e-4, s.max_life[alive]))
        fade_in = np.clip(age / 0.12, 0.0, 1.0)
        fade_out = np.power(np.clip(1.0 - age, 0.0, 1.0), 1.55)
        s.alpha[alive] = 0.36 * fade_in * fade_out
        s.scale[alive] = s.base_scale[alive] * (1.0 + 1.15 * age)
        s.pack()

    def update(
        self,
        dt: float,
        snapshot: TimelineSnapshot,
        person_mask: np.ndarray | None = None,
    ) -> None:
        """Advance all 3 particle pools and body erosion mask by `dt` seconds."""
        dt_safe = min(0.1, max(0.0, float(dt)))
        self._time_s += dt_safe

        if snapshot.spawn_vanish_burst:
            self.spawn_vanish_burst(person_mask)
        elif snapshot.spawn_reappear_vortex:
            self.spawn_reappear_vortex(person_mask)

        if snapshot.phase in (EffectPhase.VISIBLE, EffectPhase.INVISIBLE):
            if any(self.active_counts.values()) or self._mode != "idle":
                self.clear()
            return

        if snapshot.phase == EffectPhase.REAPPEARING:
            self._update_centroid_from_mask(person_mask)
            if snapshot.dissolve <= 0.12:
                self._erosion_mask *= max(0.0, 1.0 - dt_safe * 10.0)
        elif snapshot.phase == EffectPhase.VANISHING and snapshot.dissolve >= 0.92:
            self._erosion_mask += (1.0 - self._erosion_mask) * min(1.0, dt_safe * 8.0)

        if dt_safe <= 0.0:
            return

        self._update_crows(dt_safe, snapshot)
        self._update_feathers(dt_safe, snapshot)
        self._update_smoke(dt_safe, snapshot)
