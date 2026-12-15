"""Headless unit tests for 3-layer CrowSwarmSimulation physics, staging, and erosion."""

from __future__ import annotations

import numpy as np
import pytest

from itachi_crow_fx.config import SwarmConfig, TimelineConfig
from itachi_crow_fx.swarm import (
    EROSION_HEIGHT,
    EROSION_WIDTH,
    INSTANCE_FLOATS,
    CrowSwarmSimulation,
    mask_uv_to_world,
    world_to_mask_uv,
)
from itachi_crow_fx.timeline import EffectTimeline


def test_mask_uv_world_roundtrip_orientation() -> None:
    u, v = 0.25, 0.20
    x, y, z = mask_uv_to_world(u, v, z=-2.4)
    assert float(x) < 0.0
    assert float(y) > 0.0
    u_rt, v_rt = world_to_mask_uv(x, y, z)
    assert float(u_rt) == pytest.approx(u, abs=1e-5)
    assert float(v_rt) == pytest.approx(v, abs=1e-5)


def test_vanish_wave_staggering_erosion_subemission_and_expiry(
    synthetic_person_mask_720p: np.ndarray,
) -> None:
    swarm_cfg = SwarmConfig(crow_pool_size=30, feather_pool_size=90, smoke_pool_size=30)
    tl = EffectTimeline(TimelineConfig())
    sim = CrowSwarmSimulation(swarm_cfg, seed=42)

    crow_buf, _ = sim.get_crow_instances()
    feather_buf, _ = sim.get_feather_instances()
    smoke_buf, _ = sim.get_smoke_instances()
    erosion = sim.get_erosion_mask()
    crow_ptr = crow_buf.ctypes.data
    feather_ptr = feather_buf.ctypes.data
    smoke_ptr = smoke_buf.ctypes.data
    erosion_ptr = erosion.ctypes.data

    assert crow_buf.shape == (30, INSTANCE_FLOATS)
    assert feather_buf.shape == (90, INSTANCE_FLOATS)
    assert smoke_buf.shape == (30, INSTANCE_FLOATS)
    assert erosion.shape == (EROSION_HEIGHT, EROSION_WIDTH)

    # At t=0.02s (Tsukuyomi beat): all 30 crows are queued dormant and erosion_mask is still 0.
    tl.trigger_vanish()
    snap = tl.update(0.02)
    sim.update(0.02, snap, synthetic_person_mask_720p)
    assert sim.use_erosion_mask is True
    assert sim.dormant_crow_count == 30
    assert sim.active_counts["crows"] == 0
    assert float(np.max(sim.get_erosion_mask())) == pytest.approx(0.0)

    # At t ~ 0.72s (mid wave): partial wave active, erosion_mask has carved silhouette bites.
    for _ in range(21):
        snap = tl.update(1.0 / 30.0)
        sim.update(1.0 / 30.0, snap, synthetic_person_mask_720p)
    assert 0 < sim.dormant_crow_count < 30
    assert sim.active_counts["crows"] > 0
    assert sim.active_counts["smoke"] > 0
    assert sim.active_counts["feathers"] > 0
    er_mid = float(np.mean(sim.get_erosion_mask()))
    assert 0.01 < er_mid < 0.90

    # Verify active crows launched from inside the synthetic person silhouette bounding box.
    crows_active, n_crows = sim.get_crow_instances()
    u_spawn, v_spawn = world_to_mask_uv(
        crows_active[:n_crows, 0],
        crows_active[:n_crows, 1],
        crows_active[:n_crows, 2],
    )
    assert np.all((u_spawn >= 0.15) & (u_spawn <= 0.85))
    assert np.all((v_spawn >= -0.05) & (v_spawn <= 1.20))

    # Advance past wave end (~1.42s) -> all 30 crows released, zero buffer reallocations.
    for _ in range(21):
        snap = tl.update(1.0 / 30.0)
        sim.update(1.0 / 30.0, snap, synthetic_person_mask_720p)
    assert sim.dormant_crow_count == 0
    assert sim.get_crow_instances()[0].ctypes.data == crow_ptr
    assert sim.get_feather_instances()[0].ctypes.data == feather_ptr
    assert sim.get_smoke_instances()[0].ctypes.data == smoke_ptr
    assert sim.get_erosion_mask().ctypes.data == erosion_ptr

    # Advance past vanish_total_s (4.60s) -> all pools cleared cleanly in INVISIBLE.
    for _ in range(98):
        snap = tl.update(1.0 / 30.0)
        sim.update(1.0 / 30.0, snap, synthetic_person_mask_720p)
    assert sim.active_counts == {"crows": 0, "feathers": 0, "smoke": 0}


def test_empty_mask_fallback_and_reappear_crow_stamped_reveal(
    synthetic_person_mask_720p: np.ndarray,
) -> None:
    swarm_cfg = SwarmConfig(crow_pool_size=24, feather_pool_size=80, smoke_pool_size=24)
    tl = EffectTimeline(TimelineConfig())
    sim = CrowSwarmSimulation(swarm_cfg, seed=7)

    # Empty mask should still queue & release safely around fallback ellipse.
    tl.trigger_vanish()
    empty_mask = np.zeros((720, 1280), dtype=np.float32)
    for _ in range(145):
        sim.update(1.0 / 30.0, tl.update(1.0 / 30.0), empty_mask)
    assert sim.active_counts == {"crows": 0, "feathers": 0, "smoke": 0}

    # Act 1 (t=0.02s): feathers swirl first, crows dormant, erosion_mask == 1.0 (hidden).
    tl.trigger_reappear()
    snap0 = tl.update(0.02)
    sim.update(0.02, snap0, synthetic_person_mask_720p)
    assert sim.active_counts["feathers"] > 0
    assert sim.active_counts["crows"] == 0
    assert sim.dormant_crow_count == 24
    assert float(np.min(sim.get_erosion_mask())) == pytest.approx(1.0)

    # Act 2 (~0.75s): crows enter from outer perimeter and deep background.
    for _ in range(22):
        snap = tl.update(1.0 / 30.0)
        sim.update(1.0 / 30.0, snap, synthetic_person_mask_720p)
    crows_enter, n_enter = sim.get_crow_instances()
    assert n_enter > 0
    centroid = sim.centroid_world
    enter_dist = float(np.mean(np.linalg.norm(crows_enter[:n_enter, 0:3] - centroid, axis=1)))
    assert enter_dist > 0.7

    # Act 3 (~2.55s): crows dive onto body patches and stamp reveal holes (< 1.0 in erosion_mask).
    for _ in range(54):
        snap = tl.update(1.0 / 30.0)
        sim.update(1.0 / 30.0, snap, synthetic_person_mask_720p)
    assert float(np.mean(sim.get_erosion_mask())) < 0.90

    # Past 3.80s -> fully revealed (erosion_mask ~ 0.0) and pools cleared.
    for _ in range(45):
        snap = tl.update(1.0 / 30.0)
        sim.update(1.0 / 30.0, snap, synthetic_person_mask_720p)
    assert float(np.max(sim.get_erosion_mask())) < 0.10
    assert sim.active_counts == {"crows": 0, "feathers": 0, "smoke": 0}
