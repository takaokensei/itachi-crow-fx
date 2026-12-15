"""Headless unit tests for EffectTimeline choreography and easing curves."""

from __future__ import annotations

import pytest

from itachi_crow_fx.config import TimelineConfig
from itachi_crow_fx.timeline import (
    EffectPhase,
    EffectTimeline,
    ease_in_out_cubic,
    ease_out_cubic,
    ease_out_expo,
)


def test_easing_curves_are_monotonic_and_nonlinear() -> None:
    assert ease_out_cubic(0.0) == pytest.approx(0.0)
    assert ease_out_cubic(1.0) == pytest.approx(1.0)
    assert ease_out_cubic(0.5) > 0.5

    assert ease_out_expo(0.0) == pytest.approx(0.0)
    assert ease_out_expo(1.0) == pytest.approx(1.0)
    assert ease_out_expo(0.25) > 0.75

    assert ease_in_out_cubic(0.0) == pytest.approx(0.0)
    assert ease_in_out_cubic(0.5) == pytest.approx(0.5)
    assert ease_in_out_cubic(1.0) == pytest.approx(1.0)


def test_full_vanish_and_reappear_choreography_cycle() -> None:
    cfg = TimelineConfig()
    tl = EffectTimeline(cfg, vignette_strength=0.35)
    dt = 0.05

    # Resting VISIBLE
    snap = tl.update(dt)
    assert snap.phase == EffectPhase.VISIBLE
    assert snap.dissolve == pytest.approx(0.0)

    # Holding anticipation ramps iris glow, aura, camera zoom, and vignette; aborting returns to VISIBLE
    tl.set_holding(0.5)
    hold_snap = tl.update(dt)
    assert hold_snap.phase == EffectPhase.HOLDING
    assert hold_snap.iris_intensity > 0.5
    assert hold_snap.aura_intensity > 0.4
    assert hold_snap.camera_zoom > 0.01
    assert hold_snap.vignette > 0.1
    assert hold_snap.dissolve == pytest.approx(0.0)

    tl.set_holding(None)
    assert tl.update(dt).phase == EffectPhase.VISIBLE

    # Trigger vanish -> Tsukuyomi flash fires immediately, suspense beat keeps dissolve==0.0 until ~0.55s
    assert tl.trigger_vanish() is True
    first = tl.update(0.05)
    assert first.phase == EffectPhase.VANISHING
    assert first.spawn_vanish_burst is True
    assert first.impact_pulse > 0.5
    assert first.chromatic_aberration > 0.0
    assert first.camera_shake > 0.2
    assert first.aura_intensity > 0.8
    assert first.camera_zoom > 0.02
    assert first.dissolve == pytest.approx(0.0)

    # At t=0.40s (post-Tsukuyomi suspense beat): person still whole before pioneer crows peel off
    for _ in range(7):  # +0.35s -> 0.40s
        beat = tl.update(dt)
    assert beat.dissolve == pytest.approx(0.0)
    assert beat.iris_intensity == pytest.approx(1.0)

    # Advance past dissolve window (0.55 + 1.85 = 2.40s) -> dissolve == 1.0
    for _ in range(41):  # +2.05s -> 2.45s
        s = tl.update(dt)
        assert s.spawn_vanish_burst is False
    assert s.dissolve == pytest.approx(1.0)
    assert s.impact_pulse == pytest.approx(0.0)

    # Advance to full vanish_total_s (4.60s) -> INVISIBLE
    for _ in range(44):
        s = tl.update(dt)
    assert s.phase == EffectPhase.INVISIBLE
    assert s.dissolve == pytest.approx(1.0)

    # Holding while INVISIBLE keeps dissolve=1.0 and suppresses iris glow
    tl.set_holding(0.6)
    inv_hold = tl.update(dt)
    assert inv_hold.phase == EffectPhase.HOLDING
    assert inv_hold.dissolve == pytest.approx(1.0)
    assert inv_hold.iris_intensity == pytest.approx(0.0)
    tl.set_holding(None)
    assert tl.update(dt).phase == EffectPhase.INVISIBLE

    # Trigger reappear -> vortex flag emitted once, dissolves 1 -> 0 over [1.85, 3.05], VISIBLE at 3.80s
    assert tl.trigger_reappear() is True
    r0 = tl.update(0.02)
    assert r0.phase == EffectPhase.REAPPEARING
    assert r0.spawn_reappear_vortex is True
    assert r0.vortex_strength > 0.8
    assert r0.dissolve == pytest.approx(1.0)

    # Early gathering (~1.27s) -> light shadow_strength > 0 & aura > 0 while still dissolved
    for _ in range(25):  # +1.25s -> 1.27s
        r_shadow = tl.update(dt)
    assert r_shadow.shadow_strength > 0.01
    assert r_shadow.aura_intensity > 0.3
    assert r_shadow.dissolve == pytest.approx(1.0)

    # Mid-rematerialization (~2.47s) -> dissolve around 0.5
    for _ in range(24):  # +1.20s -> 2.47s
        r_mid = tl.update(dt)
    assert 0.0 < r_mid.dissolve < 1.0

    # Late afterglow (~3.07s) -> iris glow active, dissolve == 0.0
    for _ in range(12):  # +0.60s -> 3.07s
        r_late = tl.update(dt)
    assert r_late.dissolve == pytest.approx(0.0)
    assert r_late.iris_intensity > 0.2

    # Past 3.80s -> VISIBLE
    for _ in range(16):
        r_end = tl.update(dt)
    assert r_end.phase == EffectPhase.VISIBLE
    assert r_end.dissolve == pytest.approx(0.0)
    assert r_end.iris_intensity == pytest.approx(0.0)


def test_reduced_motion_disables_impact_pulse_and_chromatic_aberration() -> None:
    cfg = TimelineConfig(reduced_motion=True)
    tl = EffectTimeline(cfg, vignette_strength=0.35)
    assert tl.trigger_vanish() is True

    for _ in range(20):
        snap = tl.update(0.01)
        assert snap.impact_pulse == pytest.approx(0.0)
        assert snap.chromatic_aberration == pytest.approx(0.0)
        assert snap.camera_shake == pytest.approx(0.0)
        assert snap.camera_zoom == pytest.approx(0.0)
