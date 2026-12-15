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

    # Holding anticipation ramps iris glow and vignette; aborting returns to VISIBLE
    tl.set_holding(0.5)
    hold_snap = tl.update(dt)
    assert hold_snap.phase == EffectPhase.HOLDING
    assert hold_snap.iris_intensity > 0.5
    assert hold_snap.vignette > 0.1
    assert hold_snap.dissolve == pytest.approx(0.0)

    tl.set_holding(None)
    assert tl.update(dt).phase == EffectPhase.VISIBLE

    # Trigger vanish -> Tsukuyomi flash fires immediately, dissolve finishes ~1.61s, INVISIBLE at 4.80s
    assert tl.trigger_vanish() is True
    first = tl.update(0.05)
    assert first.phase == EffectPhase.VANISHING
    assert first.spawn_vanish_burst is True
    assert first.impact_pulse > 0.5
    assert first.chromatic_aberration > 0.0
    assert first.dissolve == pytest.approx(0.0)

    # Advance past dissolve window (0.36 + 1.25 = 1.61s) -> dissolve == 1.0
    for _ in range(32):  # +1.60s -> 1.65s
        s = tl.update(dt)
        assert s.spawn_vanish_burst is False
    assert s.dissolve == pytest.approx(1.0)
    assert s.impact_pulse == pytest.approx(0.0)

    # Advance to full vanish_total_s (4.80s) -> INVISIBLE
    for _ in range(65):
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

    # Trigger reappear -> vortex flag emitted once, dissolves 1 -> 0 over [1.95, 3.25], VISIBLE at 4.00s
    assert tl.trigger_reappear() is True
    r0 = tl.update(0.02)
    assert r0.phase == EffectPhase.REAPPEARING
    assert r0.spawn_reappear_vortex is True
    assert r0.vortex_strength > 0.8
    assert r0.dissolve == pytest.approx(1.0)

    # Early shadow gathering (~1.02s) -> shadow_strength > 0 while still dissolved
    for _ in range(20):  # +1.00s -> 1.02s
        r_shadow = tl.update(dt)
    assert r_shadow.shadow_strength > 0.1
    assert r_shadow.dissolve == pytest.approx(1.0)

    # Mid-rematerialization (~2.62s) -> dissolve around 0.5
    for _ in range(32):  # +1.60s -> 2.62s
        r_mid = tl.update(dt)
    assert 0.0 < r_mid.dissolve < 1.0

    # Late afterglow (~3.42s) -> iris glow peaks, dissolve == 0.0
    for _ in range(16):  # +0.80s -> 3.42s
        r_late = tl.update(dt)
    assert r_late.dissolve == pytest.approx(0.0)
    assert r_late.iris_intensity > 0.2

    # Past 4.00s -> VISIBLE
    for _ in range(15):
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
