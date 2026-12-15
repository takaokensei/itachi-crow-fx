"""Headless unit tests for the chest hand-seal gesture state machine."""

from __future__ import annotations

from typing import Any

import pytest

from itachi_crow_fx.config import GestureConfig
from itachi_crow_fx.gesture import GestureState, HandSealDetector


def _seal_hands(
    hand_landmark_factory: Any,
    center_xy: tuple[float, float] = (0.50, 0.62),
    separation: float = 0.04,
) -> list[list[dict[str, float]]]:
    cx, cy = center_xy
    left = hand_landmark_factory((cx - separation * 0.5, cy))
    right = hand_landmark_factory((cx + separation * 0.5, cy))
    return [left, right]


def test_valid_chest_seal_triggers_within_250_to_300ms(hand_landmark_factory: Any) -> None:
    cfg = GestureConfig(hold_duration_s=0.28, cooldown_duration_s=0.80)
    detector = HandSealDetector(cfg)
    dt = 1.0 / 30.0  # ~33.3 ms

    hands = _seal_hands(hand_landmark_factory)
    triggered_at_s: float | None = None
    saw_holding = False

    for frame_idx in range(1, 15):
        snap = detector.update(hands, dt)
        if snap.state == GestureState.HOLDING:
            saw_holding = True
            assert 0.0 < snap.hold_progress < 1.0
        if snap.triggered:
            assert snap.state == GestureState.TRIGGERED
            triggered_at_s = frame_idx * dt
            break

    assert saw_holding is True
    assert triggered_at_s is not None
    assert 0.25 <= triggered_at_s <= 0.31

    # Immediate next frame must transition to COOLDOWN without re-triggering.
    next_snap = detector.update(hands, dt)
    assert next_snap.state == GestureState.COOLDOWN
    assert next_snap.triggered is False
    assert next_snap.needs_rearm is True


def test_brief_accidental_touch_resets_without_trigger(hand_landmark_factory: Any) -> None:
    cfg = GestureConfig(hold_duration_s=0.28)
    detector = HandSealDetector(cfg)
    dt = 1.0 / 30.0

    clasped = _seal_hands(hand_landmark_factory, separation=0.04)
    apart = _seal_hands(hand_landmark_factory, separation=0.35)

    for _ in range(5):  # ~167 ms < 280 ms
        snap = detector.update(clasped, dt)
        assert snap.triggered is False
        assert snap.state == GestureState.HOLDING

    reset_snap = detector.update(apart, dt)
    assert reset_snap.state == GestureState.IDLE
    assert reset_snap.triggered is False
    assert reset_snap.hold_elapsed_s == pytest.approx(0.0)


def test_fast_hand_waving_and_face_touch_do_not_trigger(hand_landmark_factory: Any) -> None:
    cfg = GestureConfig(hold_duration_s=0.28)
    detector = HandSealDetector(cfg)
    dt = 1.0 / 30.0

    # 1. Fast lateral waving across chest
    for i in range(30):
        x = 0.25 + 0.50 * ((i % 6) / 5.0)
        hands = _seal_hands(hand_landmark_factory, center_xy=(x, 0.60), separation=0.03)
        snap = detector.update(hands, dt)
        assert snap.triggered is False

    # 2. Hands raised near face (y = 0.22 < chest_y_min 0.35)
    detector.reset()
    face_hands = _seal_hands(hand_landmark_factory, center_xy=(0.50, 0.22), separation=0.03)
    for _ in range(20):
        snap = detector.update(face_hands, dt)
        assert snap.triggered is False
        assert snap.state == GestureState.IDLE

    # 3. Frame-edge partial hands (x = 0.01 < 0.03)
    edge_hands = _seal_hands(hand_landmark_factory, center_xy=(0.02, 0.60), separation=0.02)
    for _ in range(20):
        snap = detector.update(edge_hands, dt)
        assert snap.triggered is False
        assert snap.state == GestureState.IDLE


def test_dropout_grace_frames_tolerate_brief_occlusion_then_abort(
    hand_landmark_factory: Any,
) -> None:
    cfg = GestureConfig(hold_duration_s=0.28, dropout_grace_frames=3)
    detector = HandSealDetector(cfg)
    dt = 1.0 / 30.0
    clasped = _seal_hands(hand_landmark_factory, separation=0.04)

    # Enter HOLDING for 3 frames (~100 ms)
    for _ in range(3):
        assert detector.update(clasped, dt).state == GestureState.HOLDING

    # Drop tracking for 3 frames (within grace) -> stays HOLDING
    for _ in range(3):
        snap = detector.update([], dt)
        assert snap.state == GestureState.HOLDING
        assert snap.triggered is False

    # Resume clasped -> finishes remaining hold and triggers cleanly
    triggered = False
    for _ in range(10):
        if detector.update(clasped, dt).triggered:
            triggered = True
            break
    assert triggered is True

    # Reset and exceed grace frames -> aborts back to IDLE
    detector.reset()
    for _ in range(3):
        assert detector.update(clasped, dt).state == GestureState.HOLDING
    for _ in range(3):
        assert detector.update([], dt).state == GestureState.HOLDING
    abort_snap = detector.update([], dt)
    assert abort_snap.state == GestureState.IDLE


def test_mandatory_rearm_prevents_repeated_triggers_until_hands_separate(
    hand_landmark_factory: Any,
) -> None:
    cfg = GestureConfig(
        hold_duration_s=0.28,
        cooldown_duration_s=0.40,
        rearm_separation_norm=0.22,
    )
    detector = HandSealDetector(cfg)
    dt = 1.0 / 30.0

    clasped = _seal_hands(hand_landmark_factory, separation=0.04)
    separated = _seal_hands(hand_landmark_factory, separation=0.30)

    # First trigger
    triggers = 0
    for _ in range(15):
        if detector.update(clasped, dt).triggered:
            triggers += 1
    assert triggers == 1

    # Keep hands clasped for 60 more frames (2.0s > cooldown) -> MUST NOT re-trigger
    for _ in range(60):
        snap = detector.update(clasped, dt)
        assert snap.triggered is False
        assert snap.needs_rearm is True

    # Separate hands to re-arm
    rearm_snap = detector.update(separated, dt)
    assert rearm_snap.needs_rearm is False
    assert rearm_snap.state == GestureState.IDLE

    # Re-clasp -> triggers a second time
    triggers_second = 0
    for _ in range(15):
        if detector.update(clasped, dt).triggered:
            triggers_second += 1
    assert triggers_second == 1


def test_sixty_second_normal_movement_zero_false_positives(hand_landmark_factory: Any) -> None:
    """Simulate 60s @ 30 FPS (1,800 frames) of normal non-seal movement."""
    cfg = GestureConfig()
    detector = HandSealDetector(cfg)
    dt = 1.0 / 30.0
    total_frames = 1800

    for idx in range(total_frames):
        t = idx * dt
        phase = idx % 180
        if phase < 45:
            # Typing / resting low below chest
            hands = [
                hand_landmark_factory((0.36, 0.92)),
                hand_landmark_factory((0.64, 0.92)),
            ]
        elif phase < 90:
            # One-handed gesturing
            hands = [hand_landmark_factory((0.40 + 0.10 * (phase / 45.0), 0.58))]
        elif phase < 135:
            # Wide conversational gesturing
            hands = _seal_hands(
                hand_landmark_factory,
                center_xy=(0.50, 0.60),
                separation=0.32 + 0.08 * ((phase % 15) / 15.0),
            )
        elif phase < 165:
            # Touching chin/face above chest zone
            hands = _seal_hands(hand_landmark_factory, center_xy=(0.50, 0.24), separation=0.05)
        else:
            # Brief 2-frame crossing while moving fast (< hold_duration_s)
            sep = 0.04 if (phase % 10) < 2 else 0.36
            x_shift = 0.35 + 0.30 * ((t * 4.0) % 1.0)
            hands = _seal_hands(hand_landmark_factory, center_xy=(x_shift, 0.62), separation=sep)

        snap = detector.update(hands, dt)
        assert snap.triggered is False, f"False positive at frame {idx} (t={t:.2f}s)"
