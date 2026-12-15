"""Chest-level hand-seal gesture state machine with hysteresis and re-arm guard.

Pure Python + NumPy module with zero OpenGL, webcam, audio, or OS GUI dependencies.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from itachi_crow_fx.config import GestureConfig

_PALM_INDICES = (0, 5, 9, 13, 17)
_REQUIRED_EDGE_INDICES = (0, 8, 9, 12)
_TIP_INDICES = (8, 12)
_EDGE_MIN = 0.03
_EDGE_MAX = 0.97
_CENTER_X_MIN = 0.15
_CENTER_X_MAX = 0.85
_MAX_TIP_OVERLAP_DIST = 0.18
_MAX_DOWNWARD_TIP_OFFSET = 0.06
_MAX_MIDPOINT_SPEED = 0.85
_HOLD_HYSTERESIS_FACTOR = 1.20


class GestureState(Enum):
    """Discrete states for the chest hand-seal detector."""

    IDLE = "idle"
    HOLDING = "holding"
    TRIGGERED = "triggered"
    COOLDOWN = "cooldown"


@dataclass(frozen=True, slots=True)
class GestureSnapshot:
    """Per-frame output produced by HandSealDetector."""

    state: GestureState
    triggered: bool
    hold_progress: float
    hold_elapsed_s: float
    needs_rearm: bool
    wrist_distance: float | None
    palm_distance: float | None
    seal_pose_active: bool


@dataclass(frozen=True, slots=True)
class _PoseMetrics:
    wrist_distance: float
    palm_distance: float
    midpoint_xy: tuple[float, float]
    pose_valid: bool


def _lm_xy(lm: Any) -> tuple[float, float] | None:
    if isinstance(lm, dict):
        x, y = lm.get("x"), lm.get("y")
    else:
        x, y = getattr(lm, "x", None), getattr(lm, "y", None)
    if x is None or y is None:
        return None
    fx, fy = float(x), float(y)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return None
    return fx, fy


def _extract_hand_points(hand: Sequence[Any]) -> np.ndarray | None:
    """Validate 21 finite landmarks and return shape (21, 2) float64 array."""
    if len(hand) < 21:
        return None
    pts = np.empty((21, 2), dtype=np.float64)
    for idx in range(21):
        xy = _lm_xy(hand[idx])
        if xy is None:
            return None
        pts[idx, 0] = xy[0]
        pts[idx, 1] = xy[1]
    return pts


def _within_frame_margin(pts: np.ndarray) -> bool:
    for idx in _REQUIRED_EDGE_INDICES:
        x, y = float(pts[idx, 0]), float(pts[idx, 1])
        if not (_EDGE_MIN <= x <= _EDGE_MAX and _EDGE_MIN <= y <= _EDGE_MAX):
            return False
    return True


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


class HandSealDetector:
    """Detects a sustained chest-level two-hand seal with hysteresis and re-arm."""

    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self._state = GestureState.IDLE
        self._hold_elapsed_s = 0.0
        self._cooldown_elapsed_s = 0.0
        self._needs_rearm = False
        self._dropout_frames = 0
        self._absent_frames = 0
        self._prev_midpoint_xy: tuple[float, float] | None = None

    @property
    def state(self) -> GestureState:
        return self._state

    @property
    def needs_rearm(self) -> bool:
        return self._needs_rearm

    def reset(self) -> None:
        """Reset detector state back to IDLE."""
        self._state = GestureState.IDLE
        self._hold_elapsed_s = 0.0
        self._cooldown_elapsed_s = 0.0
        self._needs_rearm = False
        self._dropout_frames = 0
        self._absent_frames = 0
        self._prev_midpoint_xy = None

    def force_cooldown(self) -> None:
        """Enter COOLDOWN externally (e.g. after a manual keyboard trigger)."""
        self._state = GestureState.COOLDOWN
        self._hold_elapsed_s = 0.0
        self._cooldown_elapsed_s = 0.0
        self._dropout_frames = 0

    def _evaluate_hands(
        self,
        hands: Sequence[Sequence[Any]],
        dt: float,
        *,
        holding: bool,
    ) -> _PoseMetrics | None:
        if len(hands) < 2:
            self._prev_midpoint_xy = None
            return None

        # Evaluate the two hands closest at the wrist if more than 2 ever appear.
        parsed = [_extract_hand_points(h) for h in hands]
        valid_hands = [pts for pts in parsed if pts is not None]
        if len(valid_hands) < 2:
            self._prev_midpoint_xy = None
            return None

        pts_a, pts_b = valid_hands[0], valid_hands[1]
        if len(valid_hands) > 2:
            best_pair = (valid_hands[0], valid_hands[1])
            best_d = _dist2d(valid_hands[0][0], valid_hands[1][0])
            for i in range(len(valid_hands)):
                for j in range(i + 1, len(valid_hands)):
                    d = _dist2d(valid_hands[i][0], valid_hands[j][0])
                    if d < best_d:
                        best_d = d
                        best_pair = (valid_hands[i], valid_hands[j])
            pts_a, pts_b = best_pair

        wrist_dist = _dist2d(pts_a[0], pts_b[0])
        palm_a = np.mean(pts_a[_PALM_INDICES, :], axis=0)
        palm_b = np.mean(pts_b[_PALM_INDICES, :], axis=0)
        palm_dist = _dist2d(palm_a, palm_b)
        mid_x = 0.5 * float(palm_a[0] + palm_b[0])
        mid_y = 0.5 * float(palm_a[1] + palm_b[1])

        midpoint_speed = 0.0
        if self._prev_midpoint_xy is not None and dt > 1e-6:
            dx = mid_x - self._prev_midpoint_xy[0]
            dy = mid_y - self._prev_midpoint_xy[1]
            midpoint_speed = math.hypot(dx, dy) / dt
        self._prev_midpoint_xy = (mid_x, mid_y)

        if not (_within_frame_margin(pts_a) and _within_frame_margin(pts_b)):
            return _PoseMetrics(wrist_dist, palm_dist, (mid_x, mid_y), False)

        # Chest zone vertical and horizontal bounds.
        y_min = self._config.chest_y_min
        y_max = self._config.chest_y_max
        in_chest_y = (
            y_min <= float(pts_a[0, 1]) <= y_max
            and y_min <= float(pts_b[0, 1]) <= y_max
            and y_min <= float(palm_a[1]) <= y_max
            and y_min <= float(palm_b[1]) <= y_max
        )
        in_center_x = _CENTER_X_MIN <= mid_x <= _CENTER_X_MAX
        if not (in_chest_y and in_center_x):
            return _PoseMetrics(wrist_dist, palm_dist, (mid_x, mid_y), False)

        # Fingertip orientation and inter-hand tip proximity guard.
        for pts in (pts_a, pts_b):
            wrist_y = float(pts[0, 1])
            for tip_idx in _TIP_INDICES:
                if float(pts[tip_idx, 1]) > wrist_y + _MAX_DOWNWARD_TIP_OFFSET:
                    return _PoseMetrics(wrist_dist, palm_dist, (mid_x, mid_y), False)

        tip_dist = 0.5 * (_dist2d(pts_a[8], pts_b[8]) + _dist2d(pts_a[12], pts_b[12]))
        tip_limit = _MAX_TIP_OVERLAP_DIST * (_HOLD_HYSTERESIS_FACTOR if holding else 1.0)
        if tip_dist > tip_limit:
            return _PoseMetrics(wrist_dist, palm_dist, (mid_x, mid_y), False)

        # Stability guard rejects fast waving or rapid hand crossings.
        if midpoint_speed > _MAX_MIDPOINT_SPEED:
            return _PoseMetrics(wrist_dist, palm_dist, (mid_x, mid_y), False)

        # Hysteresis proximity check.
        wrist_thresh = self._config.max_wrist_distance_norm
        palm_thresh = self._config.max_palm_distance_norm
        if holding:
            wrist_thresh = min(
                wrist_thresh * _HOLD_HYSTERESIS_FACTOR,
                self._config.rearm_separation_norm * 0.95,
            )
            palm_thresh = palm_thresh * _HOLD_HYSTERESIS_FACTOR

        pose_valid = wrist_dist <= wrist_thresh and palm_dist <= palm_thresh
        return _PoseMetrics(wrist_dist, palm_dist, (mid_x, mid_y), pose_valid)

    def update(self, hands: Sequence[Sequence[Any]], dt: float) -> GestureSnapshot:
        """Advance the hand-seal state machine by `dt` seconds."""
        dt_safe = max(0.0, float(dt))
        metrics = self._evaluate_hands(
            hands,
            dt_safe,
            holding=(self._state == GestureState.HOLDING),
        )

        if metrics is None:
            self._absent_frames += 1
        else:
            self._absent_frames = 0

        wrist_dist = metrics.wrist_distance if metrics is not None else None
        palm_dist = metrics.palm_distance if metrics is not None else None
        pose_active = bool(metrics is not None and metrics.pose_valid)

        # Clear mandatory re-arm flag only once hands clearly separate or leave frame.
        if self._needs_rearm:
            separated = wrist_dist is not None and wrist_dist >= self._config.rearm_separation_norm
            left_frame = self._absent_frames > self._config.dropout_grace_frames
            if separated or left_frame:
                self._needs_rearm = False

        if self._state == GestureState.COOLDOWN:
            self._cooldown_elapsed_s += dt_safe
            if (
                self._cooldown_elapsed_s >= self._config.cooldown_duration_s
                and not self._needs_rearm
            ):
                self._state = GestureState.IDLE
                self._cooldown_elapsed_s = 0.0
                # Fall through? Keep a clean 1-frame IDLE boundary before next hold.
            return GestureSnapshot(
                state=self._state,
                triggered=False,
                hold_progress=0.0,
                hold_elapsed_s=0.0,
                needs_rearm=self._needs_rearm,
                wrist_distance=wrist_dist,
                palm_distance=palm_dist,
                seal_pose_active=pose_active,
            )

        if self._state == GestureState.IDLE:
            if pose_active and not self._needs_rearm:
                self._state = GestureState.HOLDING
                self._hold_elapsed_s = dt_safe
                self._dropout_frames = 0
                progress = min(1.0, self._hold_elapsed_s / self._config.hold_duration_s)
                if self._hold_elapsed_s >= self._config.hold_duration_s:
                    self._state = GestureState.COOLDOWN
                    self._cooldown_elapsed_s = 0.0
                    self._needs_rearm = True
                    return GestureSnapshot(
                        state=GestureState.TRIGGERED,
                        triggered=True,
                        hold_progress=1.0,
                        hold_elapsed_s=self._hold_elapsed_s,
                        needs_rearm=True,
                        wrist_distance=wrist_dist,
                        palm_distance=palm_dist,
                        seal_pose_active=True,
                    )
                return GestureSnapshot(
                    state=GestureState.HOLDING,
                    triggered=False,
                    hold_progress=progress,
                    hold_elapsed_s=self._hold_elapsed_s,
                    needs_rearm=self._needs_rearm,
                    wrist_distance=wrist_dist,
                    palm_distance=palm_dist,
                    seal_pose_active=True,
                )

            return GestureSnapshot(
                state=GestureState.IDLE,
                triggered=False,
                hold_progress=0.0,
                hold_elapsed_s=0.0,
                needs_rearm=self._needs_rearm,
                wrist_distance=wrist_dist,
                palm_distance=palm_dist,
                seal_pose_active=pose_active,
            )

        # GestureState.HOLDING
        if pose_active:
            self._dropout_frames = 0
            self._hold_elapsed_s += dt_safe
        else:
            intentional_separation = (
                wrist_dist is not None and wrist_dist >= self._config.rearm_separation_norm
            )
            if intentional_separation:
                self._state = GestureState.IDLE
                self._hold_elapsed_s = 0.0
                self._dropout_frames = 0
                return GestureSnapshot(
                    state=GestureState.IDLE,
                    triggered=False,
                    hold_progress=0.0,
                    hold_elapsed_s=0.0,
                    needs_rearm=self._needs_rearm,
                    wrist_distance=wrist_dist,
                    palm_distance=palm_dist,
                    seal_pose_active=False,
                )

            self._dropout_frames += 1
            if self._dropout_frames > self._config.dropout_grace_frames:
                self._state = GestureState.IDLE
                self._hold_elapsed_s = 0.0
                self._dropout_frames = 0
                return GestureSnapshot(
                    state=GestureState.IDLE,
                    triggered=False,
                    hold_progress=0.0,
                    hold_elapsed_s=0.0,
                    needs_rearm=self._needs_rearm,
                    wrist_distance=wrist_dist,
                    palm_distance=palm_dist,
                    seal_pose_active=False,
                )

        if self._hold_elapsed_s >= self._config.hold_duration_s:
            elapsed = self._hold_elapsed_s
            self._state = GestureState.COOLDOWN
            self._hold_elapsed_s = 0.0
            self._cooldown_elapsed_s = 0.0
            self._dropout_frames = 0
            self._needs_rearm = True
            return GestureSnapshot(
                state=GestureState.TRIGGERED,
                triggered=True,
                hold_progress=1.0,
                hold_elapsed_s=elapsed,
                needs_rearm=True,
                wrist_distance=wrist_dist,
                palm_distance=palm_dist,
                seal_pose_active=pose_active,
            )

        progress = min(1.0, self._hold_elapsed_s / self._config.hold_duration_s)
        return GestureSnapshot(
            state=GestureState.HOLDING,
            triggered=False,
            hold_progress=progress,
            hold_elapsed_s=self._hold_elapsed_s,
            needs_rearm=self._needs_rearm,
            wrist_distance=wrist_dist,
            palm_distance=palm_dist,
            seal_pose_active=pose_active,
        )
