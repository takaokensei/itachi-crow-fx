"""Headless unit tests for single-slot WebcamCapture and BackgroundPlateManager."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from itachi_crow_fx.capture import (
    BackgroundCapturePhase,
    BackgroundPlateManager,
    CameraError,
    WebcamCapture,
)
from itachi_crow_fx.config import BackgroundConfig, CameraConfig


class _FakeVideoCapture:
    """In-memory VideoCapture stub emitting BGR frames without hardware."""

    def __init__(
        self,
        frames_bgr: list[np.ndarray] | None = None,
        *,
        opened: bool = True,
    ) -> None:
        self._opened = opened
        self._frames = frames_bgr or []
        self._idx = 0
        self.props: dict[int, float] = {}
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        return self.props.get(prop_id, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or not self._frames:
            return False, None
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_webcam_capture_raises_camera_error_when_unavailable() -> None:
    cfg = CameraConfig(device_index=3)
    cap = WebcamCapture(cfg, capture_factory=lambda _idx: _FakeVideoCapture(opened=False))
    with pytest.raises(CameraError, match="Unable to open webcam device index 3"):
        cap.start()


def test_webcam_capture_converts_bgr_resizes_mirrors_and_keeps_latest_slot() -> None:
    # Create a sequence of small BGR frames with a distinct pixel marker on the left (x=0).
    frames: list[np.ndarray] = []
    for i in range(1, 25):
        bgr = np.zeros((180, 320, 3), dtype=np.uint8)
        bgr[:, :40] = (10, 20, min(250, i * 10))  # BGR: R = i*10 on left edge
        frames.append(bgr)

    fake_cap = _FakeVideoCapture(frames, opened=True)
    cfg = CameraConfig(width=160, height=90, target_fps=30, mirror_horizontal=True)

    with WebcamCapture(cfg, capture_factory=lambda _idx: fake_cap) as webcam:
        deadline = time.monotonic() + 2.0
        latest = None
        while time.monotonic() < deadline:
            latest = webcam.read_latest()
            if latest is not None and latest.frame_index >= 15:
                break
            time.sleep(0.01)

    assert fake_cap.released is True
    assert latest is not None
    assert latest.rgb.shape == (90, 160, 3)
    assert latest.rgb.dtype == np.uint8
    assert latest.rgb.flags.writeable is False
    # Mirrored: left-edge marker moved to right edge; BGR (10, 20, R) -> RGB (R, 20, 10).
    assert latest.rgb[45, -5, 2] == 10
    assert latest.rgb[45, -5, 1] == 20
    assert latest.rgb[45, -5, 0] >= 150
    assert latest.rgb[45, 5, 0] == 0


def test_background_plate_countdown_median_and_persistence(tmp_path: Path) -> None:
    cfg = BackgroundConfig(
        plate_path="assets/background_plate.png",
        countdown_seconds=1.0,
        median_frame_count=5,
        exposure_compensation=True,
    )
    manager = BackgroundPlateManager(cfg, base_dir=tmp_path)
    assert manager.load_if_compatible(160, 90) is False

    clean_room = np.full((90, 160, 3), 80, dtype=np.uint8)
    clean_room[:, :, 2] = 120
    bright_glitch = np.full((90, 160, 3), 250, dtype=np.uint8)

    manager.start_capture(now_s=10.0)
    status = manager.update(clean_room, now_s=10.4)
    assert status.phase == BackgroundCapturePhase.COUNTDOWN
    assert status.countdown_remaining_s == pytest.approx(0.6)

    # Countdown completes at t=11.0; first frame enters stack.
    status = manager.update(clean_room, now_s=11.0)
    assert status.phase == BackgroundCapturePhase.CAPTURING
    assert status.frames_collected == 1

    # Add 1 glitch frame + 3 clean frames -> median should match clean_room exactly.
    status = manager.update(bright_glitch, now_s=11.03)
    assert status.frames_collected == 2
    for step in range(2):
        status = manager.update(clean_room, now_s=11.06 + step * 0.03)
        assert status.phase == BackgroundCapturePhase.CAPTURING

    final_status = manager.update(clean_room, now_s=11.15)
    assert final_status.phase == BackgroundCapturePhase.IDLE
    assert final_status.just_completed is True
    assert final_status.error is None
    assert final_status.saved_path == tmp_path / "assets" / "background_plate.png"
    assert manager.has_plate is True
    assert np.array_equal(manager.plate, clean_room)

    # Fresh manager reloads persisted PNG when resolution matches, rejects mismatch.
    reloaded = BackgroundPlateManager(cfg, base_dir=tmp_path)
    assert reloaded.load_if_compatible(160, 90) is True
    assert np.array_equal(reloaded.plate, clean_room)

    wrong_res = BackgroundPlateManager(cfg, base_dir=tmp_path)
    assert wrong_res.load_if_compatible(320, 180) is False
    assert wrong_res.has_plate is False


def test_background_fallback_plate_and_exposure_gain_clamping(
    synthetic_frame_720p: np.ndarray,
    synthetic_person_mask_720p: np.ndarray,
    tmp_path: Path,
) -> None:
    cfg = BackgroundConfig(
        plate_path="plate.png",
        countdown_seconds=0.0,
        median_frame_count=1,
        exposure_gain_min=0.85,
        exposure_gain_max=1.15,
    )
    manager = BackgroundPlateManager(cfg, base_dir=tmp_path)

    fallback = manager.build_fallback_plate(synthetic_frame_720p, synthetic_person_mask_720p)
    assert fallback.shape == synthetic_frame_720p.shape
    assert fallback.dtype == np.uint8

    # Edge case: 100% foreground mask should not crash cv2.inpaint.
    all_fg = np.ones((720, 1280), dtype=np.float32)
    fallback_all_fg = manager.build_fallback_plate(synthetic_frame_720p, all_fg)
    assert fallback_all_fg.shape == synthetic_frame_720p.shape

    # Capture a plate with synthetic frame, then feed a much brighter frame.
    manager.start_capture(now_s=0.0)
    manager.update(synthetic_frame_720p, now_s=0.0)
    bright_frame = np.full_like(synthetic_frame_720p, 240)

    gain = 1.0
    for _ in range(40):
        gain = manager.compute_exposure_gain(bright_frame, synthetic_person_mask_720p)
    assert 0.85 <= gain <= 1.15
    assert gain == pytest.approx(1.15, abs=0.01)

    compensated = manager.get_compensated_plate(gain)
    assert compensated is not None
    assert compensated.shape == synthetic_frame_720p.shape
    # Ensure PNG saved on disk is valid (using imdecode for Unicode-safe Windows paths).
    saved_bytes = (tmp_path / "plate.png").read_bytes()
    decoded = cv2.imdecode(np.frombuffer(saved_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
