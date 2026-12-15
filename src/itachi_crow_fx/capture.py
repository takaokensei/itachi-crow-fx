"""Threaded single-slot webcam capture and background plate management."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from itachi_crow_fx.config import BackgroundConfig, CameraConfig, resolve_path


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or configured."""


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """Immutable snapshot of the latest webcam frame in RGB uint8 layout."""

    rgb: np.ndarray
    timestamp_s: float
    frame_index: int


class BackgroundCapturePhase(Enum):
    """Lifecycle states for 3-second countdown + median background capture."""

    IDLE = "idle"
    COUNTDOWN = "countdown"
    CAPTURING = "capturing"


@dataclass(frozen=True, slots=True)
class BackgroundCaptureStatus:
    """Progress snapshot returned on each background plate update tick."""

    phase: BackgroundCapturePhase
    countdown_remaining_s: float = 0.0
    frames_collected: int = 0
    frames_required: int = 0
    just_completed: bool = False
    saved_path: Path | None = None
    error: str | None = None


def _default_capture_factory(device_index: int) -> Any:
    """Open cv2.VideoCapture preferring DirectShow on Windows."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
        return cv2.VideoCapture(device_index, cv2.CAP_ANY)
    return cv2.VideoCapture(device_index)


class WebcamCapture:
    """Dedicated single-slot webcam capture thread with zero queue buildup."""

    def __init__(
        self,
        config: CameraConfig,
        capture_factory: Callable[[int], Any] | None = None,
    ) -> None:
        self._config = config
        self._capture_factory = capture_factory or _default_capture_factory
        self._cap: Any | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: CapturedFrame | None = None
        self._frame_counter = 0
        self._last_error: str | None = None
        self._actual_resolution: tuple[int, int] = (config.width, config.height)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def actual_resolution(self) -> tuple[int, int]:
        return self._actual_resolution

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> None:
        """Open the camera device and start the single-slot reader thread."""
        if self.is_running:
            return

        cap = self._capture_factory(self._config.device_index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(
                f"Unable to open webcam device index {self._config.device_index}. "
                "Verify the camera is connected and not exclusively locked by another app, "
                "or pass --camera-index <N>."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._config.height))
        cap.set(cv2.CAP_PROP_FPS, float(self._config.target_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self._config.width)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self._config.height)
        self._actual_resolution = (actual_w, actual_h)
        self._cap = cap
        self._stop_event.clear()
        self._last_error = None
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="itachi-webcam-capture",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        target_w = self._config.width
        target_h = self._config.height
        mirror = self._config.mirror_horizontal

        while not self._stop_event.is_set() and self._cap is not None:
            ok, bgr_frame = self._cap.read()
            if not ok or bgr_frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    self._last_error = "Webcam stopped returning frames."
                time.sleep(0.005)
                continue

            consecutive_failures = 0
            if bgr_frame.shape[0] != target_h or bgr_frame.shape[1] != target_w:
                bgr_frame = cv2.resize(
                    bgr_frame,
                    (target_w, target_h),
                    interpolation=cv2.INTER_LINEAR,
                )

            if mirror:
                bgr_frame = cv2.flip(bgr_frame, 1)

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            rgb_frame = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
            rgb_frame.flags.writeable = False

            now_s = time.monotonic()
            with self._lock:
                self._frame_counter += 1
                self._latest_frame = CapturedFrame(
                    rgb=rgb_frame,
                    timestamp_s=now_s,
                    frame_index=self._frame_counter,
                )

    def read_latest(self) -> CapturedFrame | None:
        """Return the most recently captured RGB frame without blocking or queuing."""
        with self._lock:
            return self._latest_frame

    def stop(self) -> None:
        """Stop the capture thread and release the webcam device."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> WebcamCapture:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


class BackgroundPlateManager:
    """Manages clean room plate capture, persistence, fallback, and exposure gain."""

    def __init__(self, config: BackgroundConfig, base_dir: Path | None = None) -> None:
        self._config = config
        self._plate_path = resolve_path(config.plate_path, base_dir)
        self._plate: np.ndarray | None = None
        self._plate_luma: float = 0.0
        self._exposure_gain: float = 1.0

        self._phase = BackgroundCapturePhase.IDLE
        self._countdown_start_s = 0.0
        self._frame_stack: np.ndarray | None = None
        self._frames_collected = 0

    @property
    def plate(self) -> np.ndarray | None:
        return self._plate

    @property
    def has_plate(self) -> bool:
        return self._plate is not None

    @property
    def plate_path(self) -> Path:
        return self._plate_path

    @property
    def phase(self) -> BackgroundCapturePhase:
        return self._phase

    @property
    def exposure_gain(self) -> float:
        return self._exposure_gain

    def load_if_compatible(self, width: int, height: int) -> bool:
        """Load persisted background plate if present and matching (width, height)."""
        if not self._plate_path.is_file():
            return False

        try:
            raw_bytes = self._plate_path.read_bytes()
        except OSError:
            return False
        if not raw_bytes:
            return False

        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (height, width, 3):
            return False

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        self._set_plate(rgb)
        return True

    def _set_plate(self, rgb_plate: np.ndarray) -> None:
        plate = np.ascontiguousarray(rgb_plate, dtype=np.uint8)
        plate.flags.writeable = False
        self._plate = plate
        self._plate_luma = self._compute_mean_luma(plate)
        self._exposure_gain = 1.0

    @staticmethod
    def _compute_mean_luma(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
        # Rec. 601 approximate luma weights over uint8 RGB.
        luma = (
            0.299 * rgb[:, :, 0].astype(np.float32)
            + 0.587 * rgb[:, :, 1].astype(np.float32)
            + 0.114 * rgb[:, :, 2].astype(np.float32)
        )
        if mask is None:
            return float(np.mean(luma))
        if not np.any(mask):
            return 0.0
        return float(np.mean(luma[mask]))

    def start_capture(self, now_s: float | None = None) -> None:
        """Begin the 3-second countdown followed by temporal median capture."""
        current = time.monotonic() if now_s is None else now_s
        self._countdown_start_s = current
        self._frame_stack = None
        self._frames_collected = 0
        if self._config.countdown_seconds <= 0.0:
            self._phase = BackgroundCapturePhase.CAPTURING
        else:
            self._phase = BackgroundCapturePhase.COUNTDOWN

    def cancel_capture(self) -> None:
        """Abort an active countdown or frame-stacking capture."""
        self._phase = BackgroundCapturePhase.IDLE
        self._frame_stack = None
        self._frames_collected = 0

    def update(self, frame_rgb: np.ndarray, now_s: float | None = None) -> BackgroundCaptureStatus:
        """Advance countdown / median stacking with the latest RGB frame."""
        required = self._config.median_frame_count
        if self._phase == BackgroundCapturePhase.IDLE:
            return BackgroundCaptureStatus(
                phase=BackgroundCapturePhase.IDLE,
                frames_required=required,
            )

        current = time.monotonic() if now_s is None else now_s
        if self._phase == BackgroundCapturePhase.COUNTDOWN:
            elapsed = max(0.0, current - self._countdown_start_s)
            remaining = max(0.0, self._config.countdown_seconds - elapsed)
            if remaining > 0.0:
                return BackgroundCaptureStatus(
                    phase=BackgroundCapturePhase.COUNTDOWN,
                    countdown_remaining_s=remaining,
                    frames_collected=0,
                    frames_required=required,
                )
            self._phase = BackgroundCapturePhase.CAPTURING

        # Allocate once at the start of CAPTURING for zero per-frame stack reallocations.
        if self._frame_stack is None or self._frame_stack.shape[1:] != frame_rgb.shape:
            self._frame_stack = np.empty((required, *frame_rgb.shape), dtype=np.uint8)
            self._frames_collected = 0

        self._frame_stack[self._frames_collected] = frame_rgb
        self._frames_collected += 1

        if self._frames_collected < required:
            return BackgroundCaptureStatus(
                phase=BackgroundCapturePhase.CAPTURING,
                frames_collected=self._frames_collected,
                frames_required=required,
            )

        median_rgb = np.median(self._frame_stack, axis=0).astype(np.uint8)
        self._frame_stack = None
        self._frames_collected = 0
        self._phase = BackgroundCapturePhase.IDLE
        self._set_plate(median_rgb)

        error: str | None = None
        saved_path: Path | None = None
        try:
            self._plate_path.parent.mkdir(parents=True, exist_ok=True)
            bgr = cv2.cvtColor(median_rgb, cv2.COLOR_RGB2BGR)
            ext = self._plate_path.suffix or ".png"
            ok, encoded = cv2.imencode(ext, bgr)
            if ok:
                self._plate_path.write_bytes(encoded.tobytes())
                saved_path = self._plate_path
            else:
                error = f"Failed to encode background plate for {self._plate_path}"
        except OSError as exc:
            error = f"Failed to save background plate: {exc}"

        return BackgroundCaptureStatus(
            phase=BackgroundCapturePhase.IDLE,
            frames_collected=required,
            frames_required=required,
            just_completed=True,
            saved_path=saved_path,
            error=error,
        )

    def build_fallback_plate(self, frame_rgb: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
        """Create a soft non-person room estimate when no clean plate was captured."""
        h, w = frame_rgb.shape[:2]
        small_w = max(64, w // 4)
        small_h = max(36, h // 4)

        small_rgb = cv2.resize(frame_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(
            person_mask.astype(np.float32),
            (small_w, small_h),
            interpolation=cv2.INTER_AREA,
        )
        inpaint_mask = (small_mask > 0.25).astype(np.uint8) * 255

        if np.any(inpaint_mask) and np.any(inpaint_mask == 0):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            dilated = cv2.dilate(inpaint_mask, kernel, iterations=2)
            if np.any(dilated == 0):
                inpainted = cv2.inpaint(small_rgb, dilated, 5.0, cv2.INPAINT_TELEA)
            else:
                inpainted = cv2.inpaint(small_rgb, inpaint_mask, 5.0, cv2.INPAINT_TELEA)
        elif np.all(inpaint_mask > 0):
            # Entire frame flagged as foreground: heavy blur avoids solid black output.
            inpainted = cv2.GaussianBlur(small_rgb, (31, 31), 0)
        else:
            inpainted = small_rgb

        upscaled = cv2.resize(inpainted, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(upscaled, (21, 21), 0)

    def compute_exposure_gain(self, frame_rgb: np.ndarray, person_mask: np.ndarray) -> float:
        """Update and return clamped ambient exposure gain from unmasked room pixels."""
        if (
            not self._config.exposure_compensation
            or self._plate is None
            or self._plate_luma <= 1e-3
            or frame_rgb.shape != self._plate.shape
        ):
            self._exposure_gain = 1.0
            return self._exposure_gain

        sub_rgb = frame_rgb[::8, ::8]
        bg_pixels = person_mask[::8, ::8] < 0.05
        if int(np.count_nonzero(bg_pixels)) < max(1, int(bg_pixels.size * 0.01)):
            return self._exposure_gain

        live_bg_luma = self._compute_mean_luma(sub_rgb, mask=bg_pixels)
        raw_gain = live_bg_luma / self._plate_luma
        clamped = float(
            np.clip(raw_gain, self._config.exposure_gain_min, self._config.exposure_gain_max)
        )
        self._exposure_gain = 0.85 * self._exposure_gain + 0.15 * clamped
        return self._exposure_gain

    def get_compensated_plate(self, gain: float | None = None) -> np.ndarray | None:
        """Return the stored plate optionally scaled by exposure gain."""
        if self._plate is None:
            return None
        active_gain = self._exposure_gain if gain is None else gain
        active_gain = float(
            np.clip(active_gain, self._config.exposure_gain_min, self._config.exposure_gain_max)
        )
        if abs(active_gain - 1.0) < 1e-3:
            return self._plate
        scaled = np.clip(self._plate.astype(np.float32) * active_gain, 0.0, 255.0)
        return scaled.astype(np.uint8)
