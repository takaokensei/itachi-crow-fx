"""Local MediaPipe perception pipeline (Selfie Segmentation, Hands, Face Iris).

Zero network calls are ever performed in this module: all `.tflite` and `.task`
model bundles are loaded exclusively from local disk (`models/`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from itachi_crow_fx.config import PerceptionConfig, resolve_path

_LEFT_IRIS_INDEX = 468
_RIGHT_IRIS_INDEX = 473
_MIN_IRIS_LANDMARKS = 474
_FULL_IRIS_LANDMARKS = 478
_DEFAULT_IRIS_RADIUS = 0.0085


class MissingModelsError(FileNotFoundError):
    """Raised when required local MediaPipe model bundles are missing."""


@dataclass(frozen=True, slots=True)
class ModelPaths:
    """Resolved local filesystem paths for MediaPipe model bundles."""

    segmentation: Path
    hand: Path
    face: Path


@dataclass(frozen=True, slots=True)
class IrisCenters:
    """Normalized [0, 1] left/right iris centers, radii, and eyelid boxes."""

    left_xy: tuple[float, float] | None = None
    right_xy: tuple[float, float] | None = None
    confidence: float = 0.0
    left_iris_radius: float = _DEFAULT_IRIS_RADIUS
    right_iris_radius: float = _DEFAULT_IRIS_RADIUS
    left_eye_box: tuple[float, float, float, float] | None = None
    right_eye_box: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class PerceptionResult:
    """Per-frame segmentation mask, hand landmarks, and optional iris centers."""

    person_mask: np.ndarray
    hands: list[list[dict[str, float]]]
    handedness: list[str]
    iris: IrisCenters | None = None
    face_ran: bool = False


def verify_model_files(config: PerceptionConfig, base_dir: Path | None = None) -> ModelPaths:
    """Verify all required MediaPipe models exist locally and are non-empty."""
    models_root = resolve_path(config.models_dir, base_dir)
    paths = ModelPaths(
        segmentation=models_root / config.segmentation_model,
        hand=models_root / config.hand_model,
        face=models_root / config.face_model,
    )

    missing = [
        p
        for p in (paths.segmentation, paths.hand, paths.face)
        if not p.is_file() or p.stat().st_size == 0
    ]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise MissingModelsError(
            f"Missing local MediaPipe model file(s): {missing_str}. "
            "Run `uv run python scripts/download_models.py` once to download them offline."
        )

    return paths


def _landmark_xy(landmark: Any) -> tuple[float, float]:
    if isinstance(landmark, dict):
        return float(landmark["x"]), float(landmark["y"])
    return float(landmark.x), float(landmark.y)


def _compute_iris_radius(
    face_landmarks: Sequence[Any],
    center_xy: tuple[float, float],
    ring_indices: tuple[int, ...],
) -> float:
    if len(face_landmarks) < _FULL_IRIS_LANDMARKS:
        return _DEFAULT_IRIS_RADIUS
    cx, cy = center_xy
    dists = []
    for idx in ring_indices:
        px, py = _landmark_xy(face_landmarks[idx])
        d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
        if 1e-4 < d < 0.08:
            dists.append(d)
    if not dists:
        return _DEFAULT_IRIS_RADIUS
    mean_r = sum(dists) / len(dists)
    return max(0.003, min(0.035, float(mean_r)))


def _compute_eye_box(
    face_landmarks: Sequence[Any],
    outer_idx: int,
    inner_idx: int,
    top_idx: int,
    bottom_idx: int,
) -> tuple[float, float, float, float] | None:
    if len(face_landmarks) < _FULL_IRIS_LANDMARKS:
        return None
    x0, _ = _landmark_xy(face_landmarks[outer_idx])
    x1, _ = _landmark_xy(face_landmarks[inner_idx])
    _, y_top = _landmark_xy(face_landmarks[top_idx])
    _, y_bot = _landmark_xy(face_landmarks[bottom_idx])
    half_w = 0.5 * abs(x1 - x0)
    if half_w <= 1e-4:
        return None
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y_top + y_bot)
    half_h = 0.5 * abs(y_bot - y_top)
    return (cx, cy, half_w, half_h)


def extract_iris_centers(face_landmarks: Sequence[Any]) -> IrisCenters | None:
    """Extract iris centers, radii, and eyelid bounds from 478 FaceLandmarker points."""
    if len(face_landmarks) < _MIN_IRIS_LANDMARKS:
        return None
    left_xy = _landmark_xy(face_landmarks[_LEFT_IRIS_INDEX])
    right_xy = _landmark_xy(face_landmarks[_RIGHT_IRIS_INDEX])
    left_r = _compute_iris_radius(face_landmarks, left_xy, (469, 470, 471, 472))
    right_r = _compute_iris_radius(face_landmarks, right_xy, (474, 475, 476, 477))
    left_box = _compute_eye_box(face_landmarks, 33, 133, 159, 145)
    right_box = _compute_eye_box(face_landmarks, 362, 263, 386, 374)
    return IrisCenters(
        left_xy=left_xy,
        right_xy=right_xy,
        confidence=1.0,
        left_iris_radius=left_r,
        right_iris_radius=right_r,
        left_eye_box=left_box,
        right_eye_box=right_box,
    )


def should_run_face_iris(
    hands: Sequence[list[dict[str, float]]],
    chest_y_min: float,
    chest_y_max: float,
    *,
    force: bool = False,
) -> bool:
    """Return True when Face Iris tracking should run on the current frame.

    Face tracking is kept idle during normal conversation unless forced (e.g.
    mask debug or active hold/reappear) or a hand enters the chest ROI.
    """
    if force:
        return True

    y_low = max(0.0, chest_y_min - 0.10)
    y_high = min(1.0, chest_y_max + 0.05)
    for hand in hands:
        if not hand:
            continue
        wrist_y = hand[0]["y"]
        palm_y = hand[9]["y"] if len(hand) > 9 else wrist_y
        if y_low <= wrist_y <= y_high or y_low <= palm_y <= y_high:
            return True
    return False


class MaskRefiner:
    """Thresholds, cleans morphology, feathers, and EMA-smooths segmentation masks.

    Pre-allocates intermediate buffers by frame shape to eliminate per-frame
    heap allocations in the hot video loop.
    """

    def __init__(self, config: PerceptionConfig) -> None:
        self._config = config
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._feather_ksize = (config.mask_feather_px | 1) if config.mask_feather_px > 0 else 0
        self._shape: tuple[int, int] | None = None
        self._binary: np.ndarray | None = None
        self._morph_tmp: np.ndarray | None = None
        self._float_buf: np.ndarray | None = None
        self._feathered: np.ndarray | None = None
        self._ema_mask: np.ndarray | None = None
        self._has_history = False

    def reset(self) -> None:
        """Clear temporal EMA history."""
        self._has_history = False

    def _ensure_buffers(self, height: int, width: int) -> None:
        shape = (height, width)
        if self._shape == shape:
            return
        self._shape = shape
        self._binary = np.empty(shape, dtype=np.uint8)
        self._morph_tmp = np.empty(shape, dtype=np.uint8)
        self._float_buf = np.empty(shape, dtype=np.float32)
        self._feathered = np.empty(shape, dtype=np.float32)
        self._ema_mask = np.empty(shape, dtype=np.float32)
        self._has_history = False

    def refine(self, raw_confidence: np.ndarray) -> np.ndarray:
        """Apply binary threshold -> open/close morphology -> Gaussian feather -> EMA."""
        if raw_confidence.ndim != 2:
            raw_confidence = np.squeeze(raw_confidence)
        h, w = raw_confidence.shape[:2]
        self._ensure_buffers(h, w)

        assert self._binary is not None
        assert self._morph_tmp is not None
        assert self._float_buf is not None
        assert self._feathered is not None
        assert self._ema_mask is not None

        # 1. Threshold confidence mask into binary uint8 {0, 255}.
        np.greater_equal(raw_confidence, self._config.mask_threshold, out=self._binary.view(bool))
        self._binary *= 255

        # 2. Opening removes external speckles; closing fills internal holes.
        cv2.morphologyEx(self._binary, cv2.MORPH_OPEN, self._morph_kernel, dst=self._morph_tmp)
        cv2.morphologyEx(self._morph_tmp, cv2.MORPH_CLOSE, self._morph_kernel, dst=self._binary)

        # 3. Convert to [0.0, 1.0] float32 and apply odd-kernel Gaussian edge feathering.
        np.multiply(self._binary, 1.0 / 255.0, out=self._float_buf, casting="unsafe")
        if self._feather_ksize > 0:
            cv2.GaussianBlur(
                self._float_buf,
                (self._feather_ksize, self._feather_ksize),
                0.0,
                dst=self._feathered,
            )
            current = self._feathered
        else:
            current = self._float_buf

        # 4. Temporal EMA smoothing across frames.
        alpha = self._config.mask_ema_alpha
        if not self._has_history:
            np.copyto(self._ema_mask, current)
            self._has_history = True
        else:
            cv2.addWeighted(current, alpha, self._ema_mask, 1.0 - alpha, 0.0, dst=self._ema_mask)

        np.clip(self._ema_mask, 0.0, 1.0, out=self._ema_mask)
        return self._ema_mask


class PerceptionEngine:
    """Runs local MediaPipe ImageSegmenter, HandLandmarker, and on-demand FaceLandmarker."""

    def __init__(self, config: PerceptionConfig, base_dir: Path | None = None) -> None:
        self._config = config
        self._paths = verify_model_files(config, base_dir=base_dir)
        self._refiner = MaskRefiner(config)

        base_options_cls = mp.tasks.BaseOptions
        vision = mp.tasks.vision
        running_mode = vision.RunningMode.VIDEO

        seg_options = vision.ImageSegmenterOptions(
            base_options=base_options_cls(model_asset_buffer=self._paths.segmentation.read_bytes()),
            running_mode=running_mode,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        hand_options = vision.HandLandmarkerOptions(
            base_options=base_options_cls(model_asset_buffer=self._paths.hand.read_bytes()),
            running_mode=running_mode,
            num_hands=2,
            min_hand_detection_confidence=config.min_hand_confidence,
            min_hand_presence_confidence=config.min_hand_confidence,
            min_tracking_confidence=config.min_hand_confidence,
        )
        face_options = vision.FaceLandmarkerOptions(
            base_options=base_options_cls(model_asset_buffer=self._paths.face.read_bytes()),
            running_mode=running_mode,
            num_faces=1,
            min_face_detection_confidence=config.min_face_confidence,
            min_face_presence_confidence=config.min_face_confidence,
            min_tracking_confidence=config.min_face_confidence,
        )

        self._segmenter = vision.ImageSegmenter.create_from_options(seg_options)
        self._hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)
        self._face_landmarker = vision.FaceLandmarker.create_from_options(face_options)

        self._last_seg_ts_ms = -1
        self._last_hand_ts_ms = -1
        self._last_face_ts_ms = -1
        self._closed = False

    @staticmethod
    def _next_monotonic_ts(candidate_ms: int, last_ms: int) -> int:
        return candidate_ms if candidate_ms > last_ms else last_ms + 1

    def process(
        self,
        frame_rgb: np.ndarray,
        timestamp_ms: int,
        *,
        detect_face: bool = False,
    ) -> PerceptionResult:
        """Run segmentation, hand tracking, and optional face iris detection on an RGB frame."""
        if self._closed:
            raise RuntimeError("PerceptionEngine has already been closed.")

        rgb_contig = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        h, w = rgb_contig.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)

        # 1. Selfie segmentation
        seg_ts = self._next_monotonic_ts(timestamp_ms, self._last_seg_ts_ms)
        self._last_seg_ts_ms = seg_ts
        seg_result = self._segmenter.segment_for_video(mp_image, seg_ts)

        if seg_result.confidence_masks:
            fg_idx = 1 if len(seg_result.confidence_masks) >= 2 else 0
            raw_mask = np.squeeze(seg_result.confidence_masks[fg_idx].numpy_view()).astype(
                np.float32, copy=False
            )
            if raw_mask.shape[:2] != (h, w):
                raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            raw_mask = np.zeros((h, w), dtype=np.float32)

        person_mask = self._refiner.refine(raw_mask)

        # 2. Hand tracking (always active to listen for chest hand seals)
        hand_ts = self._next_monotonic_ts(timestamp_ms, self._last_hand_ts_ms)
        self._last_hand_ts_ms = hand_ts
        hand_result = self._hand_landmarker.detect_for_video(mp_image, hand_ts)

        hands: list[list[dict[str, float]]] = []
        handedness: list[str] = []
        for idx, hand_lms in enumerate(hand_result.hand_landmarks or ()):
            hands.append(
                [{"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)} for lm in hand_lms]
            )
            label = "Unknown"
            if hand_result.handedness and idx < len(hand_result.handedness):
                cats = hand_result.handedness[idx]
                if cats:
                    label = str(cats[0].category_name or "Unknown")
            handedness.append(label)

        # 3. On-demand Face Iris tracking
        iris: IrisCenters | None = None
        if detect_face:
            face_ts = self._next_monotonic_ts(timestamp_ms, self._last_face_ts_ms)
            self._last_face_ts_ms = face_ts
            face_result = self._face_landmarker.detect_for_video(mp_image, face_ts)
            if face_result.face_landmarks:
                iris = extract_iris_centers(face_result.face_landmarks[0])

        return PerceptionResult(
            person_mask=person_mask,
            hands=hands,
            handedness=handedness,
            iris=iris,
            face_ran=detect_face,
        )

    def close(self) -> None:
        """Release MediaPipe task handles."""
        if self._closed:
            return
        self._closed = True
        self._segmenter.close()
        self._hand_landmarker.close()
        self._face_landmarker.close()

    def __enter__(self) -> PerceptionEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
