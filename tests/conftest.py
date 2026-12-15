"""Shared headless pytest fixtures for itachi-crow-fx.

These fixtures provide synthetic video frames, person masks, and MediaPipe-style
normalized hand landmark sequences so gesture, timeline, and swarm tests run
deterministically without a webcam, GPU context, or display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def default_config_path(project_root: Path) -> Path:
    return project_root / "config.toml"


@pytest.fixture
def synthetic_frame_720p() -> np.ndarray:
    """Return a deterministic 1280x720 RGB uint8 test frame."""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 0] = 30
    frame[:, :, 1] = 36
    frame[:, :, 2] = 48
    return frame


@pytest.fixture
def synthetic_person_mask_720p() -> np.ndarray:
    """Return a centered elliptical float32 silhouette mask in [0.0, 1.0]."""
    h, w = 720, 1280
    yy, xx = np.ogrid[:h, :w]
    cx, cy = w * 0.5, h * 0.62
    rx, ry = w * 0.16, h * 0.36
    dist_sq = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    mask = np.clip(1.0 - (dist_sq - 0.85) / 0.25, 0.0, 1.0).astype(np.float32)
    return mask


def make_hand_landmarks(
    wrist_xy: tuple[float, float],
    spread: float = 0.06,
) -> list[dict[str, float]]:
    """Build a simplified 21-point MediaPipe hand landmark array in [0, 1] space."""
    wx, wy = wrist_xy
    landmarks: list[dict[str, float]] = []
    for idx in range(21):
        # Landmark 0 is wrist; 5/9/13/17 are MCP knuckles; 8/12/16/20 are fingertips.
        finger = (idx - 1) // 4 if idx > 0 else 0
        joint = ((idx - 1) % 4) + 1 if idx > 0 else 0
        dx = (finger - 2) * (spread * 0.22) if idx > 0 else 0.0
        dy = -joint * (spread * 0.45) if idx > 0 else 0.0
        landmarks.append({"x": float(wx + dx), "y": float(wy + dy), "z": 0.0})
    return landmarks


@pytest.fixture
def hand_landmark_factory() -> Any:
    """Expose the synthetic 21-point hand landmark builder to tests."""
    return make_hand_landmarks
