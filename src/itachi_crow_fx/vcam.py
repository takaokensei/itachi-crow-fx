"""Clean-feed virtual camera output wrapper with graceful fallback.

Receives strictly the clean, HUD-free composited RGB8 frame from renderer.py.
`pyvirtualcam` (GPLv2 optional extra) is imported lazily only when enabled.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from itachi_crow_fx.config import VCamConfig


@dataclass(frozen=True, slots=True)
class VirtualCameraStatus:
    """Startup and runtime status of the virtual camera output."""

    active: bool
    device: str | None
    backend: str | None
    message: str


def _default_camera_factory(
    width: int,
    height: int,
    fps: int,
    backend: str,
) -> Any:
    import pyvirtualcam

    kwargs: dict[str, Any] = {
        "width": width,
        "height": height,
        "fps": fps,
        "fmt": pyvirtualcam.PixelFormat.RGB,
    }
    cleaned_backend = backend.strip()
    if cleaned_backend and cleaned_backend.lower() != "auto":
        kwargs["backend"] = cleaned_backend
    return pyvirtualcam.Camera(**kwargs)


class VirtualCameraOutput:
    """Streams clean RGB frames to OBS Virtual Camera without blocking the render loop."""

    def __init__(
        self,
        config: VCamConfig,
        width: int,
        height: int,
        *,
        camera_factory: Callable[[int, int, int, str], Any] | None = None,
    ) -> None:
        self._config = config
        self._width = width
        self._height = height
        self._camera_factory = camera_factory or _default_camera_factory
        self._cam: Any | None = None
        self._status = VirtualCameraStatus(
            active=False,
            device=None,
            backend=None,
            message="Virtual camera not started.",
        )

    @property
    def is_active(self) -> bool:
        return self._cam is not None and self._status.active

    @property
    def device_name(self) -> str | None:
        return self._status.device

    @property
    def status_message(self) -> str:
        return self._status.message

    def start(self) -> VirtualCameraStatus:
        """Open the virtual camera device, degrading gracefully if unavailable."""
        if not self._config.enabled:
            self._status = VirtualCameraStatus(
                active=False,
                device=None,
                backend=None,
                message="Virtual camera disabled in config.toml.",
            )
            return self._status

        if self._cam is not None:
            return self._status

        try:
            cam = self._camera_factory(
                self._width,
                self._height,
                self._config.fps,
                self._config.backend,
            )
        except ImportError:
            self._status = VirtualCameraStatus(
                active=False,
                device=None,
                backend=None,
                message=(
                    "pyvirtualcam is not installed. Run `uv sync --extra vcam` "
                    "to enable OBS Virtual Camera."
                ),
            )
            return self._status
        except Exception as exc:
            self._status = VirtualCameraStatus(
                active=False,
                device=None,
                backend=self._config.backend,
                message=(
                    f"Virtual camera unavailable ({exc}). Install OBS Studio and click "
                    "'Start Virtual Camera' once to register the driver."
                ),
            )
            return self._status

        device = getattr(cam, "device", self._config.backend)
        backend = getattr(cam, "backend", self._config.backend)
        self._cam = cam
        self._status = VirtualCameraStatus(
            active=True,
            device=str(device),
            backend=str(backend),
            message=f"Virtual camera active: {device}",
        )
        return self._status

    def send(self, clean_rgb: np.ndarray) -> bool:
        """Send a clean HUD-free RGB8 (H, W, 3) frame to the virtual camera."""
        if self._cam is None or not self._status.active:
            return False

        expected_shape = (self._height, self._width, 3)
        if clean_rgb.shape != expected_shape or clean_rgb.dtype != np.uint8:
            raise ValueError(
                f"VirtualCameraOutput expects {expected_shape} uint8 RGB frame, "
                f"got {clean_rgb.shape} {clean_rgb.dtype}."
            )

        frame = np.ascontiguousarray(clean_rgb, dtype=np.uint8)
        try:
            self._cam.send(frame)
            return True
        except Exception as exc:
            self._status = VirtualCameraStatus(
                active=False,
                device=self._status.device,
                backend=self._status.backend,
                message=f"Virtual camera stream stopped ({exc}).",
            )
            self.close()
            return False

    def close(self) -> None:
        """Release the virtual camera handle cleanly."""
        if self._cam is not None:
            with contextlib.suppress(Exception):
                self._cam.close()
            self._cam = None
        if self._status.active:
            self._status = VirtualCameraStatus(
                active=False,
                device=self._status.device,
                backend=self._status.backend,
                message="Virtual camera closed.",
            )

    def __enter__(self) -> VirtualCameraOutput:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
