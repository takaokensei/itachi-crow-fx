"""Typed runtime configuration loader and validator for itachi-crow-fx.

This module uses pure Python standard-library primitives only and has zero
OpenGL, webcam, audio, or OS GUI dependencies.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


class ConfigError(ValueError):
    """Raised when configuration parsing or validation fails."""


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Webcam capture device and frame geometry settings."""

    device_index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 30
    mirror_horizontal: bool = True

    def __post_init__(self) -> None:
        if self.device_index < 0:
            raise ConfigError("camera.device_index must be >= 0")
        if self.width <= 0 or self.height <= 0:
            raise ConfigError("camera.width and camera.height must be > 0")
        if self.target_fps <= 0:
            raise ConfigError("camera.target_fps must be > 0")


@dataclass(frozen=True, slots=True)
class BackgroundConfig:
    """Clean background plate capture and exposure compensation settings."""

    plate_path: str = "assets/background_plate.png"
    countdown_seconds: float = 3.0
    median_frame_count: int = 15
    exposure_compensation: bool = True
    exposure_gain_min: float = 0.85
    exposure_gain_max: float = 1.15

    def __post_init__(self) -> None:
        if not self.plate_path.strip():
            raise ConfigError("background.plate_path must not be empty")
        if self.countdown_seconds < 0.0:
            raise ConfigError("background.countdown_seconds must be >= 0")
        if self.median_frame_count < 1:
            raise ConfigError("background.median_frame_count must be >= 1")
        if self.exposure_gain_min <= 0.0:
            raise ConfigError("background.exposure_gain_min must be > 0")
        if self.exposure_gain_min > self.exposure_gain_max:
            raise ConfigError("background.exposure_gain_min must be <= exposure_gain_max")


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    """MediaPipe local model paths and mask refinement settings."""

    models_dir: str = "models"
    segmentation_model: str = "selfie_segmenter.tflite"
    hand_model: str = "hand_landmarker.task"
    face_model: str = "face_landmarker.task"
    mask_ema_alpha: float = 0.65
    mask_feather_px: int = 7
    mask_threshold: float = 0.50
    min_hand_confidence: float = 0.60
    min_face_confidence: float = 0.55

    def __post_init__(self) -> None:
        if not self.models_dir.strip():
            raise ConfigError("perception.models_dir must not be empty")
        for attr in ("segmentation_model", "hand_model", "face_model"):
            if not getattr(self, attr).strip():
                raise ConfigError(f"perception.{attr} must not be empty")
        if not (0.0 < self.mask_ema_alpha <= 1.0):
            raise ConfigError("perception.mask_ema_alpha must be in (0.0, 1.0]")
        if self.mask_feather_px < 0 or (self.mask_feather_px > 0 and self.mask_feather_px % 2 == 0):
            raise ConfigError("perception.mask_feather_px must be 0 or a positive odd integer")
        if not (0.0 <= self.mask_threshold <= 1.0):
            raise ConfigError("perception.mask_threshold must be in [0.0, 1.0]")
        if not (0.0 <= self.min_hand_confidence <= 1.0):
            raise ConfigError("perception.min_hand_confidence must be in [0.0, 1.0]")
        if not (0.0 <= self.min_face_confidence <= 1.0):
            raise ConfigError("perception.min_face_confidence must be in [0.0, 1.0]")


@dataclass(frozen=True, slots=True)
class GestureConfig:
    """Chest hand-seal detector thresholds and hysteresis settings."""

    hold_duration_s: float = 0.28
    cooldown_duration_s: float = 0.80
    max_wrist_distance_norm: float = 0.14
    max_palm_distance_norm: float = 0.12
    rearm_separation_norm: float = 0.22
    chest_y_min: float = 0.35
    chest_y_max: float = 0.88
    dropout_grace_frames: int = 3

    def __post_init__(self) -> None:
        if self.hold_duration_s <= 0.0:
            raise ConfigError("gesture.hold_duration_s must be > 0")
        if self.cooldown_duration_s < 0.0:
            raise ConfigError("gesture.cooldown_duration_s must be >= 0")
        if self.max_wrist_distance_norm <= 0.0:
            raise ConfigError("gesture.max_wrist_distance_norm must be > 0")
        if self.max_palm_distance_norm <= 0.0:
            raise ConfigError("gesture.max_palm_distance_norm must be > 0")
        if self.rearm_separation_norm <= self.max_wrist_distance_norm:
            raise ConfigError(
                "gesture.rearm_separation_norm must be > gesture.max_wrist_distance_norm"
            )
        if not (0.0 <= self.chest_y_min < self.chest_y_max <= 1.0):
            raise ConfigError(
                "gesture.chest_y_min and chest_y_max must satisfy 0 <= min < max <= 1"
            )
        if self.dropout_grace_frames < 0:
            raise ConfigError("gesture.dropout_grace_frames must be >= 0")


@dataclass(frozen=True, slots=True)
class TimelineConfig:
    """VFX choreography timings and reduced-motion accessibility flag."""

    vanish_total_s: float = 4.60
    dissolve_duration_s: float = 1.85
    impact_pulse_duration_s: float = 0.20
    reappear_total_s: float = 3.80
    reappear_vortex_end_s: float = 2.90
    reappear_remat_start_s: float = 1.85
    reappear_remat_end_s: float = 3.05
    reduced_motion: bool = False

    def __post_init__(self) -> None:
        if self.vanish_total_s <= 0.0:
            raise ConfigError("timeline.vanish_total_s must be > 0")
        if not (0.0 < self.dissolve_duration_s <= self.vanish_total_s):
            raise ConfigError("timeline.dissolve_duration_s must be in (0, vanish_total_s]")
        if not (0.0 <= self.impact_pulse_duration_s <= self.vanish_total_s):
            raise ConfigError("timeline.impact_pulse_duration_s must be in [0, vanish_total_s]")
        if self.reappear_total_s <= 0.0:
            raise ConfigError("timeline.reappear_total_s must be > 0")
        if not (0.0 < self.reappear_vortex_end_s <= self.reappear_total_s):
            raise ConfigError("timeline.reappear_vortex_end_s must be in (0, reappear_total_s]")
        if not (
            0.0 <= self.reappear_remat_start_s < self.reappear_remat_end_s <= self.reappear_total_s
        ):
            raise ConfigError(
                "timeline.reappear_remat_start_s and reappear_remat_end_s must satisfy "
                "0 <= start < end <= reappear_total_s"
            )


@dataclass(frozen=True, slots=True)
class SwarmConfig:
    """3-layer particle pool sizes and physics parameters."""

    crow_pool_size: int = 75
    feather_pool_size: int = 150
    smoke_pool_size: int = 45
    curl_noise_strength: float = 0.95
    crow_speed_min: float = 0.85
    crow_speed_max: float = 2.05
    feather_gravity: float = -0.22
    feather_drag: float = 2.20
    feather_flutter_hz: float = 1.85
    vortex_angular_strength: float = 3.10
    vortex_pull_strength: float = 2.60

    def __post_init__(self) -> None:
        if self.crow_pool_size <= 0 or self.feather_pool_size <= 0 or self.smoke_pool_size <= 0:
            raise ConfigError("swarm pool sizes must all be > 0")
        if self.crow_speed_min <= 0.0 or self.crow_speed_min > self.crow_speed_max:
            raise ConfigError("swarm.crow_speed_min must be in (0, crow_speed_max]")
        if self.feather_drag < 0.0:
            raise ConfigError("swarm.feather_drag must be >= 0")
        if self.feather_flutter_hz < 0.0:
            raise ConfigError("swarm.feather_flutter_hz must be >= 0")


@dataclass(frozen=True, slots=True)
class RenderingConfig:
    """GPU shader, mesh override, and visual look settings."""

    use_blender_plates: bool = True
    blender_plates_dir: str = "assets/vfx"
    crow_anim_npz: str = "assets/meshes/crow_anim.npz"
    custom_crow_obj: str = ""
    crow_albedo_hex: str = "#0d0e13"
    rim_light_intensity: float = 0.16
    motion_blur_strength: float = 1.00
    motion_blur_samples: int = 9
    iris_glow_intensity: float = 1.35
    vignette_strength: float = 0.35
    monochrome_mode: bool = False

    def __post_init__(self) -> None:
        if not _HEX_COLOR_RE.match(self.crow_albedo_hex):
            raise ConfigError("rendering.crow_albedo_hex must be a 6-digit hex color like #0c0d11")
        if not (1 <= self.motion_blur_samples <= 16):
            raise ConfigError("rendering.motion_blur_samples must be in [1, 16]")
        for attr in (
            "rim_light_intensity",
            "motion_blur_strength",
            "iris_glow_intensity",
            "vignette_strength",
        ):
            if getattr(self, attr) < 0.0:
                raise ConfigError(f"rendering.{attr} must be >= 0")


@dataclass(frozen=True, slots=True)
class VCamConfig:
    """Virtual camera output settings."""

    enabled: bool = True
    backend: str = "obs"
    fps: int = 30

    def __post_init__(self) -> None:
        if not self.backend.strip():
            raise ConfigError("vcam.backend must not be empty")
        if self.fps <= 0:
            raise ConfigError("vcam.fps must be > 0")


@dataclass(frozen=True, slots=True)
class AudioConfig:
    """Procedural audio playback settings."""

    enabled: bool = True
    master_volume: float = 0.65
    custom_sfx_dir: str = "assets/audio"

    def __post_init__(self) -> None:
        if not (0.0 <= self.master_volume <= 1.0):
            raise ConfigError("audio.master_volume must be in [0.0, 1.0]")
        if not self.custom_sfx_dir.strip():
            raise ConfigError("audio.custom_sfx_dir must not be empty")


@dataclass(frozen=True, slots=True)
class PreviewConfig:
    """Local preview window and HUD defaults."""

    window_title: str = "itachi-crow-fx"
    show_hud: bool = True
    show_fps: bool = True
    debug_mask_overlay: bool = False

    def __post_init__(self) -> None:
        if not self.window_title.strip():
            raise ConfigError("preview.window_title must not be empty")


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Top-level typed runtime configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    timeline: TimelineConfig = field(default_factory=TimelineConfig)
    swarm: SwarmConfig = field(default_factory=SwarmConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)
    vcam: VCamConfig = field(default_factory=VCamConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)


_SECTION_TYPES: dict[str, type[Any]] = {
    "camera": CameraConfig,
    "background": BackgroundConfig,
    "perception": PerceptionConfig,
    "gesture": GestureConfig,
    "timeline": TimelineConfig,
    "swarm": SwarmConfig,
    "rendering": RenderingConfig,
    "vcam": VCamConfig,
    "audio": AudioConfig,
    "preview": PreviewConfig,
}


def _coerce_field_value(section: str, key: str, raw_value: Any, default_value: Any) -> Any:
    """Validate and coerce TOML field values strictly against the default type."""
    if isinstance(default_value, bool):
        if not isinstance(raw_value, bool):
            raise ConfigError(f"{section}.{key} must be a boolean")
        return raw_value
    if isinstance(default_value, int):
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            raise ConfigError(f"{section}.{key} must be an integer")
        return raw_value
    if isinstance(default_value, float):
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ConfigError(f"{section}.{key} must be a number")
        return float(raw_value)
    if isinstance(default_value, str):
        if not isinstance(raw_value, str):
            raise ConfigError(f"{section}.{key} must be a string")
        return raw_value
    return raw_value


def _parse_section(section_name: str, section_cls: type[Any], raw_section: Any) -> Any:
    """Build and validate one typed config section from a TOML table."""
    if raw_section is None:
        return section_cls()
    if not isinstance(raw_section, dict):
        raise ConfigError(f"[{section_name}] must be a TOML table")

    defaults = section_cls()
    valid_keys = {f.name for f in fields(section_cls)}
    unknown_keys = sorted(set(raw_section) - valid_keys)
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        raise ConfigError(f"Unknown key(s) in [{section_name}]: {joined}")

    kwargs: dict[str, Any] = {}
    for key, raw_value in raw_section.items():
        kwargs[key] = _coerce_field_value(
            section_name,
            key,
            raw_value,
            getattr(defaults, key),
        )
    return section_cls(**kwargs)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate an AppConfig from TOML.

    If `path` is None, loads `Path("config.toml")` when present in the current
    working directory, or returns calibrated defaults when absent.
    If an explicit `path` is provided and does not exist, FileNotFoundError is raised.
    """
    if path is None:
        target = Path("config.toml")
        if not target.exists():
            return AppConfig()
    else:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Configuration file not found: {target}")

    try:
        raw_text = target.read_text(encoding="utf-8")
        raw_data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {target}: {exc}") from exc

    unknown_sections = sorted(set(raw_data) - set(_SECTION_TYPES))
    if unknown_sections:
        joined = ", ".join(unknown_sections)
        raise ConfigError(f"Unknown top-level config section(s): {joined}")

    parsed_sections = {
        name: _parse_section(name, cls, raw_data.get(name)) for name, cls in _SECTION_TYPES.items()
    }
    return AppConfig(**parsed_sections)


def resolve_path(path_str: str, base_dir: Path | None = None) -> Path:
    """Resolve a possibly relative path against `base_dir` (defaults to CWD)."""
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    root = base_dir if base_dir is not None else Path.cwd()
    return root / candidate
