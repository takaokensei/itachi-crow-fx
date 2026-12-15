"""Headless unit tests for typed configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from itachi_crow_fx.config import (
    AppConfig,
    CameraConfig,
    ConfigError,
    GestureConfig,
    PerceptionConfig,
    RenderingConfig,
    TimelineConfig,
    load_config,
    resolve_path,
)


def test_load_default_config_toml_matches_expected_sections_and_values(
    default_config_path: Path,
) -> None:
    cfg = load_config(default_config_path)

    assert isinstance(cfg, AppConfig)
    assert cfg.camera.device_index == 0
    assert cfg.camera.width == 1280
    assert cfg.camera.height == 720
    assert cfg.camera.target_fps == 30
    assert cfg.camera.mirror_horizontal is True

    assert cfg.background.plate_path == "assets/background_plate.png"
    assert cfg.background.countdown_seconds == pytest.approx(3.0)
    assert cfg.background.median_frame_count == 15

    assert cfg.perception.models_dir == "models"
    assert cfg.perception.mask_ema_alpha == pytest.approx(0.65)
    assert cfg.perception.mask_feather_px == 7

    assert cfg.timeline.vanish_total_s == pytest.approx(4.60)
    assert cfg.timeline.reappear_total_s == pytest.approx(3.80)
    assert cfg.swarm.crow_pool_size == 75
    assert cfg.rendering.use_blender_plates is True
    assert cfg.rendering.blender_plates_dir == "assets/vfx"
    assert cfg.rendering.crow_anim_npz == "assets/meshes/crow_anim.npz"
    assert cfg.rendering.crow_albedo_hex == "#0d0e13"
    assert cfg.rendering.motion_blur_samples == 9
    assert cfg.preview.window_title == "itachi-crow-fx"


def test_load_config_returns_defaults_when_none_and_no_file_in_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config(None)
    assert cfg == AppConfig()


def test_load_config_missing_explicit_path_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.toml"
    with pytest.raises(FileNotFoundError):
        load_config(missing)


def test_load_config_invalid_toml_raises_config_error(tmp_path: Path) -> None:
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[camera\nwidth = 1280\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid TOML"):
        load_config(bad_toml)


def test_load_config_unknown_section_raises_config_error(tmp_path: Path) -> None:
    cfg_file = tmp_path / "unknown_section.toml"
    cfg_file.write_text("[nonexistent]\nfoo = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown top-level"):
        load_config(cfg_file)


def test_load_config_unknown_key_raises_config_error(tmp_path: Path) -> None:
    cfg_file = tmp_path / "unknown_key.toml"
    cfg_file.write_text("[camera]\nwidth = 1280\nbogus_key = 42\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown key"):
        load_config(cfg_file)


def test_load_config_rejects_bool_for_int_or_float(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad_type.toml"
    cfg_file.write_text("[camera]\nwidth = true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be an integer"):
        load_config(cfg_file)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: CameraConfig(width=0), "width"),
        (lambda: CameraConfig(device_index=-1), "device_index"),
        (lambda: PerceptionConfig(mask_feather_px=4), "odd integer"),
        (lambda: PerceptionConfig(mask_ema_alpha=0.0), "mask_ema_alpha"),
        (lambda: PerceptionConfig(mask_ema_alpha=1.2), "mask_ema_alpha"),
        (
            lambda: GestureConfig(max_wrist_distance_norm=0.25, rearm_separation_norm=0.20),
            "rearm_separation_norm",
        ),
        (
            lambda: TimelineConfig(reappear_remat_start_s=2.5, reappear_remat_end_s=2.0),
            "reappear_remat_start_s",
        ),
        (lambda: RenderingConfig(crow_albedo_hex="0c0d11"), "hex color"),
        (lambda: RenderingConfig(motion_blur_samples=0), "motion_blur_samples"),
        (lambda: RenderingConfig(motion_blur_samples=17), "motion_blur_samples"),
    ],
)
def test_config_validation_bounds(factory: object, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        factory()  # type: ignore[operator]


def test_resolve_path_handles_relative_and_absolute(tmp_path: Path) -> None:
    rel = resolve_path("models/hand.task", base_dir=tmp_path)
    assert rel == tmp_path / "models" / "hand.task"

    abs_target = (tmp_path / "absolute.png").resolve()
    assert resolve_path(str(abs_target), base_dir=Path("other")) == abs_target
