"""Headless unit tests for perception utilities, mask refinement, HUD, and CLI check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from itachi_crow_fx.__main__ import main as cli_main
from itachi_crow_fx.app import FpsCounter
from itachi_crow_fx.config import PerceptionConfig
from itachi_crow_fx.hud import HudState, compose_preview_frame
from itachi_crow_fx.perception import (
    IrisCenters,
    MaskRefiner,
    MissingModelsError,
    extract_iris_centers,
    should_run_face_iris,
    verify_model_files,
)


def test_verify_model_files_raises_actionable_error_when_missing(tmp_path: Path) -> None:
    cfg = PerceptionConfig(models_dir="models")
    with pytest.raises(MissingModelsError, match="scripts/download_models.py"):
        verify_model_files(cfg, base_dir=tmp_path)


def test_verify_model_files_succeeds_with_non_empty_local_bundles(tmp_path: Path) -> None:
    cfg = PerceptionConfig(models_dir="models")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    for name in (cfg.segmentation_model, cfg.hand_model, cfg.face_model):
        (models_dir / name).write_bytes(b"stub-model-bytes")

    paths = verify_model_files(cfg, base_dir=tmp_path)
    assert paths.segmentation == models_dir / cfg.segmentation_model
    assert paths.hand == models_dir / cfg.hand_model
    assert paths.face == models_dir / cfg.face_model


def test_mask_refiner_cleans_speckles_fills_holes_feathers_and_ema_smooths(
    synthetic_person_mask_720p: np.ndarray,
) -> None:
    cfg = PerceptionConfig(mask_ema_alpha=0.5, mask_feather_px=7, mask_threshold=0.5)
    refiner = MaskRefiner(cfg)

    noisy = synthetic_person_mask_720p.copy()
    # External 2x2 white speckle in top-left corner (background) -> removed by MORPH_OPEN.
    noisy[20:22, 20:22] = 1.0
    # Internal 2x2 black hole near silhouette center -> filled by MORPH_CLOSE.
    noisy[446:448, 639:641] = 0.0

    first = refiner.refine(noisy).copy()
    assert first.shape == noisy.shape
    assert first.dtype == np.float32
    assert first[20, 20] == pytest.approx(0.0, abs=1e-5)
    assert first[446, 639] == pytest.approx(1.0, abs=1e-5)
    # Feathered mask must have smooth transitional values strictly in (0, 1).
    assert np.any((first > 0.05) & (first < 0.95))

    # Second frame with zero mask should blend via EMA: 0.5 * 0.0 + 0.5 * first.
    zeros = np.zeros_like(noisy)
    second = refiner.refine(zeros)
    assert second[446, 639] == pytest.approx(0.5, abs=0.05)


def test_extract_iris_centers_and_face_budget_gate(hand_landmark_factory: object) -> None:
    assert extract_iris_centers([]) is None
    assert extract_iris_centers([{"x": 0.5, "y": 0.5}] * 468) is None

    face_lms = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(478)]
    face_lms[468] = {"x": 0.44, "y": 0.31, "z": 0.0}
    face_lms[473] = {"x": 0.56, "y": 0.31, "z": 0.0}
    iris = extract_iris_centers(face_lms)
    assert iris is not None
    assert iris.left_xy == pytest.approx((0.44, 0.31))
    assert iris.right_xy == pytest.approx((0.56, 0.31))
    assert iris.left_eye_box is None

    # Populate iris ring and eyelid landmarks -> extracts iris radius & almond box
    face_lms[469] = {"x": 0.45, "y": 0.31, "z": 0.0}
    face_lms[470] = {"x": 0.44, "y": 0.30, "z": 0.0}
    face_lms[471] = {"x": 0.43, "y": 0.31, "z": 0.0}
    face_lms[472] = {"x": 0.44, "y": 0.32, "z": 0.0}
    face_lms[33] = {"x": 0.42, "y": 0.31, "z": 0.0}
    face_lms[133] = {"x": 0.46, "y": 0.31, "z": 0.0}
    face_lms[159] = {"x": 0.44, "y": 0.30, "z": 0.0}
    face_lms[145] = {"x": 0.44, "y": 0.32, "z": 0.0}
    iris_full = extract_iris_centers(face_lms)
    assert iris_full is not None
    assert iris_full.left_iris_radius == pytest.approx(0.01, abs=1e-4)
    assert iris_full.left_eye_box is not None
    assert iris_full.left_eye_box == pytest.approx((0.44, 0.31, 0.02, 0.01), abs=1e-4)

    assert should_run_face_iris([], 0.35, 0.88) is False
    assert should_run_face_iris([], 0.35, 0.88, force=True) is True

    # Hand far near top edge (y=0.05) outside chest ROI -> False
    high_hand = hand_landmark_factory((0.5, 0.05))  # type: ignore[operator]
    assert should_run_face_iris([high_hand], 0.35, 0.88) is False

    # Hand inside chest zone (y=0.60) -> True
    chest_hand = hand_landmark_factory((0.5, 0.60))  # type: ignore[operator]
    assert should_run_face_iris([chest_hand], 0.35, 0.88) is True


def test_hud_compose_preview_frame_never_mutates_clean_rgb(
    synthetic_frame_720p: np.ndarray,
    synthetic_person_mask_720p: np.ndarray,
    hand_landmark_factory: object,
) -> None:
    clean_rgb = synthetic_frame_720p.copy()
    clean_rgb.flags.writeable = False
    clean_snapshot = clean_rgb.tobytes()

    hud_state = HudState(
        fps=30.0,
        state_label="PHASE 1 PREVIEW",
        show_hud=True,
        show_fps=True,
        debug_mask_overlay=True,
        has_background_plate=False,
        bg_countdown_s=2.4,
        banner_message="Test banner",
        hands_detected=1,
        iris_centers=IrisCenters(left_xy=(0.45, 0.32), right_xy=(0.55, 0.32), confidence=1.0),
    )
    hands = [hand_landmark_factory((0.5, 0.6))]  # type: ignore[operator]

    preview_bgr = compose_preview_frame(
        clean_rgb,
        hud_state,
        person_mask=synthetic_person_mask_720p,
        hands=hands,
    )

    assert clean_rgb.tobytes() == clean_snapshot
    assert preview_bgr.shape == (720, 1280, 3)
    assert preview_bgr.dtype == np.uint8
    # Preview frame must differ visibly from raw clean_rgb due to HUD + debug overlay.
    assert not np.array_equal(preview_bgr[:, :, ::-1], clean_rgb)


def test_fps_counter_and_cli_check_command(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = FpsCounter(window_size=5)
    assert counter.tick(1.0) == pytest.approx(0.0)
    assert counter.tick(1.0 + 1.0 / 30.0) == pytest.approx(30.0, rel=1e-3)
    assert counter.tick(1.0 + 2.0 / 30.0) == pytest.approx(30.0, rel=1e-3)

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[perception]\nmodels_dir = "models"\n', encoding="utf-8")

    # Missing models -> exit code 1 with actionable message.
    code_missing = cli_main(["--config", str(cfg_path), "--check"])
    captured_err = capsys.readouterr().err
    assert code_missing == 1
    assert "scripts/download_models.py" in captured_err

    # Populate non-empty model files -> exit code 0.
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for fname in ("selfie_segmenter.tflite", "hand_landmarker.task", "face_landmarker.task"):
        (models_dir / fname).write_bytes(b"valid-test-bundle")

    code_ok = cli_main(["--config", str(cfg_path), "--check"])
    captured_out = capsys.readouterr().out
    assert code_ok == 0
    assert "OK: config valid" in captured_out
