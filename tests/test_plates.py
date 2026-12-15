"""Headless unit tests for Blender Cycles VFX plate loading, anchoring, and compositing."""

from __future__ import annotations

from pathlib import Path

import cv2
import moderngl
import numpy as np
import pytest

from itachi_crow_fx.config import RenderingConfig, SwarmConfig
from itachi_crow_fx.plates import (
    BlenderPlateLibrary,
    compute_silhouette_anchor,
    estimate_room_grade,
)
from itachi_crow_fx.renderer import ModernGLRenderer, RenderParams


def test_compute_silhouette_anchor_clamps_bounds() -> None:
    off, scale = compute_silhouette_anchor(None)
    assert off == (0.0, 0.0)
    assert scale == pytest.approx(1.0)

    mask = np.zeros((180, 320), dtype=np.float32)
    mask[30:150, 20:80] = 1.0  # far left edge
    off2, scale2 = compute_silhouette_anchor(mask)
    assert -0.28 <= off2[0] <= 0.28
    assert -0.28 <= off2[1] <= 0.28
    assert 0.75 <= scale2 <= 1.30


def test_blender_plate_library_missing_fallback_and_synthetic_sampling(tmp_path: Path) -> None:
    with BlenderPlateLibrary(tmp_path / "does_not_exist") as empty_lib:
        assert empty_lib.available is False
        assert empty_lib.sample_vanish(0.5) is None
        assert empty_lib.sample_reappear(0.5) is None

    # Write tiny synthetic vanish + reappear plate clips using OpenCV mp4v
    w, h = 64, 36
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for name, f_cnt in (("vanish", 4), ("reappear", 4)):
        rgb_wr = cv2.VideoWriter(str(tmp_path / f"{name}_rgb.mp4"), fourcc, 30.0, (w, h))
        alp_wr = cv2.VideoWriter(str(tmp_path / f"{name}_alpha.mp4"), fourcc, 30.0, (w, h))
        b_rgb_wr = cv2.VideoWriter(str(tmp_path / f"{name}_back_rgb.mp4"), fourcc, 30.0, (w, h))
        b_alp_wr = cv2.VideoWriter(str(tmp_path / f"{name}_back_alpha.mp4"), fourcc, 30.0, (w, h))
        for k in range(f_cnt):
            rgb = np.full((h, w, 3), 20 * (k + 1), dtype=np.uint8)
            alp = np.full((h, w, 3), 50 * (k + 1), dtype=np.uint8)
            rgb_wr.write(rgb)
            alp_wr.write(alp)
            b_rgb_wr.write(rgb // 2)
            b_alp_wr.write(alp // 2)
        rgb_wr.release()
        alp_wr.release()
        b_rgb_wr.release()
        b_alp_wr.release()

        erosion = np.full((f_cnt, 18, 32), 128, dtype=np.uint8)
        np.savez_compressed(
            tmp_path / f"{name}_erosion.npz",
            erosion=erosion,
            fps=np.float32(30.0),
            ref_center_uv=np.array([0.5, 0.56], dtype=np.float32),
            ref_height_norm=np.float32(0.72),
        )

    mask = np.zeros((72, 128), dtype=np.float32)
    mask[10:65, 40:88] = 1.0
    with BlenderPlateLibrary(tmp_path) as lib:
        assert lib.available is True
        lib.begin_vanish(mask)
        f0 = lib.sample_vanish(0.0)
        f2 = lib.sample_vanish(2.0 / 30.0)
        assert f0 is not None and f2 is not None
        assert f0.rgb_premul.shape == (h, w, 3)
        assert f0.alpha_u8.shape == (h, w)
        assert f0.back_rgb_premul is not None
        assert f0.back_alpha_u8 is not None
        assert f0.erosion_f32.shape == (18, 32)
        assert float(f2.erosion_f32[0, 0]) == pytest.approx(128.0 / 255.0, abs=0.02)

        lib.begin_reappear(mask)
        r0 = lib.sample_reappear(0.0)
        assert r0 is not None


def test_moderngl_blender_plate_premultiplied_compositing() -> None:
    try:
        probe = moderngl.create_standalone_context(require=330)
        probe.release()
    except Exception as exc:  # pragma: no cover - depends on CI GPU driver
        pytest.skip(f"OpenGL 3.30 standalone context unavailable: {exc}")

    w, h = 160, 90
    cam = np.full((h, w, 3), 210, dtype=np.uint8)
    plate_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    plate_alpha = np.zeros((h, w), dtype=np.uint8)
    # Paint dark opaque crow block only in center region; corners have alpha=0
    plate_rgb[30:60, 60:100, :] = (12, 14, 18)
    plate_alpha[30:60, 60:100] = 255

    with ModernGLRenderer(w, h, RenderingConfig(crow_anim_npz=""), SwarmConfig()) as renderer:
        out = renderer.render(
            cam,
            RenderParams(dissolve=0.0),
            plate_rgb=plate_rgb,
            plate_alpha=plate_alpha,
            plate_offset_uv=(0.0, 0.0),
            plate_scale=1.0,
        )
        # Corner stays bright camera room (210)
        assert int(out[5, 5, 0]) > 200
        # Center displays dark premultiplied Blender crow plate
        assert int(out[45, 80, 0]) < 30

        # Dual-depth occlusion test: back crow is occluded behind person mask, visible in open room
        bg = np.full((h, w, 3), 220, dtype=np.uint8)
        cam_person = np.full((h, w, 3), 180, dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.float32)
        mask[20:70, 50:110] = 1.0  # person occupies center block

        back_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        back_alpha = np.zeros((h, w), dtype=np.uint8)
        # Back crow spans both behind person center (x=80) and outside person right shoulder (x=130)
        back_rgb[35:55, 70:140, :] = (10, 10, 14)
        back_alpha[35:55, 70:140] = 255

        front_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        front_alpha = np.zeros((h, w), dtype=np.uint8)
        front_rgb[35:55, 75:90, :] = (8, 8, 12)
        front_alpha[35:55, 75:90] = 255

        out_dual = renderer.render(
            cam_person,
            RenderParams(dissolve=0.0, use_erosion_mask=False, film_grain=0.0),
            bg_rgb=bg,
            person_mask=mask,
            plate_rgb=front_rgb,
            plate_alpha=front_alpha,
            back_plate_rgb=back_rgb,
            back_plate_alpha=back_alpha,
        )
        # At (y=45, x=100): inside intact person mask, no front crow -> person visible (>150) over back crow!
        assert int(out_dual[45, 100, 0]) > 150
        # At (y=45, x=130): outside person mask -> back crow is visible (<35)!
        assert int(out_dual[45, 130, 0]) < 35
        # At (y=45, x=82): inside person mask AND front crow -> front crow occludes person (<35)!
        assert int(out_dual[45, 82, 0]) < 35

        # Sharingan iris MUST NOT float over eroded skin/background (iris_intensity=1, erosion=1.0)
        eroded = np.ones((90, 160), dtype=np.float32)
        out_eroded_eye = renderer.render(
            cam_person,
            RenderParams(
                dissolve=0.5,
                use_erosion_mask=True,
                left_iris_xy=(0.50, 0.50),
                right_iris_xy=(0.56, 0.50),
                iris_intensity=1.0,
                film_grain=0.0,
            ),
            bg_rgb=bg,
            person_mask=mask,
            erosion_mask=eroded,
        )
        # Eye center stays neutral room (220, 220, 220) instead of bright red (>R-G)!
        eye_px = out_eroded_eye[h // 2, w // 2]
        assert int(eye_px[0]) - int(eye_px[1]) < 15


def test_estimate_room_grade_bounds_and_warm_tint() -> None:
    floor, tint = estimate_room_grade(None)
    assert floor == (0.02, 0.02, 0.025)
    assert tint == (1.0, 1.0, 1.0)

    warm_room = np.full((64, 64, 3), (170, 140, 110), dtype=np.uint8)
    warm_room[:16, :16, :] = (24, 20, 16)
    floor_w, tint_w = estimate_room_grade(warm_room)
    assert all(0.0 <= c <= 0.12 for c in floor_w)
    assert tint_w[0] > tint_w[2]
    assert all(0.88 <= c <= 1.12 for c in tint_w)
