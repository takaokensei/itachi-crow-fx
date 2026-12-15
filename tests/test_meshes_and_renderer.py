"""Headless geometry tests for meshes.py and offscreen GPU tests for renderer.py."""

from __future__ import annotations

from pathlib import Path

import moderngl
import numpy as np
import pytest

from itachi_crow_fx.config import RenderingConfig, SwarmConfig
from itachi_crow_fx.meshes import (
    build_billboard_quad_mesh,
    build_feather_mesh,
    build_procedural_crow_mesh,
    load_crow_mesh,
)
from itachi_crow_fx.renderer import INSTANCE_FLOATS, ModernGLRenderer, RenderParams


def test_procedural_crow_mesh_contract() -> None:
    mesh = build_procedural_crow_mesh()
    assert mesh.layout == "3f 3f 1f"
    assert mesh.attributes == ("a_pos", "a_normal", "a_wing_weight")
    assert mesh.vertices.dtype == np.float32
    assert mesh.indices.dtype == np.uint32
    assert mesh.triangle_count >= 60

    pos = mesh.vertices[:, 0:3]
    normals = mesh.vertices[:, 3:6]
    weights = mesh.vertices[:, 6]

    # Symmetric wingspan within [-0.5, +0.5] and unit normals.
    assert float(np.min(pos[:, 0])) == pytest.approx(-0.5, abs=1e-4)
    assert float(np.max(pos[:, 0])) == pytest.approx(0.5, abs=1e-4)
    norm_lens = np.linalg.norm(normals, axis=1)
    assert np.allclose(norm_lens, 1.0, atol=1e-4)

    # Torso/head/tail (|x| <= 0.08) must have zero wing weight; wingtips must exceed 0.9.
    torso_mask = np.abs(pos[:, 0]) <= 0.08
    tip_mask = np.abs(pos[:, 0]) >= 0.45
    assert np.allclose(weights[torso_mask], 0.0)
    assert np.all(weights[tip_mask] >= 0.99)


def test_load_custom_obj_crow_mesh_normalizes_and_weights(tmp_path: Path) -> None:
    obj_path = tmp_path / "custom_crow.obj"
    obj_path.write_text(
        "\n".join(
            [
                "v -4.0 0.0 0.0",
                "v  4.0 0.0 0.0",
                "v  0.0 0.0 3.0",
                "v  0.0 1.0 0.0",
                "f 1 2 3",
                "f 1 3 4",
                "f 3 2 4",
                "f 2 1 4",
            ]
        ),
        encoding="utf-8",
    )

    mesh = load_crow_mesh(str(obj_path))
    pos = mesh.vertices[:, 0:3]
    weights = mesh.vertices[:, 6]
    assert float(np.max(np.abs(pos[:, 0]))) == pytest.approx(0.5, abs=1e-5)
    assert float(np.min(weights)) == pytest.approx(0.0)
    assert float(np.max(weights)) == pytest.approx(1.0)


def test_feather_and_quad_meshes() -> None:
    feather = build_feather_mesh()
    assert feather.layout == "3f 3f 2f"
    assert feather.triangle_count > 4

    quad = build_billboard_quad_mesh()
    assert quad.layout == "2f 2f"
    assert quad.triangle_count == 2


def test_moderngl_offscreen_renderer_orientation_and_multipass(
    synthetic_frame_720p: np.ndarray,
    synthetic_person_mask_720p: np.ndarray,
) -> None:
    try:
        probe = moderngl.create_standalone_context(require=330)
        probe.release()
    except Exception as exc:  # pragma: no cover - depends on CI GPU driver
        pytest.skip(f"OpenGL 3.30 standalone context unavailable: {exc}")

    w, h = 320, 180
    cam = np.zeros((h, w, 3), dtype=np.uint8)
    cam[:24, :, :] = (230, 30, 30)  # Top-row red stripe to verify zero vertical inversion
    cam[24:, :, :] = (25, 35, 55)

    bg = np.full((h, w, 3), 200, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[40:150, 100:220] = 1.0

    crows = np.zeros((3, INSTANCE_FLOATS), dtype=np.float32)
    crows[0] = [0.0, 0.0, -2.2, 1.5, 0.4, 0.8, 0.35, 0.5, 1.0, 0.2, 0.8, 0.0]
    crows[1] = [-0.5, 0.2, -1.6, 0.9, -0.2, 1.8, 0.30, 1.4, 0.9, -0.3, 0.6, 0.0]
    crows[2] = [0.4, -0.1, -2.5, -1.2, 0.5, -0.4, 0.28, 2.2, 0.85, 0.1, 0.9, 0.0]

    feathers = np.zeros((2, INSTANCE_FLOATS), dtype=np.float32)
    feathers[0] = [0.1, 0.1, -2.0, 0.1, -0.3, 0.0, 0.15, 0.7, 0.9, 0.4, 0.7, 1.0]
    feathers[1] = [-0.2, 0.0, -2.1, -0.1, -0.2, 0.0, 0.14, 1.9, 0.8, -0.4, 0.5, 1.0]

    smoke = np.zeros((2, INSTANCE_FLOATS), dtype=np.float32)
    smoke[0] = [0.0, 0.0, -2.3, 0.0, 0.1, 0.0, 0.8, 0.3, 0.65, 0.2, 0.7, 2.0]
    smoke[1] = [0.2, -0.1, -2.3, 0.1, 0.1, 0.0, 0.7, 1.1, 0.60, 0.9, 0.6, 2.0]

    with ModernGLRenderer(w, h, RenderingConfig(), SwarmConfig()) as renderer:
        # 1. Idle passthrough: top red stripe MUST stay on top rows (no vertical flip!)
        out_idle = renderer.render(cam, RenderParams(dissolve=0.0))
        assert out_idle.shape == (h, w, 3)
        assert out_idle.dtype == np.uint8
        assert out_idle[10, w // 2, 0] > 200
        assert out_idle[10, w // 2, 2] < 60
        assert out_idle[-10, w // 2, 2] > 40

        # 2. Regression test: crows rendered over bright room MUST NOT wipe room to black!
        out_room_with_crows = renderer.render(
            cam,
            RenderParams(dissolve=1.0, time_s=0.4),
            bg_rgb=bg,
            person_mask=mask,
            crow_instances=crows,
        )
        # Corner pixel (10, 10) has no crow -> must keep bright room background (200, 200, 200).
        assert int(out_room_with_crows[10, 10, 0]) > 180
        assert int(out_room_with_crows[10, 10, 1]) > 180
        assert int(out_room_with_crows[10, 10, 2]) > 180

        # 3. Active crow-coupled erosion + shadow + iris glow + 7-tap motion blur + impact pulse
        erosion = np.zeros((90, 160), dtype=np.float32)
        erosion[30:60, 60:100] = 1.0  # carved center bite
        out_fx = renderer.render(
            cam,
            RenderParams(
                dissolve=0.45,
                bg_gain=1.0,
                time_s=0.4,
                left_iris_xy=(0.45, 0.35),
                right_iris_xy=(0.55, 0.35),
                iris_intensity=1.0,
                impact_pulse=0.5,
                chromatic_aberration=0.01,
                vignette=0.35,
                monochrome=False,
                use_erosion_mask=True,
                shadow_strength=0.25,
            ),
            bg_rgb=bg,
            person_mask=mask,
            erosion_mask=erosion,
            smoke_instances=smoke,
            crow_instances=crows,
            feather_instances=feathers,
        )
        assert out_fx.shape == (h, w, 3)
        assert out_fx.dtype == np.uint8
        assert not np.array_equal(out_fx, out_idle)
