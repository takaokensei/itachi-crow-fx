"""Headless unit tests for VirtualCameraOutput, AudioEngine, and FrameProfiler."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from itachi_crow_fx.app import FrameProfiler
from itachi_crow_fx.audio import (
    SAMPLE_RATE,
    AudioEngine,
    load_wav_override,
    synthesize_crow_burst_stereo,
    synthesize_hold_pulse,
    synthesize_reappear_chime,
    synthesize_tsukuyomi_slam,
    synthesize_vanish_whoosh,
    synthesize_wing_flaps,
)
from itachi_crow_fx.config import AudioConfig, VCamConfig
from itachi_crow_fx.hud import HudState, compose_preview_frame
from itachi_crow_fx.vcam import VirtualCameraOutput


class _FakeVirtualCam:
    def __init__(self, device: str = "OBS Virtual Camera") -> None:
        self.device = device
        self.backend = "obs"
        self.sent_frames: list[np.ndarray] = []
        self.closed = False

    def send(self, frame: np.ndarray) -> None:
        self.sent_frames.append(frame.copy())

    def close(self) -> None:
        self.closed = True


class _FakeAudioStream:
    def __init__(self, callback: Any) -> None:
        self.callback = callback
        self.stopped = False
        self.closed = False

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def test_vcam_disabled_missing_and_driver_error_fallbacks() -> None:
    disabled = VirtualCameraOutput(VCamConfig(enabled=False), 1280, 720)
    st_disabled = disabled.start()
    assert st_disabled.active is False
    assert "disabled" in st_disabled.message.lower()

    def _raise_import(*_: object) -> Any:
        raise ImportError("No module named 'pyvirtualcam'")

    missing = VirtualCameraOutput(VCamConfig(enabled=True), 1280, 720, camera_factory=_raise_import)
    st_missing = missing.start()
    assert st_missing.active is False
    assert "uv sync --extra vcam" in st_missing.message

    def _raise_driver(*_: object) -> Any:
        raise RuntimeError("OBS Virtual Camera not found")

    no_driver = VirtualCameraOutput(
        VCamConfig(enabled=True), 1280, 720, camera_factory=_raise_driver
    )
    st_driver = no_driver.start()
    assert st_driver.active is False
    assert "OBS Studio" in st_driver.message
    assert no_driver.send(np.zeros((720, 1280, 3), dtype=np.uint8)) is False


def test_vcam_clean_split_contract_never_leaks_hud(synthetic_frame_720p: np.ndarray) -> None:
    fake_cam = _FakeVirtualCam()
    clean_rgb = synthetic_frame_720p.copy()
    clean_rgb.flags.writeable = False

    with VirtualCameraOutput(
        VCamConfig(enabled=True, fps=30),
        1280,
        720,
        camera_factory=lambda *_args: fake_cam,
    ) as vcam:
        assert vcam.is_active is True
        assert vcam.send(clean_rgb) is True

    assert fake_cam.closed is True
    assert len(fake_cam.sent_frames) == 1
    assert np.array_equal(fake_cam.sent_frames[0], clean_rgb)

    preview_bgr = compose_preview_frame(
        clean_rgb,
        HudState(
            fps=60.0,
            state_label="INVISIBLE",
            status_hint="INVISIBLE: join hands (or R) to reappear",
            show_hud=True,
            vcam_active=True,
        ),
    )
    # Local preview differs due to HUD overlay, while vcam output matched clean_rgb exactly.
    assert not np.array_equal(preview_bgr[:, :, ::-1], fake_cam.sent_frames[0])


def test_procedural_audio_cues_mixer_and_wav_override(tmp_path: Path) -> None:
    for fn in (
        synthesize_hold_pulse,
        synthesize_vanish_whoosh,
        synthesize_wing_flaps,
        synthesize_reappear_chime,
        synthesize_tsukuyomi_slam,
        synthesize_crow_burst_stereo,
    ):
        buf = fn(SAMPLE_RATE)
        assert buf.ndim == 2 and buf.shape[1] == 2
        assert buf.dtype == np.float32
        assert np.all(np.isfinite(buf))
        assert float(np.max(np.abs(buf))) > 0.05
        assert float(np.max(np.abs(buf))) <= 1.0

    # Write a 16-bit mono WAV override for vanish_whoosh and confirm AudioEngine loads it.
    wav_path = tmp_path / "vanish_whoosh.wav"
    mono_i16 = (np.ones(2048, dtype=np.float32) * 0.5 * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(mono_i16.tobytes())

    loaded = load_wav_override(wav_path)
    assert loaded is not None
    assert loaded.shape == (2048, 2)
    assert loaded[100, 0] == pytest.approx(0.5, abs=1e-3)

    cfg = AudioConfig(enabled=True, master_volume=0.8, custom_sfx_dir=str(tmp_path))
    stream_holder: list[_FakeAudioStream] = []

    def _stream_factory(_sr: int, _ch: int, cb: Any) -> _FakeAudioStream:
        st = _FakeAudioStream(cb)
        stream_holder.append(st)
        return st

    with AudioEngine(cfg, stream_factory=_stream_factory) as audio:
        assert audio.is_active is True
        assert audio.is_muted is False
        assert audio.play("tsukuyomi_slam") is True
        assert audio.play("vanish_whoosh") is True
        assert audio.play("wing_flaps") is True
        assert audio.play("crow_burst_stereo") is True

        out = np.zeros((512, 2), dtype=np.float32)
        stream_holder[0].callback(out, 512, None, None)
        assert float(np.max(np.abs(out))) > 0.1

        assert audio.toggle_mute() is True
        assert audio.play("reappear_chime") is False
        out_muted = np.ones((256, 2), dtype=np.float32)
        stream_holder[0].callback(out_muted, 256, None, None)
        assert np.allclose(out_muted, 0.0)

    assert stream_holder[0].closed is True


def test_audio_engine_handles_missing_audio_device_gracefully() -> None:
    def _fail_stream(*_: object) -> Any:
        raise RuntimeError("No default output device")

    audio = AudioEngine(AudioConfig(enabled=True), stream_factory=_fail_stream)
    assert audio.start() is False
    assert audio.is_active is False
    assert "unavailable" in audio.status_message.lower()


def test_frame_profiler_rolling_averages() -> None:
    profiler = FrameProfiler(window_size=4)
    profiler.record(
        perception_ms=4.0, simulation_ms=1.0, render_ms=5.0, vcam_ms=0.5, hud_ms=1.5, total_ms=12.0
    )
    profiler.record(
        perception_ms=6.0, simulation_ms=1.0, render_ms=7.0, vcam_ms=0.5, hud_ms=1.5, total_ms=16.0
    )
    avgs = profiler.averages_ms()
    assert avgs["perception"] == pytest.approx(5.0)
    assert avgs["render"] == pytest.approx(6.0)
    assert avgs["total"] == pytest.approx(14.0)
