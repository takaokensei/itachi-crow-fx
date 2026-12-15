"""Non-blocking procedural NumPy sound engine with optional local .wav overrides."""

from __future__ import annotations

import contextlib
import math
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from itachi_crow_fx.config import AudioConfig, resolve_path

SAMPLE_RATE = 44100
SFX_NAMES = (
    "hold_pulse",
    "vanish_whoosh",
    "wing_flaps",
    "reappear_chime",
    "tsukuyomi_slam",
    "crow_burst_stereo",
)


def _to_stereo(mono: np.ndarray, pan: np.ndarray | float = 0.0) -> np.ndarray:
    """Convert mono float32 samples to stereo with equal-power pan in [-1, 1]."""
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.column_stack((left, right)).astype(np.float32)


def synthesize_hold_pulse(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a ~0.30s ominous sub-bass swell and subtle crimson harmonic."""
    duration = 0.30
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)

    freq = 75.0 + 40.0 * (t / duration)
    phase = 2.0 * math.pi * np.cumsum(freq) / sample_rate
    sub = np.sin(phase) * 0.45
    harmonic = np.sin(2.0 * phase + 0.3) * 0.12 + np.sin(440.0 * 2.0 * math.pi * t) * 0.05

    env = np.maximum(0.0, np.sin(math.pi * (t / duration))) ** 0.7
    mono = (sub + harmonic) * env * 0.7
    return _to_stereo(mono)


def synthesize_vanish_whoosh(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a ~1.25s dark sub-bass drop + filtered wind burst."""
    duration = 1.25
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(101)

    # Pitch-dropping sub impact (140 Hz -> 36 Hz)
    freq = 36.0 + 104.0 * np.exp(-t * 6.5)
    phase = 2.0 * math.pi * np.cumsum(freq) / sample_rate
    sub_drop = np.sin(phase) * np.exp(-t * 3.8) * 0.55

    # Low-passed dark wind noise via moving average smoothing
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    kernel = np.hanning(33).astype(np.float32)
    kernel /= np.sum(kernel)
    dark_wind = np.convolve(white, kernel, mode="same")
    # Rapid wing-rush flutter modulation
    flutter = 0.65 + 0.35 * np.sin(2.0 * math.pi * 11.5 * t)
    wind_env = (1.0 - np.exp(-t * 28.0)) * np.exp(-t * 2.4)
    wind = dark_wind * wind_env * flutter * 0.85

    pan = 0.35 * np.sin(2.0 * math.pi * 1.6 * t)
    return np.clip(_to_stereo(sub_drop + wind, pan=pan), -1.0, 1.0)


def synthesize_wing_flaps(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize ~1.40s layered stereo-panned flock wingbeat pulses."""
    duration = 1.40
    n = int(sample_rate * duration)
    stereo = np.zeros((n, 2), dtype=np.float32)
    rng = np.random.default_rng(202)

    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    kernel = np.hanning(25).astype(np.float32)
    kernel /= np.sum(kernel)
    air_burst = np.convolve(white, kernel, mode="same")

    # Schedule 9 staggered flaps across left/right stereo field
    flap_times = np.linspace(0.03, 0.95, 9)
    pans = np.array([-0.65, 0.55, -0.35, 0.75, 0.05, -0.80, 0.40, -0.25, 0.60], dtype=np.float32)
    for idx, t0 in enumerate(flap_times):
        start = int(t0 * sample_rate)
        flap_len = int(0.20 * sample_rate)
        end = min(n, start + flap_len)
        seg_n = end - start
        if seg_n <= 0:
            continue
        u = np.linspace(0.0, 1.0, seg_n, endpoint=False, dtype=np.float32)
        env = (np.maximum(0.0, np.sin(math.pi * u)) ** 1.6) * math.exp(-float(t0) * 0.8)
        thump = np.sin(2.0 * math.pi * (85.0 - 30.0 * u) * (u * 0.20)) * 0.22
        burst = (air_burst[start:end] * 0.75 + thump) * env * 0.55
        stereo[start:end] += _to_stereo(burst, pan=float(pans[idx]))

    return np.tanh(stereo).astype(np.float32)


def synthesize_reappear_chime(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize ~1.10s inward wind vortex resolving into a subtle minor-fifth chime."""
    duration = 1.10
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(303)

    # Reverse-envelope swirling wind
    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    kernel = np.hanning(29).astype(np.float32)
    kernel /= np.sum(kernel)
    wind = np.convolve(white, kernel, mode="same")
    swirl_env = np.maximum(0.0, np.sin(math.pi * np.clip(t / 0.85, 0.0, 1.0))) ** 1.4
    wind_sig = wind * swirl_env * 0.45

    # Subtle dark fifth chime (A4=440 Hz, E5=659.25 Hz) entering around t=0.45s
    chime_t = np.maximum(0.0, t - 0.42)
    chime_gate = (t >= 0.42).astype(np.float32) * (1.0 - np.exp(-chime_t * 45.0))
    chime_decay = np.exp(-chime_t * 4.2)
    tone = (
        (
            np.sin(2.0 * math.pi * 440.0 * t) * 0.24
            + np.sin(2.0 * math.pi * 659.25 * t) * 0.16
            + np.sin(2.0 * math.pi * 220.0 * t) * 0.14
        )
        * chime_gate
        * chime_decay
    )

    pan = 0.45 * np.cos(2.0 * math.pi * 2.2 * t) * np.exp(-t * 1.5)
    return np.clip(_to_stereo(wind_sig + tone, pan=pan), -1.0, 1.0)


def synthesize_tsukuyomi_slam(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a ~0.70s heavy sub-bass Genjutsu slam with crisp metallic transient."""
    duration = 0.70
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(404)

    # Heavy pitch drop 95 Hz -> 28 Hz
    freq = 28.0 + 67.0 * np.exp(-t * 16.0)
    phase = 2.0 * math.pi * np.cumsum(freq) / sample_rate
    sub = np.sin(phase) * np.exp(-t * 4.2) * 0.92

    # Crisp Genjutsu metallic snap + punchy mid thump
    metal = (
        np.sin(2.0 * math.pi * 1180.0 * t) * 0.25 + np.sin(2.0 * math.pi * 1860.0 * t) * 0.18
    ) * np.exp(-t * 28.0)
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32) * np.exp(-t * 36.0) * 0.40
    mono = np.tanh((sub + metal + noise) * 1.35).astype(np.float32)
    return np.clip(_to_stereo(mono, pan=0.0), -1.0, 1.0)


def synthesize_crow_burst_stereo(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize ~2.60s lush stereo-panned heavy raven wingbeats sweeping L<->R."""
    duration = 2.60
    n = int(sample_rate * duration)
    stereo = np.zeros((n, 2), dtype=np.float32)
    rng = np.random.default_rng(505)

    white = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    k_body = np.hanning(31).astype(np.float32)
    k_body /= np.sum(k_body)
    low_air = np.convolve(white, k_body, mode="same")

    k_crisp = np.hanning(9).astype(np.float32)
    k_crisp /= np.sum(k_crisp)
    feather_rustle = np.convolve(white, k_crisp, mode="same") - low_air * 0.55

    # 14 staggered heavy raven wingbeats panning across the stereo field
    flap_times = np.linspace(0.02, 2.18, 14)
    pans = np.array(
        [-0.75, 0.60, -0.30, 0.82, -0.65, 0.25, 0.72, -0.85, 0.45, -0.40, 0.68, -0.55, 0.35, -0.20],
        dtype=np.float32,
    )
    for idx, t0 in enumerate(flap_times):
        start = int(t0 * sample_rate)
        flap_len = int(0.26 * sample_rate)
        end = min(n, start + flap_len)
        seg_n = end - start
        if seg_n <= 0:
            continue
        u = np.linspace(0.0, 1.0, seg_n, endpoint=False, dtype=np.float32)
        env = (np.maximum(0.0, np.sin(math.pi * u)) ** 1.35) * math.exp(-float(t0) * 0.32)
        air_thump = np.sin(2.0 * math.pi * (105.0 - 45.0 * u) * (u * 0.26)) * 0.38
        rustle = feather_rustle[start:end] * 0.65 + low_air[start:end] * 0.90
        burst = (rustle + air_thump) * env * 0.72
        stereo[start:end] += _to_stereo(burst, pan=float(pans[idx]))

    return np.clip(np.tanh(stereo * 1.15), -1.0, 1.0).astype(np.float32)


def load_wav_override(path: Path, target_rate: int = SAMPLE_RATE) -> np.ndarray | None:
    """Load a local PCM .wav file as stereo float32 in [-1.0, 1.0], or None on failure."""
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except (OSError, wave.Error):
        return None

    if n_frames <= 0 or channels <= 0:
        return None

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    data = data.reshape(-1, channels)
    stereo = np.repeat(data, 2, axis=1) if channels == 1 else data[:, :2]

    if rate != target_rate and stereo.shape[0] > 1:
        old_idx = np.linspace(0.0, 1.0, stereo.shape[0], dtype=np.float32)
        new_len = max(1, int(round(stereo.shape[0] * (target_rate / rate))))
        new_idx = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        left = np.interp(new_idx, old_idx, stereo[:, 0])
        right = np.interp(new_idx, old_idx, stereo[:, 1])
        stereo = np.column_stack((left, right)).astype(np.float32)

    return np.ascontiguousarray(np.clip(stereo, -1.0, 1.0), dtype=np.float32)


@dataclass
class _Playhead:
    samples: np.ndarray
    cursor: int = 0
    gain: float = 1.0


class _AudioMixer:
    """Thread-safe additive stereo mixer shared between main loop and audio callback."""

    def __init__(
        self,
        sfx_bank: dict[str, np.ndarray],
        master_volume: float = 0.65,
        muted: bool = False,
    ) -> None:
        self._bank = sfx_bank
        self._master_volume = float(np.clip(master_volume, 0.0, 1.0))
        self._muted = muted
        self._playheads: list[_Playhead] = []
        self._lock = threading.Lock()

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def toggle_mute(self) -> bool:
        with self._lock:
            self._muted = not self._muted
            return self._muted

    def trigger(self, name: str, gain: float = 1.0) -> bool:
        samples = self._bank.get(name)
        if samples is None or samples.shape[0] == 0:
            return False
        with self._lock:
            if self._muted:
                return False
            self._playheads.append(_Playhead(samples=samples, cursor=0, gain=float(gain)))
        return True

    def mix_into(self, outdata: np.ndarray) -> None:
        """Mix active playheads into pre-allocated callback buffer `outdata` (frames, 2)."""
        outdata.fill(0.0)
        n_frames = outdata.shape[0]
        if n_frames <= 0:
            return

        with self._lock:
            if self._muted or self._master_volume <= 1e-4 or not self._playheads:
                self._playheads.clear()
                return

            remaining: list[_Playhead] = []
            for ph in self._playheads:
                avail = ph.samples.shape[0] - ph.cursor
                if avail <= 0:
                    continue
                take = min(n_frames, avail)
                outdata[:take] += ph.samples[ph.cursor : ph.cursor + take] * (
                    ph.gain * self._master_volume
                )
                ph.cursor += take
                if ph.cursor < ph.samples.shape[0]:
                    remaining.append(ph)
            self._playheads = remaining

        np.tanh(outdata, out=outdata)


def _default_stream_factory(
    samplerate: int,
    channels: int,
    callback: Callable[..., None],
) -> Any:
    import sounddevice as sd

    stream = sd.OutputStream(
        samplerate=samplerate,
        channels=channels,
        dtype="float32",
        callback=callback,
    )
    stream.start()
    return stream


class AudioEngine:
    """Non-blocking procedural audio engine with optional .wav overrides."""

    def __init__(
        self,
        config: AudioConfig,
        *,
        base_dir: Path | None = None,
        stream_factory: Callable[[int, int, Callable[..., None]], Any] | None = None,
    ) -> None:
        self._config = config
        self._stream_factory = stream_factory or _default_stream_factory
        self._stream: Any | None = None
        self._status_message = "Audio disabled in config.toml."

        sfx_dir = resolve_path(config.custom_sfx_dir, base_dir)
        synthesizers: dict[str, Callable[[int], np.ndarray]] = {
            "hold_pulse": synthesize_hold_pulse,
            "vanish_whoosh": synthesize_vanish_whoosh,
            "wing_flaps": synthesize_wing_flaps,
            "reappear_chime": synthesize_reappear_chime,
            "tsukuyomi_slam": synthesize_tsukuyomi_slam,
            "crow_burst_stereo": synthesize_crow_burst_stereo,
        }
        bank: dict[str, np.ndarray] = {}
        for name, synth_fn in synthesizers.items():
            override = load_wav_override(sfx_dir / f"{name}.wav", target_rate=SAMPLE_RATE)
            if override is not None:
                peak = float(np.max(np.abs(override)))
                if 1e-3 < peak < 0.72:
                    override = np.clip(override * (0.88 / peak), -1.0, 1.0).astype(np.float32)
                bank[name] = override
            else:
                bank[name] = synth_fn(SAMPLE_RATE)

        self._mixer = _AudioMixer(
            bank,
            master_volume=config.master_volume,
            muted=not config.enabled,
        )

    @property
    def is_active(self) -> bool:
        return self._stream is not None

    @property
    def is_muted(self) -> bool:
        return self._mixer.muted

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def mixer(self) -> _AudioMixer:
        return self._mixer

    def start(self) -> bool:
        """Open the non-blocking audio output stream; degrade gracefully on error."""
        if not self._config.enabled:
            self._status_message = "Audio disabled in config.toml."
            return False
        if self._stream is not None:
            return True

        def _callback(
            outdata: np.ndarray,
            frames: int,
            _time_info: object,
            _status: object,
        ) -> None:
            del frames
            self._mixer.mix_into(outdata)

        try:
            self._stream = self._stream_factory(SAMPLE_RATE, 2, _callback)
            self._status_message = "Procedural audio active."
            return True
        except Exception as exc:
            self._stream = None
            self._status_message = f"Audio output unavailable ({exc}); continuing muted."
            return False

    def play(self, name: str, gain: float = 1.0) -> bool:
        """Queue a non-blocking SFX cue by name."""
        if self._stream is None or self._mixer.muted:
            return False
        return self._mixer.trigger(name, gain=gain)

    def set_muted(self, muted: bool) -> None:
        self._mixer.set_muted(muted)

    def toggle_mute(self) -> bool:
        return self._mixer.toggle_mute()

    def close(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
            with contextlib.suppress(Exception):
                self._stream.close()
            self._stream = None

    def __enter__(self) -> AudioEngine:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
