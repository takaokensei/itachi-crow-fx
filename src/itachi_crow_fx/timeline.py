"""Pure time-driven VFX choreography state machine and nonlinear easing curves.

Zero OpenGL, webcam, audio, or OS GUI dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from itachi_crow_fx.config import TimelineConfig


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def ease_out_cubic(t: float) -> float:
    """Fast explosive start with smooth deceleration."""
    u = 1.0 - _clamp01(t)
    return 1.0 - u * u * u


def ease_in_cubic(t: float) -> float:
    """Gentle anticipation start accelerating toward completion."""
    u = _clamp01(t)
    return u * u * u


def ease_in_out_cubic(t: float) -> float:
    """Smooth S-curve transition for rematerialization and fades."""
    u = _clamp01(t)
    if u < 0.5:
        return 4.0 * u * u * u
    v = -2.0 * u + 2.0
    return 1.0 - (v * v * v) * 0.5


def ease_out_expo(t: float) -> float:
    """Snap-like exponential ease-out for impact flashes and bursts."""
    u = _clamp01(t)
    return 1.0 if u >= 1.0 else 1.0 - pow(2.0, -10.0 * u)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Hermite smooth interpolation between edge0 and edge1."""
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    u = _clamp01((x - edge0) / (edge1 - edge0))
    return u * u * (3.0 - 2.0 * u)


class EffectPhase(Enum):
    """High-level VFX choreography states."""

    VISIBLE = "visible"
    HOLDING = "holding"
    VANISHING = "vanishing"
    INVISIBLE = "invisible"
    REAPPEARING = "reappearing"


@dataclass(frozen=True, slots=True)
class TimelineSnapshot:
    """Per-frame choreography parameters consumed by swarm.py and renderer.py."""

    phase: EffectPhase
    phase_elapsed_s: float
    phase_progress: float
    dissolve: float
    iris_intensity: float
    impact_pulse: float
    chromatic_aberration: float
    vignette: float
    spawn_vanish_burst: bool
    spawn_reappear_vortex: bool
    vortex_strength: float
    smoke_burst_active: bool
    shadow_strength: float = 0.0
    camera_shake: float = 0.0
    aura_intensity: float = 0.0
    camera_zoom: float = 0.0


class EffectTimeline:
    """Time-driven VFX choreography controller honoring reduced_motion accessibility."""

    def __init__(self, config: TimelineConfig, vignette_strength: float = 0.35) -> None:
        self._config = config
        self._vignette_strength = max(0.0, float(vignette_strength))
        self._phase = EffectPhase.VISIBLE
        self._base_invisible = False
        self._phase_elapsed_s = 0.0
        self._hold_progress = 0.0
        self._pending_vanish_burst = False
        self._pending_reappear_vortex = False

    @property
    def phase(self) -> EffectPhase:
        return self._phase

    @property
    def is_invisible_base(self) -> bool:
        return self._base_invisible

    def reset(self) -> None:
        """Reset choreography back to resting VISIBLE state."""
        self._phase = EffectPhase.VISIBLE
        self._base_invisible = False
        self._phase_elapsed_s = 0.0
        self._hold_progress = 0.0
        self._pending_vanish_burst = False
        self._pending_reappear_vortex = False

    def set_holding(self, hold_progress: float | None) -> None:
        """Update anticipation HOLDING state when resting in VISIBLE or INVISIBLE."""
        if self._phase in (EffectPhase.VANISHING, EffectPhase.REAPPEARING):
            return

        if hold_progress is None or hold_progress <= 0.0:
            if self._phase == EffectPhase.HOLDING:
                self._phase = EffectPhase.INVISIBLE if self._base_invisible else EffectPhase.VISIBLE
                self._phase_elapsed_s = 0.0
                self._hold_progress = 0.0
            return

        if self._phase != EffectPhase.HOLDING:
            self._base_invisible = self._phase == EffectPhase.INVISIBLE
            self._phase = EffectPhase.HOLDING
            self._phase_elapsed_s = 0.0
        self._hold_progress = _clamp01(float(hold_progress))

    def trigger_vanish(self) -> bool:
        """Start the VANISHING choreography if currently visible/holding."""
        if self._phase in (EffectPhase.VANISHING, EffectPhase.INVISIBLE):
            return False
        self._phase = EffectPhase.VANISHING
        self._base_invisible = False
        self._phase_elapsed_s = 0.0
        self._hold_progress = 0.0
        self._pending_vanish_burst = True
        self._pending_reappear_vortex = False
        return True

    def trigger_reappear(self) -> bool:
        """Start the REAPPEARING vortex choreography if invisible/holding."""
        if self._phase in (EffectPhase.REAPPEARING, EffectPhase.VISIBLE):
            return False
        self._phase = EffectPhase.REAPPEARING
        self._base_invisible = True
        self._phase_elapsed_s = 0.0
        self._hold_progress = 0.0
        self._pending_reappear_vortex = True
        self._pending_vanish_burst = False
        return True

    def trigger_toggle(self) -> bool:
        """Trigger vanish when visible, or reappear when invisible."""
        if self._phase == EffectPhase.HOLDING:
            if self._base_invisible:
                return self.trigger_reappear()
            return self.trigger_vanish()
        if self._phase == EffectPhase.INVISIBLE:
            return self.trigger_reappear()
        if self._phase == EffectPhase.VISIBLE:
            return self.trigger_vanish()
        return False

    def update(self, dt: float) -> TimelineSnapshot:
        """Advance choreography by `dt` seconds and return render/swarm parameters."""
        dt_safe = max(0.0, float(dt))
        spawn_vanish = self._pending_vanish_burst
        spawn_reappear = self._pending_reappear_vortex
        self._pending_vanish_burst = False
        self._pending_reappear_vortex = False

        if self._phase == EffectPhase.VISIBLE:
            return TimelineSnapshot(
                phase=EffectPhase.VISIBLE,
                phase_elapsed_s=0.0,
                phase_progress=0.0,
                dissolve=0.0,
                iris_intensity=0.0,
                impact_pulse=0.0,
                chromatic_aberration=0.0,
                vignette=0.0,
                spawn_vanish_burst=False,
                spawn_reappear_vortex=False,
                vortex_strength=0.0,
                smoke_burst_active=False,
                shadow_strength=0.0,
            )

        if self._phase == EffectPhase.INVISIBLE:
            return TimelineSnapshot(
                phase=EffectPhase.INVISIBLE,
                phase_elapsed_s=0.0,
                phase_progress=1.0,
                dissolve=1.0,
                iris_intensity=0.0,
                impact_pulse=0.0,
                chromatic_aberration=0.0,
                vignette=0.0,
                spawn_vanish_burst=False,
                spawn_reappear_vortex=False,
                vortex_strength=0.0,
                smoke_burst_active=False,
                shadow_strength=0.0,
            )

        self._phase_elapsed_s += dt_safe

        if self._phase == EffectPhase.HOLDING:
            eased = ease_out_cubic(self._hold_progress)
            zoom = 0.0 if self._config.reduced_motion else 0.032 * eased
            return TimelineSnapshot(
                phase=EffectPhase.HOLDING,
                phase_elapsed_s=self._phase_elapsed_s,
                phase_progress=self._hold_progress,
                dissolve=1.0 if self._base_invisible else 0.0,
                iris_intensity=0.0 if self._base_invisible else eased,
                impact_pulse=0.0,
                chromatic_aberration=0.0,
                vignette=self._vignette_strength * 1.15 * eased,
                spawn_vanish_burst=False,
                spawn_reappear_vortex=False,
                vortex_strength=0.0,
                smoke_burst_active=False,
                shadow_strength=0.0,
                aura_intensity=0.85 * eased,
                camera_zoom=zoom,
            )

        if self._phase == EffectPhase.VANISHING:
            total = self._config.vanish_total_s
            t = self._phase_elapsed_s
            if t >= total:
                self._phase = EffectPhase.INVISIBLE
                self._base_invisible = True
                self._phase_elapsed_s = 0.0
                return TimelineSnapshot(
                    phase=EffectPhase.INVISIBLE,
                    phase_elapsed_s=0.0,
                    phase_progress=1.0,
                    dissolve=1.0,
                    iris_intensity=0.0,
                    impact_pulse=0.0,
                    chromatic_aberration=0.0,
                    vignette=0.0,
                    spawn_vanish_burst=spawn_vanish,
                    spawn_reappear_vortex=False,
                    vortex_strength=0.0,
                    smoke_burst_active=False,
                    shadow_strength=0.0,
                )

            pulse_dur = self._config.impact_pulse_duration_s
            impact = 0.0
            ca = 0.0
            shake = 0.0
            zoom = 0.0
            if not self._config.reduced_motion:
                if pulse_dur > 0.0 and t < pulse_dur:
                    p = t / pulse_dur
                    if p < 0.16:
                        env = ease_out_expo(p / 0.16)
                    elif p < 0.72:
                        env = 1.0 - 0.10 * ((p - 0.16) / 0.56)
                    else:
                        env = max(0.0, 0.90 * (1.0 - ease_in_cubic((p - 0.72) / 0.28)))
                    impact = env
                    ca = 0.018 * env
                if t < 0.50:
                    shake = ease_out_expo(min(1.0, t / 0.06)) * pow(2.718281828, -t * 7.5)
                if t < 0.50:
                    zoom = 0.032 + 0.006 * ease_out_cubic(t / 0.50)
                elif t < 2.20:
                    zoom = 0.038 * (1.0 - smoothstep(0.50, 2.20, t))

            # Crisp Tsukuyomi beat + dramatic suspense pause (~0.35s) before pioneer crows peel off.
            dissolve_start = min(
                pulse_dur + 0.35, max(0.0, total - self._config.dissolve_duration_s)
            )
            dissolve = ease_out_cubic(
                (t - dissolve_start) / max(1e-6, self._config.dissolve_duration_s)
            )
            iris_fade = 1.0 if t < 0.85 else max(0.0, 1.0 - smoothstep(0.85, 1.45, t))
            if t < 0.65:
                aura = 0.95
            elif t < 3.20:
                aura = 0.95 - 0.75 * smoothstep(0.65, 3.20, t)
            else:
                aura = 0.20 * (1.0 - smoothstep(3.20, total, t))
            vignette = self._vignette_strength * 1.25 * (1.0 - smoothstep(0.90, total, t))
            smoke_end = min(total, dissolve_start + self._config.dissolve_duration_s + 0.45)
            smoke_active = (dissolve_start - 0.06) <= t <= smoke_end

            return TimelineSnapshot(
                phase=EffectPhase.VANISHING,
                phase_elapsed_s=t,
                phase_progress=_clamp01(t / total),
                dissolve=dissolve,
                iris_intensity=iris_fade,
                impact_pulse=impact,
                chromatic_aberration=ca,
                vignette=vignette,
                spawn_vanish_burst=spawn_vanish,
                spawn_reappear_vortex=False,
                vortex_strength=0.0,
                smoke_burst_active=smoke_active,
                shadow_strength=0.0,
                camera_shake=shake,
                aura_intensity=aura,
                camera_zoom=zoom,
            )

        # EffectPhase.REAPPEARING
        total = self._config.reappear_total_s
        t = self._phase_elapsed_s
        if t >= total:
            self._phase = EffectPhase.VISIBLE
            self._base_invisible = False
            self._phase_elapsed_s = 0.0
            return TimelineSnapshot(
                phase=EffectPhase.VISIBLE,
                phase_elapsed_s=0.0,
                phase_progress=1.0,
                dissolve=0.0,
                iris_intensity=0.0,
                impact_pulse=0.0,
                chromatic_aberration=0.0,
                vignette=0.0,
                spawn_vanish_burst=False,
                spawn_reappear_vortex=spawn_reappear,
                vortex_strength=0.0,
                smoke_burst_active=False,
                shadow_strength=0.0,
            )

        remat_start = self._config.reappear_remat_start_s
        remat_end = self._config.reappear_remat_end_s
        remat_t = (t - remat_start) / max(1e-6, remat_end - remat_start)
        dissolve = 1.0 - ease_in_out_cubic(remat_t)

        vortex_end = self._config.reappear_vortex_end_s
        vortex_strength = max(0.0, 1.0 - ease_in_cubic(t / vortex_end)) if t < vortex_end else 0.0

        # Very faint atmospheric shadow on the wall only right as crows converge.
        shadow_rise = smoothstep(0.60, 1.75, t)
        shadow_fall = 1.0 - smoothstep(remat_start, remat_end, t)
        shadow_strength = 0.07 * shadow_rise * shadow_fall

        # Red Sharingan glow rises as face emerges from head crows, then fades smoothly to 0.
        afterglow_start = max(remat_end - 0.55, total * 0.62)
        afterglow_peak = afterglow_start + 0.35 * max(0.05, total - afterglow_start)
        if t < afterglow_start:
            iris_afterglow = 0.0
        elif t < afterglow_peak:
            iris_afterglow = ease_out_cubic(
                (t - afterglow_start) / max(1e-6, afterglow_peak - afterglow_start)
            )
        else:
            iris_afterglow = max(
                0.0,
                1.0 - ease_in_cubic((t - afterglow_peak) / max(1e-6, total - afterglow_peak)),
            )

        aura = 0.72 * smoothstep(0.20, 1.65, t) * (1.0 - smoothstep(remat_end, total, t))
        zoom = (
            0.0
            if self._config.reduced_motion
            else 0.024 * smoothstep(0.50, 2.20, t) * (1.0 - smoothstep(remat_end, total, t))
        )
        vig_rise = smoothstep(0.55, 1.75, t)
        vig_fall = 1.0 - smoothstep(remat_end, total, t)
        vignette = self._vignette_strength * 0.95 * vig_rise * vig_fall
        smoke_active = (remat_start - 0.45) <= t <= (remat_end + 0.25)

        return TimelineSnapshot(
            phase=EffectPhase.REAPPEARING,
            phase_elapsed_s=t,
            phase_progress=_clamp01(t / total),
            dissolve=dissolve,
            iris_intensity=iris_afterglow,
            impact_pulse=0.0,
            chromatic_aberration=0.0,
            vignette=vignette,
            spawn_vanish_burst=False,
            spawn_reappear_vortex=spawn_reappear,
            vortex_strength=vortex_strength,
            smoke_burst_active=smoke_active,
            shadow_strength=shadow_strength,
            aura_intensity=aura,
            camera_zoom=zoom,
        )
