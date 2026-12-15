"""Main orchestrator loop, FPS/stage profiling, VFX choreography, and outputs."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np

from itachi_crow_fx.audio import AudioEngine
from itachi_crow_fx.capture import (
    BackgroundCapturePhase,
    BackgroundPlateManager,
    WebcamCapture,
)
from itachi_crow_fx.config import AppConfig
from itachi_crow_fx.gesture import GestureState, HandSealDetector
from itachi_crow_fx.hud import HudState, PreviewWindow, compose_preview_frame
from itachi_crow_fx.perception import (
    PerceptionEngine,
    should_run_face_iris,
    verify_model_files,
)
from itachi_crow_fx.plates import BlenderPlateLibrary, PlateFrame, estimate_room_grade
from itachi_crow_fx.renderer import ModernGLRenderer, RenderParams
from itachi_crow_fx.swarm import CrowSwarmSimulation
from itachi_crow_fx.timeline import EffectPhase, EffectTimeline
from itachi_crow_fx.vcam import VirtualCameraOutput


class FpsCounter:
    """Rolling-window FPS estimator with zero per-frame allocations."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def tick(self, now_s: float | None = None) -> float:
        """Record a processed frame timestamp and return current FPS."""
        ts = time.monotonic() if now_s is None else now_s
        self._timestamps.append(ts)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 1e-6:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


class FrameProfiler:
    """Lightweight rolling-average stage profiler in milliseconds."""

    STAGES = ("perception", "simulation", "render", "vcam", "hud", "total")

    def __init__(self, window_size: int = 60) -> None:
        self._buffers: dict[str, deque[float]] = {
            stage: deque(maxlen=window_size) for stage in self.STAGES
        }

    def record(
        self,
        *,
        perception_ms: float = 0.0,
        simulation_ms: float = 0.0,
        render_ms: float = 0.0,
        vcam_ms: float = 0.0,
        hud_ms: float = 0.0,
        total_ms: float = 0.0,
    ) -> None:
        self._buffers["perception"].append(perception_ms)
        self._buffers["simulation"].append(simulation_ms)
        self._buffers["render"].append(render_ms)
        self._buffers["vcam"].append(vcam_ms)
        self._buffers["hud"].append(hud_ms)
        self._buffers["total"].append(total_ms)

    def averages_ms(self) -> dict[str, float]:
        return {
            stage: (sum(buf) / len(buf) if buf else 0.0) for stage, buf in self._buffers.items()
        }


def _status_hint_for_phase(phase: EffectPhase) -> str:
    if phase == EffectPhase.INVISIBLE:
        return (
            "INVISIBLE: join hands (or R) to reappear | "
            "B: BG | M: Mono | A: Audio | H: HUD | Q: Quit"
        )
    if phase in (EffectPhase.VANISHING, EffectPhase.REAPPEARING):
        return "VFX active | M: Mono | A: Audio | D: Mask Debug | H: HUD | Q: Quit"
    return "READY: join hands at chest (or V) to vanish | B: BG | M: Mono | A: Audio | H: HUD | Q: Quit"


class ItachiCrowApp:
    """Real-time webcam perception, gesture, GPU VFX, virtual cam, audio, and HUD loop."""

    def __init__(self, config: AppConfig, config_dir: Path | None = None) -> None:
        self._config = config
        self._config_dir = config_dir

    def run(self) -> int:
        """Run the real-time VFX pipeline until quit is requested."""
        verify_model_files(self._config.perception, base_dir=self._config_dir)

        width = self._config.camera.width
        height = self._config.camera.height

        bg_manager = BackgroundPlateManager(
            self._config.background,
            base_dir=self._config_dir,
        )
        bg_manager.load_if_compatible(width, height)

        show_hud = self._config.preview.show_hud
        debug_mask = self._config.preview.debug_mask_overlay
        monochrome_mode = self._config.rendering.monochrome_mode

        fps_counter = FpsCounter(window_size=30)
        profiler = FrameProfiler(window_size=60)
        gesture = HandSealDetector(self._config.gesture)
        timeline = EffectTimeline(
            self._config.timeline,
            vignette_strength=self._config.rendering.vignette_strength,
        )
        swarm = CrowSwarmSimulation(
            self._config.swarm,
            aspect=width / max(1, height),
        )

        banner_message: str | None = None
        banner_until_s = 0.0
        last_frame_idx = -1
        prev_hands: list[list[dict[str, float]]] = []
        prev_phase = EffectPhase.VISIBLE
        fallback_plate: np.ndarray | None = None
        room_black_floor = (0.02, 0.02, 0.025)
        room_color_tint = (1.0, 1.0, 1.0)
        vanish_pioneer_sfx_played = False
        vanish_flock_sfx_played = False
        reappear_swoop1_sfx_played = False
        reappear_swoop2_sfx_played = False
        start_s = time.monotonic()
        prev_tick_s = start_s

        webcam = WebcamCapture(self._config.camera)
        perception = PerceptionEngine(self._config.perception, base_dir=self._config_dir)
        renderer = ModernGLRenderer(
            width,
            height,
            self._config.rendering,
            self._config.swarm,
            base_dir=self._config_dir,
        )
        vcam = VirtualCameraOutput(self._config.vcam, width, height)
        audio = AudioEngine(self._config.audio, base_dir=self._config_dir)
        plates = (
            BlenderPlateLibrary(
                self._config.rendering.blender_plates_dir,
                base_dir=self._config_dir,
            )
            if self._config.rendering.use_blender_plates
            else None
        )
        window: PreviewWindow | None = None

        try:
            webcam.start()
            vcam_status = vcam.start()
            if self._config.vcam.enabled and not vcam_status.active:
                banner_message = vcam_status.message
                banner_until_s = time.monotonic() + 5.0
            audio.start()
            window = PreviewWindow(self._config.preview.window_title, width, height)

            while not window.is_closed():
                frame = webcam.read_latest()
                now_s = time.monotonic()

                if frame is None or frame.frame_index == last_frame_idx:
                    time.sleep(0.002)
                    key = window.poll_key()
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    continue

                frame_t0 = time.perf_counter()
                dt = min(0.1, max(1e-4, now_s - prev_tick_s))
                prev_tick_s = now_s
                last_frame_idx = frame.frame_index

                bg_status = bg_manager.update(frame.rgb, now_s=now_s)
                if bg_status.just_completed:
                    banner_message = bg_status.error or "Background plate captured & saved"
                    banner_until_s = now_s + 2.5
                    if bg_manager.has_plate:
                        fallback_plate = None

                t_perc0 = time.perf_counter()
                detect_face = timeline.phase in (
                    EffectPhase.HOLDING,
                    EffectPhase.VANISHING,
                    EffectPhase.REAPPEARING,
                ) or should_run_face_iris(
                    prev_hands,
                    self._config.gesture.chest_y_min,
                    self._config.gesture.chest_y_max,
                    force=debug_mask,
                )
                timestamp_ms = int(frame.timestamp_s * 1000.0)
                perception_result = perception.process(
                    frame.rgb,
                    timestamp_ms=timestamp_ms,
                    detect_face=detect_face,
                )
                prev_hands = perception_result.hands
                t_perc_ms = (time.perf_counter() - t_perc0) * 1000.0

                t_sim0 = time.perf_counter()
                gesture_snap = gesture.update(perception_result.hands, dt)
                if gesture_snap.triggered:
                    timeline.trigger_toggle()
                elif gesture_snap.state == GestureState.HOLDING:
                    timeline.set_holding(gesture_snap.hold_progress)
                else:
                    timeline.set_holding(None)

                key = window.poll_key()
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("v"), ord("V")):
                    if timeline.trigger_vanish():
                        gesture.force_cooldown()
                elif key in (ord("r"), ord("R")):
                    if timeline.trigger_reappear():
                        gesture.force_cooldown()
                elif key in (ord("b"), ord("B")):
                    bg_manager.start_capture(now_s=now_s)
                elif key in (ord("m"), ord("M")):
                    monochrome_mode = not monochrome_mode
                elif key in (ord("a"), ord("A")):
                    muted = audio.toggle_mute()
                    banner_message = "Audio muted" if muted else "Audio unmuted"
                    banner_until_s = now_s + 1.5
                elif key in (ord("d"), ord("D")):
                    debug_mask = not debug_mask
                elif key in (ord("h"), ord("H")):
                    show_hud = not show_hud

                tl_snap = timeline.update(dt)
                if (
                    tl_snap.phase == EffectPhase.HOLDING
                    and prev_phase == EffectPhase.VISIBLE
                    and not timeline.is_invisible_base
                ):
                    audio.play("hold_pulse", gain=0.75)
                if tl_snap.spawn_vanish_burst:
                    audio.play("tsukuyomi_slam", gain=1.0)
                    audio.play("vanish_whoosh", gain=1.0)
                    vanish_pioneer_sfx_played = False
                    vanish_flock_sfx_played = False
                    if plates is not None and plates.available:
                        plates.begin_vanish(perception_result.person_mask)
                elif tl_snap.spawn_reappear_vortex:
                    audio.play("reappear_chime", gain=0.95)
                    reappear_swoop1_sfx_played = False
                    reappear_swoop2_sfx_played = False
                    if plates is not None and plates.available:
                        plates.begin_reappear(perception_result.person_mask)
                if tl_snap.phase == EffectPhase.VANISHING:
                    if not vanish_pioneer_sfx_played and tl_snap.phase_elapsed_s >= 0.50:
                        audio.play("wing_flaps", gain=1.0)
                        audio.play("crow_burst_stereo", gain=0.90)
                        vanish_pioneer_sfx_played = True
                    if not vanish_flock_sfx_played and tl_snap.phase_elapsed_s >= 1.25:
                        audio.play("crow_burst_stereo", gain=0.95)
                        vanish_flock_sfx_played = True
                elif tl_snap.phase == EffectPhase.REAPPEARING:
                    if not reappear_swoop1_sfx_played and tl_snap.phase_elapsed_s >= 0.85:
                        audio.play("wing_flaps", gain=0.88)
                        audio.play("crow_burst_stereo", gain=0.85)
                        reappear_swoop1_sfx_played = True
                    if not reappear_swoop2_sfx_played and tl_snap.phase_elapsed_s >= 1.75:
                        audio.play("crow_burst_stereo", gain=0.85)
                        reappear_swoop2_sfx_played = True
                prev_phase = tl_snap.phase

                plate_frame: PlateFrame | None = None
                if plates is not None and plates.available:
                    if tl_snap.phase == EffectPhase.VANISHING:
                        plate_frame = plates.sample_vanish(tl_snap.phase_elapsed_s)
                    elif tl_snap.phase == EffectPhase.REAPPEARING:
                        plate_frame = plates.sample_reappear(tl_snap.phase_elapsed_s)

                if plate_frame is None:
                    swarm.update(dt, tl_snap, perception_result.person_mask)
                t_sim_ms = (time.perf_counter() - t_sim0) * 1000.0

                if bg_manager.has_plate:
                    if (
                        tl_snap.phase == EffectPhase.VISIBLE
                        and bg_status.phase == BackgroundCapturePhase.IDLE
                    ):
                        bg_manager.compute_exposure_gain(frame.rgb, perception_result.person_mask)
                    active_bg = bg_manager.get_compensated_plate()
                    bg_gain = 1.0
                else:
                    bg_gain = 1.0
                    if tl_snap.phase == EffectPhase.VISIBLE:
                        fallback_plate = None
                        active_bg = None
                    elif fallback_plate is None:
                        fallback_plate = bg_manager.build_fallback_plate(
                            frame.rgb,
                            perception_result.person_mask,
                        )
                        banner_message = (
                            "No background plate captured — using fallback (press B to calibrate)"
                        )
                        banner_until_s = now_s + 3.5
                        active_bg = fallback_plate
                    else:
                        active_bg = fallback_plate

                if plate_frame is not None:
                    smoke_buf, smoke_n = None, 0
                    crow_buf, crow_n = None, 0
                    feather_buf, feather_n = None, 0
                    active_erosion = plate_frame.erosion_f32
                    use_erosion = True
                else:
                    smoke_buf, smoke_n = swarm.get_smoke_instances()
                    crow_buf, crow_n = swarm.get_crow_instances()
                    feather_buf, feather_n = swarm.get_feather_instances()
                    active_erosion = swarm.get_erosion_mask()
                    use_erosion = swarm.use_erosion_mask

                if tl_snap.phase == EffectPhase.VISIBLE:
                    room_black_floor, room_color_tint = estimate_room_grade(frame.rgb)

                iris = perception_result.iris
                render_params = RenderParams(
                    dissolve=tl_snap.dissolve,
                    bg_gain=bg_gain,
                    time_s=now_s - start_s,
                    left_iris_xy=iris.left_xy if iris else None,
                    right_iris_xy=iris.right_xy if iris else None,
                    iris_intensity=tl_snap.iris_intensity,
                    impact_pulse=tl_snap.impact_pulse,
                    chromatic_aberration=tl_snap.chromatic_aberration,
                    vignette=tl_snap.vignette,
                    monochrome=monochrome_mode,
                    use_erosion_mask=use_erosion,
                    shadow_strength=tl_snap.shadow_strength,
                    left_iris_radius=iris.left_iris_radius if iris else 0.0085,
                    right_iris_radius=iris.right_iris_radius if iris else 0.0085,
                    left_eye_box=iris.left_eye_box if iris else None,
                    right_eye_box=iris.right_eye_box if iris else None,
                    camera_shake=tl_snap.camera_shake,
                    plate_black_floor=room_black_floor,
                    plate_color_tint=room_color_tint,
                    aura_intensity=tl_snap.aura_intensity,
                    camera_zoom=tl_snap.camera_zoom,
                )

                t_ren0 = time.perf_counter()
                clean_rgb = renderer.render(
                    frame.rgb,
                    render_params,
                    bg_rgb=active_bg,
                    person_mask=perception_result.person_mask,
                    erosion_mask=active_erosion,
                    smoke_instances=smoke_buf,
                    smoke_count=smoke_n,
                    crow_instances=crow_buf,
                    crow_count=crow_n,
                    feather_instances=feather_buf,
                    feather_count=feather_n,
                    plate_rgb=plate_frame.rgb_premul if plate_frame is not None else None,
                    plate_alpha=plate_frame.alpha_u8 if plate_frame is not None else None,
                    plate_offset_uv=plate_frame.offset_uv
                    if plate_frame is not None
                    else (0.0, 0.0),
                    plate_scale=plate_frame.scale if plate_frame is not None else 1.0,
                    back_plate_rgb=(
                        plate_frame.back_rgb_premul if plate_frame is not None else None
                    ),
                    back_plate_alpha=(
                        plate_frame.back_alpha_u8 if plate_frame is not None else None
                    ),
                )
                t_ren_ms = (time.perf_counter() - t_ren0) * 1000.0

                # Clean Split Output Contract: send untouched clean_rgb to vcam before HUD overlays.
                t_vcam0 = time.perf_counter()
                vcam.send(clean_rgb)
                t_vcam_ms = (time.perf_counter() - t_vcam0) * 1000.0

                fps = fps_counter.tick(now_s=now_s)
                active_banner = banner_message if now_s < banner_until_s else None

                t_hud0 = time.perf_counter()
                hud_state = HudState(
                    fps=fps,
                    state_label=tl_snap.phase.name,
                    status_hint=_status_hint_for_phase(tl_snap.phase),
                    show_hud=show_hud,
                    show_fps=self._config.preview.show_fps,
                    debug_mask_overlay=debug_mask,
                    has_background_plate=bg_manager.has_plate,
                    bg_countdown_s=(
                        bg_status.countdown_remaining_s
                        if bg_status.phase == BackgroundCapturePhase.COUNTDOWN
                        else None
                    ),
                    bg_capture_progress=(
                        (bg_status.frames_collected, bg_status.frames_required)
                        if bg_status.phase == BackgroundCapturePhase.CAPTURING
                        else None
                    ),
                    banner_message=active_banner,
                    hands_detected=len(perception_result.hands),
                    iris_centers=perception_result.iris,
                    hold_progress=(
                        gesture_snap.hold_progress if tl_snap.phase == EffectPhase.HOLDING else 0.0
                    ),
                    monochrome_mode=monochrome_mode,
                    active_particles=crow_n + feather_n + smoke_n,
                    vcam_active=vcam.is_active,
                    audio_muted=audio.is_muted,
                )

                preview_bgr = compose_preview_frame(
                    clean_rgb,
                    hud_state,
                    person_mask=perception_result.person_mask,
                    hands=perception_result.hands,
                )
                window.show(preview_bgr)
                t_hud_ms = (time.perf_counter() - t_hud0) * 1000.0

                profiler.record(
                    perception_ms=t_perc_ms,
                    simulation_ms=t_sim_ms,
                    render_ms=t_ren_ms,
                    vcam_ms=t_vcam_ms,
                    hud_ms=t_hud_ms,
                    total_ms=(time.perf_counter() - frame_t0) * 1000.0,
                )
        finally:
            if window is not None:
                window.close()
            if plates is not None:
                plates.close()
            vcam.close()
            audio.close()
            renderer.release()
            perception.close()
            webcam.stop()

        return 0
