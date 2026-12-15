"""720p peak-swarm pipeline benchmark for itachi-crow-fx.

Measures per-stage frame times (mask refinement, gesture detection, timeline +
3-layer swarm physics, 4-pass ModernGL GPU rendering + RGB readback, and HUD
preview composition) at 1280x720 during active vanish peak.

Run:
    uv run python scripts/benchmark.py
"""

from __future__ import annotations

import argparse
import platform
import sys
import time

import numpy as np

from itachi_crow_fx.config import load_config
from itachi_crow_fx.gesture import HandSealDetector
from itachi_crow_fx.hud import HudState, compose_preview_frame
from itachi_crow_fx.perception import MaskRefiner
from itachi_crow_fx.renderer import ModernGLRenderer, RenderParams
from itachi_crow_fx.swarm import CrowSwarmSimulation
from itachi_crow_fx.timeline import EffectTimeline


def _make_synthetic_hands() -> list[list[dict[str, float]]]:
    hands: list[list[dict[str, float]]] = []
    for wx in (0.48, 0.52):
        wy = 0.62
        lms: list[dict[str, float]] = []
        for idx in range(21):
            finger = (idx - 1) // 4 if idx > 0 else 0
            joint = ((idx - 1) % 4) + 1 if idx > 0 else 0
            dx = (finger - 2) * 0.0132 if idx > 0 else 0.0
            dy = -joint * 0.027 if idx > 0 else 0.0
            lms.append({"x": wx + dx, "y": wy + dy, "z": 0.0})
        hands.append(lms)
    return hands


def run_benchmark(frames: int = 120, warmup: int = 15) -> int:
    cfg = load_config()
    w, h = cfg.camera.width, cfg.camera.height

    cam_rgb = np.full((h, w, 3), 42, dtype=np.uint8)
    cam_rgb[120:680, 440:840] = (140, 120, 110)
    bg_rgb = np.full((h, w, 3), 65, dtype=np.uint8)

    yy, xx = np.ogrid[:h, :w]
    dist_sq = ((xx - w * 0.5) / (w * 0.16)) ** 2 + ((yy - h * 0.62) / (h * 0.36)) ** 2
    raw_mask = np.clip(1.0 - (dist_sq - 0.85) / 0.25, 0.0, 1.0).astype(np.float32)
    hands = _make_synthetic_hands()

    refiner = MaskRefiner(cfg.perception)
    gesture = HandSealDetector(cfg.gesture)
    timeline = EffectTimeline(cfg.timeline, vignette_strength=cfg.rendering.vignette_strength)
    swarm = CrowSwarmSimulation(cfg.swarm, aspect=w / h, seed=42)

    stages = ("mask_refine", "gesture", "sim", "render_readback", "hud", "total")
    samples: dict[str, list[float]] = {k: [] for k in stages}

    with ModernGLRenderer(w, h, cfg.rendering, cfg.swarm) as renderer:
        gl_info = renderer.gl_info

        # Warmup GPU shaders, FBOs, and NumPy caches
        timeline.trigger_vanish()
        for i in range(warmup):
            dt = 1.0 / 30.0
            mask = refiner.refine(raw_mask)
            gesture.update(hands, dt)
            snap = timeline.update(dt)
            swarm.update(dt, snap, mask)
            sb, sn = swarm.get_smoke_instances()
            cb, cn = swarm.get_crow_instances()
            fb, fn = swarm.get_feather_instances()
            clean = renderer.render(
                cam_rgb,
                RenderParams(
                    dissolve=0.45,
                    time_s=i * dt,
                    left_iris_xy=(0.46, 0.32),
                    right_iris_xy=(0.54, 0.32),
                    iris_intensity=0.8,
                    impact_pulse=0.2,
                    chromatic_aberration=0.005,
                    vignette=0.35,
                    use_erosion_mask=swarm.use_erosion_mask,
                    shadow_strength=snap.shadow_strength,
                ),
                bg_rgb=bg_rgb,
                person_mask=mask,
                erosion_mask=swarm.get_erosion_mask(),
                smoke_instances=sb,
                smoke_count=sn,
                crow_instances=cb,
                crow_count=cn,
                feather_instances=fb,
                feather_count=fn,
            )
            compose_preview_frame(clean, HudState(fps=60.0), person_mask=mask, hands=hands)

        # Re-trigger vanish so measured frames stay inside active 3-layer swarm peak
        timeline.reset()
        timeline.trigger_vanish()
        dt = 1.0 / 60.0  # 60 Hz step keeps peak alive across 120 frames (2.0s)

        for i in range(frames):
            t0 = time.perf_counter()

            t_m0 = time.perf_counter()
            mask = refiner.refine(raw_mask)
            t_m1 = time.perf_counter()

            gesture.update(hands, dt)
            t_g1 = time.perf_counter()

            snap = timeline.update(dt)
            swarm.update(dt, snap, mask)
            sb, sn = swarm.get_smoke_instances()
            cb, cn = swarm.get_crow_instances()
            fb, fn = swarm.get_feather_instances()
            t_s1 = time.perf_counter()

            clean = renderer.render(
                cam_rgb,
                RenderParams(
                    dissolve=max(0.25, snap.dissolve),
                    time_s=(warmup + i) * dt,
                    left_iris_xy=(0.46, 0.32),
                    right_iris_xy=(0.54, 0.32),
                    iris_intensity=max(0.4, snap.iris_intensity),
                    impact_pulse=snap.impact_pulse,
                    chromatic_aberration=snap.chromatic_aberration,
                    vignette=snap.vignette,
                    use_erosion_mask=swarm.use_erosion_mask,
                    shadow_strength=snap.shadow_strength,
                ),
                bg_rgb=bg_rgb,
                person_mask=mask,
                erosion_mask=swarm.get_erosion_mask(),
                smoke_instances=sb,
                smoke_count=sn,
                crow_instances=cb,
                crow_count=cn,
                feather_instances=fb,
                feather_count=fn,
            )
            t_r1 = time.perf_counter()

            compose_preview_frame(
                clean,
                HudState(fps=60.0, state_label="VANISHING", vcam_active=True),
                person_mask=mask,
                hands=hands,
            )
            t_h1 = time.perf_counter()

            samples["mask_refine"].append((t_m1 - t_m0) * 1000.0)
            samples["gesture"].append((t_g1 - t_m1) * 1000.0)
            samples["sim"].append((t_s1 - t_g1) * 1000.0)
            samples["render_readback"].append((t_r1 - t_s1) * 1000.0)
            samples["hud"].append((t_h1 - t_r1) * 1000.0)
            samples["total"].append((t_h1 - t0) * 1000.0)

    print("=== itachi-crow-fx 720p Peak-Swarm Benchmark ===")
    print(f"OS      : {platform.platform()}")
    print(f"Python  : {sys.version.split()[0]}")
    print(f"CPU     : {platform.processor() or platform.machine()}")
    print(f"OpenGL  : {gl_info.get('GL_RENDERER')} ({gl_info.get('GL_VERSION')})")
    print(f"Frames  : {frames} measured ({warmup} warmup) @ {w}x{h}")
    print(
        f"Pools   : {cfg.swarm.crow_pool_size} crows, "
        f"{cfg.swarm.feather_pool_size} feathers, {cfg.swarm.smoke_pool_size} smoke"
    )
    print("-" * 54)
    print(f"{'Stage':<18} {'Mean (ms)':>10} {'p95 (ms)':>10}")
    print("-" * 54)
    for k in stages:
        arr = np.asarray(samples[k], dtype=np.float64)
        print(f"{k:<18} {np.mean(arr):>10.3f} {np.percentile(arr, 95):>10.3f}")

    mean_total = float(np.mean(samples["total"]))
    fps = 1000.0 / max(1e-6, mean_total)
    print("-" * 54)
    print(f"Achieved Pipeline Throughput: {fps:.1f} FPS (Target >= 30.0 FPS)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 720p peak-swarm pipeline.")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=15)
    args = parser.parse_args()
    return run_benchmark(frames=args.frames, warmup=args.warmup)


if __name__ == "__main__":
    raise SystemExit(main())
