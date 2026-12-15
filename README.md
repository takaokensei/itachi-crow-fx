# itachi-crow-fx

Real-time GPU-accelerated virtual webcam VFX application for Windows (`takaokensei/itachi-crow-fx`).

Perform a chest-level hand seal (or press `V`) to trigger a red iris glow, a brief crimson impact pulse, and dissolve your silhouette into dark smoke and a 3D swarm of flapping crows and fluttering feathers—revealing the empty room behind you. Repeat the seal (or press `R`) to pull the swarm back in a swirling vortex and rematerialize on camera.

Built for **OBS Virtual Camera** compatibility (Zoom, Microsoft Teams, Discord) with **100% local, offline processing**.

---

## Key Features

- **GPU-First Real-Time Pipeline (`ModernGL` / OpenGL 3.3+):** Offscreen framebuffer rendering with hardware instancing (`75` crows with 7-tap temporal shutter motion blur, `150` feathers, `45` smoke puffs) and zero-slicing collection-split dual-depth Blender 5.3.1 Cycles OptiX plates (`SwarmBack` behind the user silhouette + `SwarmFront` in front, wispy dark ink mist, and soft wall shadows) at **94.1 FPS** pipeline throughput in 720p.
- **Signature Visual Choreography:**
  - **Anticipation (`HOLDING`, `0.28s`):** Survival-clipped red 3D eyelid-matched Mangekyou Sharingan iris glow (MediaPipe Face Landmarker) + Genjutsu Aura color grade + subtle dolly-in (`camera_zoom`) while holding the hand seal.
  - **Tsukuyomi Flash & Suspense Beat (`0.00–0.55s`):** High-contrast blood-crimson/silver impact pulse (`0.20s`), chromatic aberration, and damped multi-frequency camera shake (disableable via `reduced_motion = true` in `config.toml`), followed by a `0.35s` stillness beat before the first pioneer crows bank gracefully off the silhouette (`4.60s` total vanish), paired with cinema film grain and live room black-level/color-temperature matching (`estimate_room_grade`).
  - **Crow-Coupled Erosion & 3-Layer Particle System:**
    1. Articulated 3D flapping crows with serrated primary wingtip feathers, 7-tap temporal shutter motion blur, and dark-graphite Fresnel rim light detaching wave-by-wave directly from the silhouette.
    2. Dark volumetric FBM ink/smoke puffs erupting where each crow peels off.
    3. Sub-emitted long black feathers drifting and tumbling slowly with aerodynamic drag and sinusoidal flutter.
  - **3-Act Slow-Motion Vortex Reappearance (`3.80s`):** Silent swirling feathers (`0.00–0.80s`) -> targeted obsidian crows & dark ink wisps diving inward (`back` + `front` occlusion + soft wall shadows) -> head-first body patches stamped back where crows land, ending with a fading red Sharingan iris glow.
- **Clean Split Output:** Status prompts and FPS overlays appear **only** in the local preview window; OBS Virtual Camera always receives a clean, HUD-free RGB feed.
- **Persistent Clean Background Plate:** Capture your empty room once with a 3-second countdown (`B`) using 15-frame median stacking, saved to `assets/background_plate.png` with clamped ambient exposure compensation.
- **Non-Blocking Procedural Audio:** Synthesized NumPy stereo SFX (`hold_pulse`, `tsukuyomi_slam`, `vanish_whoosh`, `wing_flaps`, `crow_burst_stereo`, `reappear_chime`) with phased wing-flock triggers, peak normalization for quiet `.wav` overrides in `assets/audio/`, and live mute toggle (`A`).
- **100% Offline & Zero Telemetry:** No runtime network calls, no cloud APIs, no external tracking.

---

## Quickstart (`uv`)

```powershell
# 1. Install core dependencies and dev tools (pytest, ruff)
uv sync --dev

# (Optional) Include pyvirtualcam (GPLv2) for OBS Virtual Camera output (personal use / GPLv2-compatible)
uv sync --dev --extra vcam

# 2. One-time offline model setup (downloads official MediaPipe .tflite/.task files to models/)
uv run python scripts/download_models.py

# 3. Verify config, local models, lint, and headless tests
uv run python -m itachi_crow_fx --check
uv run ruff check .
uv run pytest -v

# 4. Run application
uv run python -m itachi_crow_fx
```

Optional CLI flags:
- `--config <path>` — Load an alternate TOML config file.
- `--camera-index <N>` — Override `[camera].device_index`.
- `--debug-mask` — Start with feathered mask & landmark debug overlay active.
- `--check` — Validate config and local models without opening a webcam or window.

---

## OBS Virtual Camera Setup (Zoom, Microsoft Teams, Discord)

1. Install **OBS Studio** on Windows (which registers the **OBS Virtual Camera** DirectShow filter).
2. Open OBS Studio once, click **Start Virtual Camera**, then click **Stop Virtual Camera** (ensures the Windows driver is initialized), and close OBS.
3. Install the `vcam` extra (`uv sync --dev --extra vcam`) and launch `uv run python -m itachi_crow_fx`.
4. Press `B` to step out of frame for 3 seconds and capture your clean room plate (`assets/background_plate.png`).
5. In **Zoom**, **Microsoft Teams**, or **Discord**, select **OBS Virtual Camera** as your video input device. Only the clean, HUD-free composited feed is sent to the call.

---

## Controls

| Input | Action |
| :--- | :--- |
| **Hand Seal at Chest** (hold ~280 ms, separate to re-arm) | Trigger Vanish (when visible) or Reappear (when invisible) |
| `V` | Manual trigger: Vanish |
| `R` | Manual trigger: Reappear |
| `B` | Capture clean background plate (3-second countdown + 15-frame median) |
| `M` | Toggle monochrome / desaturated moody grading |
| `A` | Toggle procedural audio mute |
| `D` | Toggle segmentation mask & hand/iris landmark debug overlay |
| `H` | Toggle local preview HUD overlay |
| `Q` / `Esc` | Quit cleanly |

---

## 720p Peak-Swarm Benchmark

Measured with `uv run python scripts/benchmark.py` (120 frames after 15 warmup frames at `1280×720`, active vanish peak):

- **Reference Hardware:** Windows 11, AMD64 Family 25 Model 33 Stepping 2, Python 3.12.12, NVIDIA GeForce RTX 3060 Ti (OpenGL 3.3.0 NVIDIA 610.88)

| Pipeline Stage | Mean (ms) | p95 (ms) |
| :--- | ---: | ---: |
| `mask_refine` (threshold + open/close + feather + EMA) | 3.087 | 3.438 |
| `gesture` (chest hand-seal state machine) | 0.103 | 0.136 |
| `sim` (timeline + 3-layer pooled physics + erosion bite-map) | 0.428 | 0.635 |
| `render_readback` (4-pass ModernGL 3.30 + dual-depth compositor + readback) | 5.923 | 6.620 |
| `hud` (local preview overlay composition) | 1.081 | 1.307 |
| **Total (excl. webcam & MediaPipe inference)** | **10.623** | **11.577** |

- **Achieved Pipeline Throughput:** **94.1 FPS** (target `>= 30.0 FPS`, leaving > 22 ms frame budget headroom for webcam capture + MediaPipe inference).
- When `use_blender_plates = true`, runtime composites dual-depth pre-rendered Blender 5.3.1 Cycles OptiX RGBA plates (`back` + `front`, `assets/vfx/`) anchored live to the user's silhouette with soft room wall shadows and live black-level/warm-tint matching, falling back automatically to the 3D ModernGL VAT swarm.

---

## Repository Structure

```text
itachi-crow-fx/
├── AGENTS.md                        # Engineering rules & WebGL->ModernGL bridge directive
├── ARCHITECTURE.md                  # Technical blueprint, module layout, GPU pipeline & VFX timeline
├── PROMPT.md                        # Phased build specification
├── pyproject.toml                   # uv / PEP 621 config, Ruff & Pytest settings
├── config.toml                      # Calibrated runtime settings
├── scripts/
│   ├── download_models.py           # One-time MediaPipe model downloader (to models/)
│   ├── render_blender_vfx.py        # Dual-depth Blender Cycles OptiX VFX plate renderer
│   └── benchmark.py                 # 720p peak-swarm per-stage benchmark
├── assets/
│   └── meshes/README.md             # Contract for optional CC0 .obj crow mesh overrides
├── src/itachi_crow_fx/
│   ├── __main__.py                  # CLI entry point
│   ├── config.py                    # Typed TOML loader + validator (pure stdlib)
│   ├── capture.py                   # Single-slot webcam thread + background plate manager
│   ├── perception.py                # Local MediaPipe Segmentation, Hands & on-demand Iris
│   ├── gesture.py                   # Chest hand-seal detector + hysteresis + re-arm (pure NumPy)
│   ├── timeline.py                  # VFX choreography state machine & easing (pure Python)
│   ├── swarm.py                     # 3-layer pre-allocated particle pool physics (pure NumPy)
│   ├── plates.py                    # Dual-depth Blender VFX plate streaming & room color grading
│   ├── meshes.py                    # Procedural 3D crow, feather & quad builders (+ .obj loader)
│   ├── shaders.py                   # GLSL 330 core shaders
│   ├── renderer.py                  # ModernGL offscreen 4-pass FBO compositor & readback
│   ├── audio.py                     # Non-blocking procedural NumPy SFX + .wav overrides
│   ├── vcam.py                      # OBS Virtual Camera clean-feed output wrapper
│   ├── hud.py                       # Local preview window & minimal HUD overlay
│   └── app.py                       # Main orchestrator loop & stage profiler
└── tests/                           # Headless pytest suites (config, capture, perception, gesture, timeline, swarm, meshes/gpu, vcam/audio)
```

---

## Dependencies & Licensing

| Package | License | Purpose |
| :--- | :--- | :--- |
| `opencv-python` | Apache-2.0 | Threaded webcam capture, morphology/feathering, preview window |
| `mediapipe` | Apache-2.0 | Selfie segmentation, hand landmarks, face/iris landmarks |
| `numpy` | BSD-3-Clause | Vectorized particle pools, math, procedural audio, frame buffers |
| `moderngl` | MIT | OpenGL 3.30+ offscreen GPU rendering & hardware instancing |
| `sounddevice` | MIT | Non-blocking procedural audio playback |
| `pytest` (dev) | MIT | Automated headless test suite |
| `ruff` (dev) | MIT | Linting & formatting |
| `pyvirtualcam` *(optional `vcam` extra)* | **GPLv2** | Virtual camera output (OBS Virtual Camera) |

- **Blender Cycles VFX Plates (`assets/vfx/`):** Pre-rendered at `1280×720 @ 30 FPS` in Blender 5.3.1 Cycles OptiX (`scripts/render_blender_vfx.py` from `assets/blender/itachi_swarm_scene.blend`) using real optical motion blur, DoF, and **["Crow Ascend"](https://sketchfab.com/3d-models/crow-ascend-e2e6d407b18547d2a9ed37a1707042e1)** by **Lahcen.el** (**CC BY 4.0**).
- **Agent Skills:** Third-party MIT/Apache-2.0 skills in `.agents/skills/` (including `el4cteo/blender-skills` and `affaan-m/ecc`) retain their original licenses; license texts are stored under `.agents/skills/LICENSES/`.
- **Virtual Camera License Notice (`pyvirtualcam`):** `pyvirtualcam` is GPLv2 (copyleft) and isolated under `[project.optional-dependencies] vcam` so core CI and non-`vcam` usage stay strictly permissive (MIT / BSD-3-Clause / Apache-2.0).

---

## Known Limitations & Troubleshooting

- **Lighting & Segmentation:** Backlit windows or very dim lighting degrade MediaPipe hand and segmentation edges. Front-facing soft room lighting yields the cleanest mask and most reliable seal detection.
- **Background Plate Calibration:** Always capture a clean background plate (`B`) before triggering Vanish for seamless room replacement. If triggered uncalibrated, `itachi-crow-fx` falls back to a heavily blurred inpainted snapshot and displays a HUD reminder.
- **Virtual Camera Unavailable:** If `vcam` fails to open, verify `uv sync --extra vcam` was run and OBS Studio's Virtual Camera driver is installed; the local preview continues running cleanly.
- **Motion Sensitivity:** Set `reduced_motion = true` under `[timeline]` in `config.toml` to disable the crimson impact flash and chromatic aberration while keeping the dissolve and crow swarm.
