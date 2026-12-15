<div align="center">
  <img width="100%" src="./assets/docs/banner.svg" alt="itachi-crow-fx — Real-time GPU virtual webcam VFX for Windows" />
  <br/><br/>
  <strong><a href="#quickstart">Quickstart</a></strong> ·
  <strong><a href="#how-it-works">How it works</a></strong> ·
  <strong><a href="#technologies">Technologies</a></strong>
</div>

<p align="center">
  <strong>Real-time GPU virtual webcam VFX for Windows — dissolve into a 3D swarm of ravens on a chest-level hand seal.</strong><br/>
  100% local &amp; offline · Blender 5.3 Cycles OptiX · ModernGL 3.30 · MediaPipe<br/>
  <strong><a href="#controls--obs-virtual-camera-setup">Built for OBS Virtual Camera (Zoom, Teams, Discord) ↗</a></strong>
</p>

Perform a chest-level two-hand seal (or press `V`) to ignite a 3D eyelid-clipped **Mangekyou Sharingan**, trigger a brief **Tsukuyomi** crimson flash, and dissolve your silhouette into ink smoke, flapping ravens, and drifting feathers over a calibrated clean plate of your room.

Repeat the seal (or press `R`) to summon a silent vortex of feathers that pulls the swarm back inward and rematerializes you head-first. Runtime runs **100% offline** in Python 3.11+ with **94.1 FPS** pipeline throughput at 720p and sends an untouched HUD-free feed to **OBS Virtual Camera**.

<table>
  <tr>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/demo_vanish.webp" alt="Vanish live animated preview: Tsukuyomi flash, pioneer ravens, dark ink mist, feather snowfall" />
      <br/><br/>
      <strong>Vanish</strong> · 4.60 s live preview
      <p>Tsukuyomi flash, 0.35 s suspense beat, cohesive raven takeoff, dark ink erosion, and slow feather drift.</p>
    </td>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/demo_reappear.webp" alt="Reappear live animated preview: silent feather vortex, converging ravens, head-first Sharingan emergence" />
      <br/><br/>
      <strong>Reappear</strong> · 3.80 s live preview
      <p>Silent 0.80 s feather vortex, converging dual-depth swarm cocoon, head-first reveal, and fading iris afterglow.</p>
    </td>
  </tr>
</table>

<details>
<summary><b>Static keyframe contact sheets</b> · Vanish &amp; Reappear frame-by-frame strips</summary>

<table>
  <tr>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/demo_vanish.jpg" alt="Vanish static contact sheet keyframes" />
      <br/><br/>
      <sub>Vanish · 6 keyframes across 4.60 s</sub>
    </td>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/demo_reappear.jpg" alt="Reappear static contact sheet keyframes" />
      <br/><br/>
      <sub>Reappear · 6 keyframes across 3.80 s</sub>
    </td>
  </tr>
</table>

</details>

## How it works

<table>
  <tr>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/dual_depth.svg" alt="6-layer dual-depth GPU compositing stack" />
      <br/><br/>
      <strong>Dual-depth compositing</strong> · Cycles + GLSL
      <p>Blender renders whole ravens into separate <code>SwarmBack</code> and <code>SwarmFront</code> collection passes so birds wrap naturally behind and in front of your silhouette with matched room blacks.</p>
      <sub>Blender Cycles OptiX · ModernGL 3.30 · GLSL</sub>
    </td>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/benchmark.svg" alt="720p pipeline latency breakdown averaging 10.62 ms or 94.1 FPS" />
      <br/><br/>
      <strong>720p real-time budget</strong> · 94.1 FPS
      <p>On an RTX 3060 Ti at 1280×720, capture-free simulation, rendering, and readback average <b>10.62 ms</b> (11.58 ms p95), leaving &gt;22 ms for webcam + MediaPipe inference.</p>
      <sub>RTX 3060 Ti · Pre-allocated NumPy · Zero-alloc VBOs</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/timeline.svg" alt="Vanish and Reappear choreography and phased stereo audio timeline" />
      <br/><br/>
      <strong>Choreography &amp; audio</strong> · Timeline + SFX
      <p>A pure-Python state machine drives Sharingan fade, dolly zoom, Genjutsu aura grading, camera shake, and 6 stereo SFX cues with optional <code>.wav</code> overrides in <code>assets/audio/</code>.</p>
      <sub>EffectTimeline · Non-blocking sounddevice</sub>
    </td>
    <td width="50%" valign="top">
      <img width="100%" src="./assets/docs/split_output.svg" alt="Clean split output contract separating OBS Virtual Camera from desktop HUD" />
      <br/><br/>
      <strong>Clean split virtual camera</strong> · Privacy-safe
      <p>Status banners, FPS counters, and mask debug overlays are drawn strictly onto a local preview copy while <code>vcam.py</code> streams clean composited RGB frames to OBS.</p>
      <sub>pyvirtualcam · Single-slot capture thread</sub>
    </td>
  </tr>
</table>

## Quickstart

```powershell
# 1. Install dependencies and dev tools (uv is required)
uv sync --dev

# (Optional) Add OBS Virtual Camera output (GPLv2, personal use / compatible release)
uv sync --dev --extra vcam

# 2. One-time offline setup: download MediaPipe .task/.tflite bundles into models/
uv run python scripts/download_models.py

# 3. Verify config, local models, lint, and headless tests
uv run python -m itachi_crow_fx --check
uv run ruff check .
uv run pytest -v

# 4. Run application (press B once out of frame to calibrate your clean room plate)
uv run python -m itachi_crow_fx
```

<details id="controls--obs-virtual-camera-setup">
<summary><b>Controls &amp; OBS Virtual Camera setup</b> · Keyboard shortcuts, CLI flags, and Zoom / Teams / Discord</summary>

#### Controls

| Input | Action |
| :--- | :--- |
| **Chest Hand Seal** (~280 ms hold, separate to re-arm) | Trigger Vanish (visible) or Reappear (invisible) |
| `V` / `R` | Manual Vanish / Manual Reappear |
| `B` | Capture clean room plate (3 s countdown + 15-frame median stack) |
| `M` / `A` | Toggle monochrome grading / Mute procedural audio |
| `D` / `H` | Toggle landmark debug overlay / Toggle local preview HUD |
| `Q` / `Esc` | Quit cleanly |

#### OBS Virtual Camera & CLI Flags

1. Install **OBS Studio** on Windows, click **Start Virtual Camera** once, then **Stop Virtual Camera** to initialize the DirectShow driver, and close OBS.
2. Install the optional `vcam` extra (`uv sync --dev --extra vcam`), launch `uv run python -m itachi_crow_fx`, and press `B` to save `assets/background_plate.png`.
3. Select **OBS Virtual Camera** in Zoom, Microsoft Teams, or Discord.
4. Useful flags: `--config <path>`, `--camera-index <N>`, `--debug-mask`, `--check`.

</details>

<details>
<summary><b>Repository structure &amp; 720p benchmark breakdown</b> · Module architecture and stage latencies</summary>

```text
itachi-crow-fx/
├── config.toml                       # Calibrated runtime defaults (timings, swarm, rendering, audio)
├── scripts/
│   ├── download_models.py            # One-time local MediaPipe model downloader
│   ├── render_blender_vfx.py         # Dual-depth collection-split Blender 5.3 Cycles OptiX baker
│   ├── export_crow_vat.py            # Vertex Animation Texture (.npz) fallback baker
│   └── benchmark.py                  # 720p peak-swarm headless profiler
├── assets/
│   ├── blender/                      # Editable itachi_crow.blend & itachi_swarm_scene.blend
│   ├── meshes/                       # crow_anim.npz + optional CC0 .obj contract
│   └── vfx/                          # Pre-rendered dual-depth RGBA plates & erosion masks
├── src/itachi_crow_fx/
│   ├── capture.py                    # Single-slot capture thread + median background plate manager
│   ├── perception.py                 # Local MediaPipe Segmentation, Hands & on-demand Iris
│   ├── gesture.py                    # Pure NumPy chest hand-seal FSM + hysteresis
│   ├── timeline.py                   # Nonlinear VFX choreography, zoom, aura & shake curves
│   ├── swarm.py                      # Pre-allocated 3-layer particle pool fallback physics
│   ├── plates.py                     # Dual-depth plate streamer + live room black/tint grading
│   ├── meshes.py / shaders.py        # 3D crow/feather builders + GLSL 330 core shaders
│   ├── renderer.py                   # ModernGL 4-pass FBO compositor & PBO readback
│   ├── audio.py                      # Non-blocking NumPy stereo SFX + normalized .wav overrides
│   ├── vcam.py / hud.py / app.py     # Clean split OBS output, preview HUD & main loop
└── tests/                            # Headless pytest suites (56 tests, no webcam required)
```

Measured with `uv run python scripts/benchmark.py` (120 frames after 15 warmup frames at `1280×720`, Windows 11, Python 3.12.12, NVIDIA GeForce RTX 3060 Ti):

| Pipeline Stage | Mean (ms) | p95 (ms) |
| :--- | ---: | ---: |
| `mask_refine` (threshold + open/close + feather + EMA) | 3.087 | 3.438 |
| `gesture` (chest hand-seal state machine) | 0.103 | 0.136 |
| `sim` (timeline + 3-layer pooled physics + erosion bite-map) | 0.428 | 0.635 |
| `render_readback` (4-pass ModernGL 3.30 + dual-depth compositor + readback) | 5.923 | 6.620 |
| `hud` (local preview overlay composition) | 1.081 | 1.307 |
| **Total (excl. webcam &amp; MediaPipe inference)** | **10.623** | **11.577** |

</details>

<details>
<summary><b>Dependencies, asset credits &amp; licensing</b> · Permissive core + optional GPLv2 virtual camera notice</summary>

| Package | License | Purpose |
| :--- | :--- | :--- |
| `opencv-python` | Apache-2.0 | Threaded webcam capture, morphology/feathering, preview window |
| `mediapipe` | Apache-2.0 | Selfie segmentation, hand landmarks, face/iris landmarks |
| `numpy` | BSD-3-Clause | Vectorized particle pools, math, procedural audio, frame buffers |
| `moderngl` | MIT | OpenGL 3.30+ offscreen GPU rendering &amp; hardware instancing |
| `sounddevice` | MIT | Non-blocking procedural audio playback |
| `pytest` (dev) | MIT | Automated headless test suite |
| `ruff` (dev) | MIT | Linting &amp; formatting |
| `pyvirtualcam` *(optional `vcam` extra)* | **GPLv2** | Virtual camera output (OBS Virtual Camera) |

- **3D Raven Model &amp; Cycles Plates (`assets/vfx/`):** Uses **["Crow Ascend"](https://sketchfab.com/3d-models/crow-ascend-e2e6d407b18547d2a9ed37a1707042e1)** by **Lahcen.el** (**CC BY 4.0**), animated and rendered in Blender 5.3.1 Cycles OptiX via `scripts/render_blender_vfx.py`.
- **Agent Skills:** Third-party skills under `.agents/skills/` retain their original MIT/Apache-2.0 licenses in `.agents/skills/LICENSES/`.
- **Virtual Camera License Notice:** `pyvirtualcam` is GPLv2 (copyleft) and isolated under `[project.optional-dependencies] vcam` so core usage remains strictly permissive.
- **Troubleshooting &amp; Accessibility:** Soft front-facing lighting yields the cleanest segmentation and hand-seal edges. Always press `B` on an empty room once before vanishing. Set `reduced_motion = true` in `config.toml` to disable the Tsukuyomi flash, chromatic aberration, camera shake, and dolly zoom.

</details>

## Technologies

<p align="center">
  <b>Rendering &amp; 3D</b><br/>
  <img alt="Python" src="https://img.shields.io/badge/Python-1F191E?style=flat-square&logo=python&logoColor=F4EFEA" />
  <img alt="ModernGL" src="https://img.shields.io/badge/ModernGL-7F1D1D?style=flat-square&logo=opengl&logoColor=F4EFEA" />
  <img alt="GLSL 330" src="https://img.shields.io/badge/GLSL%20330-5C242B?style=flat-square&logo=opengl&logoColor=F4EFEA" />
  <img alt="Blender Cycles" src="https://img.shields.io/badge/Blender%20Cycles-443633?style=flat-square&logo=blender&logoColor=F4EFEA" />
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-2E2428?style=flat-square&logo=numpy&logoColor=F4EFEA" />
</p>

<p align="center">
  <b>Vision, Audio &amp; Output</b><br/>
  <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-5C242B?style=flat-square&logo=google&logoColor=F4EFEA" />
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-3B2B33?style=flat-square&logo=opencv&logoColor=F4EFEA" />
  <img alt="OBS Virtual Camera" src="https://img.shields.io/badge/OBS%20Virtual%20Cam-7F1D1D?style=flat-square&logo=obsstudio&logoColor=F4EFEA" />
  <img alt="sounddevice" src="https://img.shields.io/badge/Audio%20SFX-2E2428?style=flat-square&logoColor=F4EFEA" />
</p>

<p align="center">
  <b>Tooling</b><br/>
  <img alt="uv" src="https://img.shields.io/badge/uv-1F191E?style=flat-square&logoColor=F4EFEA" />
  <img alt="pytest" src="https://img.shields.io/badge/pytest-3B2B33?style=flat-square&logo=pytest&logoColor=F4EFEA" />
  <img alt="Ruff" src="https://img.shields.io/badge/Ruff-443633?style=flat-square&logo=ruff&logoColor=F4EFEA" />
  <img alt="Git" src="https://img.shields.io/badge/Git-7F1D1D?style=flat-square&logo=git&logoColor=F4EFEA" />
</p>

---

<p align="center">
  <strong>Built by Cauã Vitor Figueredo Silva</strong><br/>
  <a href="https://takaokensei.github.io/takaokensei/?lang=en">Portfolio</a> ·
  <a href="https://github.com/takaokensei">GitHub</a> ·
  <a href="https://www.linkedin.com/in/caua-vitor/">LinkedIn</a> ·
  <a href="mailto:cauavitorfigueredo@gmail.com">cauavitorfigueredo@gmail.com</a>
</p>
