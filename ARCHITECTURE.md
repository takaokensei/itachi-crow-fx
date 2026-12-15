# Architecture Blueprint — `itachi-crow-fx`

This document defines the technical architecture, module boundaries, GPU rendering pipeline, and VFX timing contract for `itachi-crow-fx`.

---

## 1. Design Principles

1. **GPU-First Composition & Instancing:** Use `moderngl` (OpenGL 3.3+ offscreen FBO) from the start rather than CPU NumPy/OpenCV compositing. Hardware instancing + GLSL 330 core shaders are required to render articulated 3D flapping crows, directional motion blur, volumetric smoke puffs, iris bloom, and noise dissolve at >= 30 FPS in 720p.
2. **Strict Separation of Simulation and I/O:** The configuration loader (`config.py`), gesture state machine (`gesture.py`), effect timeline (`timeline.py`), and 3-layer particle physics (`swarm.py`) must be pure Python/NumPy modules with zero OpenGL, webcam, or OS window dependencies so they can be unit-tested headlessly via `pytest` and GitHub Actions CI.
3. **Clean Virtual Camera Contract:** The GPU renderer outputs a **clean, HUD-free composited RGB frame** directly to the virtual camera (`vcam.py`). Preview overlays (status hints, countdowns, FPS) are composited **only** onto a local copy for the desktop preview window (`hud.py`).
4. **Zero Runtime Network Calls:** MediaPipe `.task` / `.tflite` models are downloaded once during setup via `scripts/download_models.py` into `models/`. At runtime, `src/itachi_crow_fx/` executes 100% locally.

---

## 2. System Dataflow

```text
+--------------------+     latest frame (lock-free / 1-slot)     +--------------------------+
|   capture.py       | ----------------------------------------> |      perception.py       |
| (Threaded Webcam + |                                           | - Selfie Segmentation    |
|  Background Plate) |                                           |   (Temporal EMA+Feather) |
+--------------------+                                           | - Hand Landmarker        |
                                                                 | - Face Landmarker (Iris) |
                                                                 +------------+-------------+
                                                                              |
                                                                    landmarks + mask + dt
                                                                              v
+--------------------+        state & trigger events             +--------------------------+
|     audio.py       | <---------------------------------------- |       gesture.py         |
| (Non-blocking      |                                           | (IDLE->HOLDING->         |
|  Procedural SFX)   | <-------------------+                     |  TRIGGERED->COOLDOWN)    |
+--------------------+                     |                     +------------+-------------+
                                           |                                  |
                                           |                         vanish / reappear
                                           |                                  v
                                 +---------+----------+          +--------------------------+
                                 |    timeline.py     | -------> |        swarm.py          |
                                 | (Choreography &    |  phase   | (3-Layer Pooled Sim:     |
                                 |  Easing Curves)    |  params  |  Crows, Feathers, Smoke) |
                                 +---------+----------+          +------------+-------------+
                                           |                                  |
                                           +----------------+-----------------+
                                                            | instance buffers + uniforms
                                                            v
                                             +------------------------------+
                                             |         renderer.py          |
                                             | (ModernGL Offscreen FBO:     |
                                             |  1. Dissolve + Bg Composite  |
                                             |  2. Red Iris Glow Pass       |
                                             |  3. Smoke + 3D Crows +       |
                                             |     Feathers Instanced Pass  |
                                             |  4. Impact Pulse + Vignette) |
                                             +--------------+---------------+
                                                            | clean RGB frame (1280x720)
                                              +-------------+-------------+
                                              |                           |
                                              v                           v
                                    +-------------------+       +-------------------+
                                    |     vcam.py       |       |      hud.py       |
                                    | (OBS Virtual Cam: |       | (Local Preview:   |
                                    |  CLEAN FEED ONLY) |       |  Frame + Minimal  |
                                    |                   |       |  Status/FPS HUD)  |
                                    +-------------------+       +-------------------+
```

---

## 3. Target Module Layout

```text
itachi-crow-fx/
├── AGENTS.md                         # Agent operating rules & WebGL->ModernGL bridge directive
├── CLAUDE.md                         # Pointer file for Claude Code
├── pyproject.toml                    # uv / PEP 621 config, dependencies, Ruff & Pytest rules
├── config.toml                       # User-editable runtime settings (already scaffolded)
├── scripts/
│   └── download_models.py            # One-time setup script downloading MediaPipe models to models/
├── models/                           # Local MediaPipe models (gitignored)
├── assets/
│   ├── background_plate.png          # Persisted clean background capture (generated at runtime)
│   └── meshes/
│       └── README.md                 # Contract for optional CC0 .obj crow mesh override
├── src/
│   └── itachi_crow_fx/
│       ├── __init__.py
│       ├── __main__.py               # CLI entry point (`python -m itachi_crow_fx`)
│       ├── config.py                 # Typed TOML loader + defaults + validation
│       ├── capture.py                # Dedicated webcam capture thread + 3s median background plate
│       ├── perception.py             # MediaPipe Segmentation + Hands + Face Iris (throttled when idle)
│       ├── gesture.py                # Chest hand-seal detector + hysteresis + re-arm state machine
│       ├── timeline.py               # Pure time-driven state machine & nonlinear easing curves
│       ├── swarm.py                  # Decoupled 3-layer particle pool (Crows, Feathers, Smoke)
│       ├── meshes.py                 # Procedural articulated 3D crow, curved feather & quad geometry (+ optional OBJ loader)
│       ├── shaders.py                # GLSL 330 core vertex/fragment shaders
│       ├── renderer.py               # ModernGL context, FBOs, textures, instanced VBOs, RGB readback
│       ├── audio.py                  # Non-blocking procedural NumPy sound engine (optional / toggleable)
│       ├── vcam.py                   # Virtual camera output wrapper with graceful fallback
│       ├── hud.py                    # Local preview window & minimal non-intrusive HUD overlay
│       └── app.py                    # Main orchestrator loop, hotkey routing, FPS pacing
└── tests/
    ├── conftest.py                   # Shared synthetic frame, mask & landmark fixtures
    ├── test_smoke.py                 # Starter package & config.toml validation tests
    ├── test_gesture.py               # Synthetic landmark tests (latency, false-positive rejection, re-arm)
    ├── test_timeline.py              # State transitions, monotonic timing, reduced-motion checks
    └── test_swarm.py                 # Mask burst spawning, pool recycling, vortex convergence bounds
```

---

## 4. VFX Choreography & Timing Specification

Calibrated for punchy, responsive real-time impact:

### 4.1 High-Level State Machine

| State | Duration | Visual & Audio Behavior |
| :--- | :--- | :--- |
| `VISIBLE` | Indefinite | Live camera feed. Hand-seal detector active. |
| `HOLDING` | `0.00s – 0.28s` | User holds chest hand seal. **Anticipation cue:** MediaPipe Iris landmarks drive a ramping crimson glow on both eyes + subtle edge vignette (`0.0 -> 0.35`). Aborting hands resets smoothly to `VISIBLE`. |
| `VANISHING` | `3.80s` total | Trigger confirmed. **Impact Pulse (`0.00s – 0.12s`):** brief high-contrast crimson/desaturated Genjutsu flash + subtle chromatic aberration (suppressed if `reduced_motion = true`). **Body Dissolve (`0.00s – 0.80s`):** noise-threshold dissolve with charred dark smoke border reveals the clean background plate. **Layer 3 Smoke (`0.00s – 1.40s`):** dense dark ink clouds billow outward from the torso. **Layer 1 Crows (`0.04s – 2.10s`):** 45–75 articulated 3D crows erupt from silhouette pixels across varying Z-depths with directional motion blur as foreground birds whip past the lens. **Layer 2 Feathers (`0.35s – 3.80s`):** 90–140 black feathers shed from the silhouette and crow trails, fluttering down with drag and sinusoidal sway. |
| `INVISIBLE` | Indefinite | Clean background plate displayed. Optional low-frequency ambient brightness matching keeps lighting natural. Hand-seal detector remains active on raw webcam feed to listen for reappearance. |
| `REAPPEARING` | `3.00s` total | Trigger confirmed while invisible. **Vortex Convergence (`0.00s – 1.70s`):** Orbit + point attractor pulls feathers and 3D crows inward toward the current person mask centroid. **Rematerialize (`1.20s – 2.30s`):** Swirling dark smoke gathers over the silhouette as reverse dissolve restores the user's body. **Afterglow (`2.10s – 3.00s`):** Red iris glow peaks as smoke clears, then fades smoothly back to `VISIBLE`. |

---

## 5. 3-Layer GPU Particle & Mesh Strategy

| Layer | Count (Pooled) | Geometry | Physics & Motion | Shading & Polish |
| :--- | :--- | :--- | :--- | :--- |
| **1. Crows** | 60–80 (`config.toml`: 70) | Articulated low-poly 3D crow (body, head, beak, tail fan, 2-segment wings with vertex flap weights); optional CC0 `.obj` loader (`assets/meshes/README.md`) | Burst spawn from mask pixels -> radial + upward impulse -> 3D curl-noise flow field -> banking roll aligned to velocity; vortex attractor on reappear | Per-instance wing-flap phase in vertex shader; near-black albedo (`#0c0d11`) + subtle cool Fresnel rim light; **directional velocity stretch / 3-tap motion blur** in shader for fast foreground crows |
| **2. Feathers** | 100–160 (`config.toml`: 130) | Curved low-poly feather quad/ribbon | Sub-emitted from mask and crow flight paths -> low gravity + high air drag + sinusoidal flutter & tumble torque | Soft alpha edge, slight size variation, smooth fade-out at end of life |
| **3. Dark Smoke** | 25–45 (`config.toml`: 35) | Camera-facing soft billboards | Radial expansion from torso/head silhouette -> rapid velocity damping -> slight upward buoyancy | Procedural FBM/radial noise fragment shader, dark charcoal/ink gradient, smooth size-over-life expansion and eased alpha fade |

---

## 6. Background Plate Strategy

A convincing disappearance requires a clean background plate without ghosting:

1. **Primary Capture (`B` hotkey):** Starts a 3-second on-screen countdown (preview HUD only) so the user can step out of frame. Captures 15 consecutive frames and computes the **per-pixel temporal median** to eliminate webcam sensor noise, storing the result in memory and saving it to `assets/background_plate.png`.
2. **Startup Auto-Load:** If `assets/background_plate.png` exists and matches the active camera resolution, it loads automatically so the app is ready immediately.
3. **Graceful Uncalibrated Fallback:** If the user triggers Vanish before ever capturing a background plate, display a clear HUD warning and fall back to an inpainted/heavily blurred static snapshot of the non-person region rather than crashing or outputting solid black.
4. **Exposure Drift Compensation (Optional):** While `VISIBLE`, compute average luma over unmasked background pixels (`mask < 0.05`) and apply a gentle clamped gain ratio (`0.85–1.15`) to the background plate so gradual daylight changes do not create a harsh brightness jump.

---

## 7. Performance & Hardware Target

- **Target:** Stable **30 FPS at 1280×720** (input, render, virtual cam output, and preview) on a standard Windows desktop/laptop GPU (OpenGL 3.3+ capable).
- **Zero Per-Frame Allocations:** Pre-allocate NumPy structured arrays for all 3 particle pools and update GPU instance VBOs via `buffer.orphan()` / `buffer.write()`.
- **Smart Perception Budgeting:** Run Face Iris Landmarker **only** when needed (`HOLDING`, late `REAPPEARING`, or when hands enter the chest ROI) so tracking overhead stays low during idle video calls.
- **No Queue Lag:** `capture.py` stores only the single latest frame protected by a lightweight lock/swap—never an unbounded queue.
