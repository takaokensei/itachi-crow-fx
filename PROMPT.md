# Development Prompt — `itachi-crow-fx`

## Role & Objective

Act as a **Real-Time Graphics / Computer Vision Engineer and Motion Designer**. Build **`itachi-crow-fx`**, a Windows-first Python 3.11+ desktop virtual webcam application from scratch on top of the starter scaffolding in this repository.

When the user holds a chest-level hand seal (hands clasped/pressed together in front of the chest) — or presses `V` — their eyes briefly glow crimson, a short Genjutsu impact pulse fires, and their body dissolves into dark smoke, a 3D swarm of flapping crows with motion blur, and tumbling black feathers, revealing the clean room behind them. Repeating the hand seal (or pressing `R`) pulls the crows and feathers back in a swirling vortex to rematerialize the user with a fading red iris glow.

The clean composited feed streams to a virtual camera (`pyvirtualcam` / OBS Virtual Camera) for Zoom, Microsoft Teams, and Discord, while a local preview window displays optional minimal HUD hints and FPS.

Before writing any code, read `AGENTS.md`, `ARCHITECTURE.md`, `pyproject.toml`, and `config.toml`, and follow their module layout, toolchain rules (`uv`), dataflow, and VFX timing specifications closely.

---

## Core Constraints

- **100% Original Implementation:** Write all source code, GLSL shaders, procedural 3D meshes, and procedural audio from scratch. Do not copy code, assets, or binaries from any proprietary or third-party app.
- **100% Local & Offline Runtime:** Zero network calls, telemetry, or cloud dependencies inside `src/itachi_crow_fx/`. MediaPipe models are downloaded once via `scripts/download_models.py` and loaded from `models/`.
- **Build on Existing Scaffolding:** Use the preconfigured `pyproject.toml`, `config.toml`, `src/itachi_crow_fx/`, and `tests/conftest.py`. Manage dependencies strictly with `uv`.
- **Permissive Dependencies Only (with explicit `pyvirtualcam` checkpoint):** Keep all core dependencies MIT, BSD, or Apache-2.0 (`opencv-python`, `mediapipe`, `numpy`, `moderngl`, `sounddevice`, `pytest`, `ruff`) and keep the dependency/license table in `README.md` accurate.
  - **Virtual Camera License Checkpoint:** `pyvirtualcam` carries a **GPLv2** license on PyPI and is isolated under `[project.optional-dependencies] vcam`. Before implementing Phase 5, explicitly flag this license choice and confirm whether to proceed with `pyvirtualcam` or implement a permissive alternative behind `vcam.py`.
- **Platform & Target:** Python 3.11+, Windows 10/11 first, targeting **>= 30 FPS at 1280×720**.
- **Accessibility:** Honor `reduced_motion = true` in `config.toml` to disable the crimson impact flash and chromatic aberration while keeping the smooth dissolve and crow swarm.

---

## How to Apply the Skills in `.agents/skills/`

Leverage every skill installed in `.agents/skills/` throughout implementation. Each entry lists the phase(s) where it applies:

1. **`moderngl-python-bridge`** *(CRITICAL BRIDGE — Phases 3 & 4)*
   - Always apply this skill when translating Three.js/WebGL patterns from `particles-*`, `shader-effects`, `shader-fundamentals`, and `shader-art-coding` into Python 3.11 + NumPy + ModernGL (`#version 330 core`), including offscreen FBO setup, OpenCV/OpenGL UV orientation, zero-allocation instanced VBO updates, vertex-weighted wing flapping, directional motion blur, and screen-space iris bloom.

2. **`hand-gesture-recognition`** *(Phase 2; references: `patterns.md`, `validations.md`, `sharp_edges.md`)*
   - Build a rock-solid chest hand-seal detector using normalized inter-hand wrist/palm distances, vertical chest-zone bounds, and fingertip orientation.
   - Implement explicit hysteresis, a `250–300 ms` hold window (`HOLDING` anticipation state), cooldown, and mandatory **hand separation before re-arming**.
   - Guard against frame-edge landmarks, single-frame dropouts, and hand-to-face occlusions. Validate using synthetic landmark sequences in `pytest`.

3. **`motion-design`** *(Phases 2–4; references: `patterns.md`, `validations.md`, `sharp_edges.md`)*
   - Follow perceptual timing tiers: anticipation feedback starts immediately (`< 100 ms`), gesture confirms in `250–300 ms`, body dissolves in `~0.80 s`, full vanish completes in `~3.8 s`, and vortex reappear completes in `~3.0 s`.
   - Use nonlinear easing curves (fast explosive start, smooth exponential ease-out) and implement the `reduced_motion` accessibility mode.

4. **`particles-lifecycle`** *(Phase 4; sections: Burst Emission, Shape Emission, GPU Pool, Fade Patterns, Size Over Life, Trails, Sub-Emitters)*
   - Pre-allocate fixed-size object pools (NumPy structured arrays uploaded to ModernGL instance buffers — zero per-frame allocations).
   - Use **Shape + Burst Emission** sampled directly from valid person-mask pixels so crows, smoke, and feathers physically originate from the user's silhouette.
   - Use **Sub-Emitters** so flying crows shed tumbling feathers mid-flight, and **GPU/Velocity Trails** for directional motion blur on fast foreground crows.

5. **`particles-physics`** *(Phase 4; sections: Force Types, Attractors & Repulsors, Velocity Fields, Turbulence, Integration Methods)*
   - Drive Layer 1 (Crows) with radial/upward initial burst impulses + 3D **Curl Noise / Flow Field** + velocity-aligned banking roll.
   - Drive Layer 2 (Feathers) with gentle gravity, high **Drag**, and sinusoidal flutter/spin.
   - Drive the **Reappearance** choreography using a **Vortex Field + Point/Orbit Attractor** converging onto the live person mask centroid.
   - Keep `swarm.py` 100% decoupled from rendering so physics stability can be unit-tested headlessly.

6. **`shader-effects`** *(Phase 3; sections: Glow/Bloom, Dissolve, Fresnel/Rim Light, Vignette, Chromatic Aberration, Color Grading)*
   - **Dissolve Shader:** Perlin/Simplex noise threshold driven by `u_dissolve` with a dark charred/smoky transition edge blending person pixels over the clean background plate.
   - **Glow / Bloom:** Soft crimson radial glow tracked to MediaPipe left/right iris centers during `HOLDING` and late `REAPPEARING`.
   - **Fresnel / Rim Light:** Subtle cool rim light on dark 3D crows (`#0c0d11`) so silhouettes stay crisp against both bright and dark room backgrounds.
   - **Impact Pulse & Grading:** Brief (`0.00–0.12 s`) high-contrast crimson color remap + vignette + subtle chromatic aberration on trigger (respecting `reduced_motion`), plus toggleable monochrome/moody mode (`M`).
7. **`particles-gpu`**, **`shader-fundamentals`**, and **`shader-art-coding`** *(Phases 3 & 4 — GPU particles, shader foundations, procedural GLSL)*
   - `particles-gpu` covers instanced particle rendering, which `particles-lifecycle` and `particles-physics` depend on; `shader-fundamentals` is the GLSL foundation that `shader-effects` depends on. Translate their WebGL/Three.js examples through `moderngl-python-bridge`.
   - `shader-art-coding` supplies procedural GLSL noise, SDF, and lighting formulas for the crow, feather, and smoke shaders. Port the GLSL only; its browser viewer and showcase tooling are JavaScript and out of scope.

8. **`mediapipe-tracking`**, **`preprocessing-decisions`**, **`thresholding-strategy`**, and **`morphology-toolkit`** *(Phase 1 — perception & morphology)*
   - Use `mediapipe-tracking` as the reference for MediaPipe solution selection and hand/face landmark handling.
   - Use `preprocessing-decisions` to pick blur and edge filters with suitable kernel sizes for the Gaussian feathering of the person mask.
   - Use `thresholding-strategy` to binarize the mask and `morphology-toolkit` (opening/closing) to remove speckle and fill holes before compositing.

9. **`python-testing-patterns`** *(Phases 2 & 4 — testing)*
   - Structure the headless `pytest` suites (gesture, timeline, swarm) with synthetic landmark sequences, parametrized cases, and the fixtures in `tests/conftest.py`.

10. **`python-performance-optimization`** *(Phase 6 — performance)*
   - Profile the frame-time breakdown (capture, perception, simulation, GPU render, readback, vcam) and optimize against the 30 FPS target without adding per-frame allocations.

11. **`uv-package-manager`** *(all phases — toolchain)*
   - Manage every dependency, lockfile, and run command with `uv`, as specified in `AGENTS.md`.

---

## Incremental Delivery Plan

Deliver clean, complete, runnable code at the end of **each phase**, run `uv run ruff check . && uv run pytest -v`, verify the acceptance criteria, and **stop for review before advancing**.

### Phase 1 — Typed Config, Threaded Capture, Background Plate & Perception
- Implement `config.py` (typed dataclasses reading `config.toml`), `capture.py`, `perception.py`, `hud.py`, initial `app.py`, and `__main__.py`.
- Capture webcam in a dedicated single-slot thread (always latest frame, zero queue buildup).
- Load local MediaPipe models from `models/` (showing a clear message to run `uv run python scripts/download_models.py` if missing) for Selfie Segmentation (**temporal EMA smoothing + Gaussian edge feathering**), Hand Landmarker, and on-demand Face Iris Landmarker.
- Implement `B` hotkey: 3-second HUD countdown -> 15-frame temporal median capture -> save/reload `assets/background_plate.png`.
- **Acceptance Criteria:** Stable 1280×720 preview with measured FPS, clean feathered person mask toggleable for debugging, reliable background plate capture/persistence, graceful error handling when no webcam or model files are present, and passing `ruff` + `pytest`.

### Phase 2 — Gesture State Machine & Automated Tests
- Implement `gesture.py` (`IDLE -> HOLDING -> TRIGGERED -> COOLDOWN`, requiring hand separation to re-arm) and manual hotkeys (`V` vanish, `R` reappear, `B` background, `M` monochrome, `H` HUD, `Q` quit).
- Write `tests/test_gesture.py` building on `tests/conftest.py` using synthetic landmark sequences (valid seal, brief accidental touch, fast hand waving, partial occlusion, missing re-arm separation).
- **Acceptance Criteria:** Confirmed trigger within `250–300 ms` of holding the seal; zero false positives across a documented 60-second normal-movement test and synthetic suite; all `pytest` tests passing headlessly.

### Phase 3 — GPU Pipeline, Shaders, Procedural 3D Meshes & Eye Glow
- Consult `.agents/skills/moderngl-python-bridge/SKILL.md` first.
- Implement `meshes.py`, `shaders.py`, and `renderer.py` using `moderngl` offscreen FBOs (OpenGL 3.30 core).
- Build procedural articulated 3D crow mesh (with wing-hinge vertex weights for GPU wing flapping) + optional CC0 `.obj` loader adhering to `assets/meshes/README.md`, curved feather mesh, and smoke billboard quad.
- Implement composite dissolve shader over clean background plate, red iris bloom glow, Fresnel rim lighting, directional velocity motion blur on crows, and crimson impact pulse (with `reduced_motion` support).
- **Acceptance Criteria:** Smooth real-time GPU rendering of test dissolve, red eye glow tracking both eyes accurately, and articulated flapping 3D crows rendered via a single instanced draw call.

### Phase 4 — 3-Layer Swarm Physics, Choreography Timeline & Tests
- Implement `timeline.py` and `swarm.py` connecting the full choreography:
  - `VISIBLE -> HOLDING (0.28s) -> VANISHING (3.80s) -> INVISIBLE -> REAPPEARING (3.00s) -> VISIBLE`.
- Wire mask-based burst emission, Layer 1 crows (curl noise + depth passes near lens), Layer 2 sub-emitted fluttering feathers (drag + sway), Layer 3 dark smoke puffs, and vortex reappearance.
- Write `tests/test_timeline.py` and `tests/test_swarm.py` validating pool invariants, mask emission bounds, monotonic timing, reduced-motion behavior, and vortex convergence without GPU/webcam.
- **Acceptance Criteria:** Vanish dissolves the body in `~0.8s` and clears the screen in `~3.8s`; reappear converges smoothly in `~3.0s`; zero jagged segmentation edges; all automated tests pass in CI.

### Phase 5 — Split Virtual Camera Output & Procedural Audio
- **License Checkpoint:** Confirm `pyvirtualcam` (GPLv2) decision with the user before writing `vcam.py`.
- Implement `vcam.py` streaming the **clean, HUD-free composited frame** to OBS Virtual Camera while `hud.py` shows the local preview with minimal bottom-left prompts (`READY: join hands at chest (or V) to vanish` / `INVISIBLE: join hands (or R) to reappear`).
- Implement `audio.py` with non-blocking procedural NumPy sound synthesis (`sounddevice`) for the dark trigger whoosh, layered wing flaps, and subtle reappear chime (with optional local `.wav` overrides and mute toggle in `config.toml`).
- **Acceptance Criteria:** Virtual camera output matches the clean composited frame with **no HUD text leaked** into Zoom, Teams, or Discord; missing virtual camera driver shows a clear actionable message without crashing; audio never blocks the video thread.

### Phase 6 — Optimization, Benchmarks & Final Documentation
- Profile frame time breakdown (capture, perception, simulation, GPU render, readback, vcam) and optimize to lock **>= 30 FPS at 1280×720** (document reference hardware).
- Finalize `README.md` with setup steps, OBS Virtual Camera instructions, full dependency & license table, benchmark numbers, and known limitations.
- **Acceptance Criteria:** >= 30 FPS average at 720p during active swarm peak, clean `ruff` + `pytest` suite, and reproducible Windows setup from scratch.

---

## Start with Phase 1

Begin by implementing **Phase 1** (`config.py`, `capture.py`, `perception.py`, `hud.py`, `app.py`, and `__main__.py`). Run `uv run ruff check .` and `uv run pytest -v`, verify all Phase 1 acceptance criteria, show the results, and stop for review before moving to Phase 2.
