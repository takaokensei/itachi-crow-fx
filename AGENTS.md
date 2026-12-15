# AGENTS.md — `itachi-crow-fx`

Read this file before making any changes. It defines the non-negotiable engineering rules for AI coding agents working on `takaokensei/itachi-crow-fx`.

## Project Mission

Build a Windows-first, 100% offline, GPU-accelerated Python 3.11+ virtual webcam VFX application (`itachi-crow-fx`) that transforms a user's silhouette into dark smoke, a 3D swarm of flapping crows, and tumbling black feathers on a chest-level hand seal, then rematerializes them via a swirling vortex on repeat.

Primary documents:
- `ARCHITECTURE.md` — System dataflow, module layout, GPU pipeline, and VFX timing contract.
- `PROMPT.md` — Phased delivery roadmap, skill usage rules, and per-phase acceptance criteria.
- `config.toml` — Calibrated runtime configuration defaults.

---

## Critical Skill Translation Rule (WebGL/Three.js -> Python + ModernGL)

The installed skills under `.agents/skills/particles-physics/`, `.agents/skills/particles-lifecycle/`, and `.agents/skills/shader-effects/` use **Three.js / WebGL / TypeScript** in their examples. The same applies to `.agents/skills/particles-gpu/`, `.agents/skills/shader-fundamentals/`, and `.agents/skills/shader-art-coding/` (WebGL2 / Shadertoy-style GLSL): translate their WebGL/Three.js examples through `moderngl-python-bridge`.

- **NEVER** generate JavaScript, TypeScript, Three.js, or browser code.
- **ALWAYS** translate their physics equations, pooling structures, easing curves, and GLSL shader formulas into **Python 3.11 + NumPy + ModernGL (GLSL `#version 330 core`)**.
- **ALWAYS** read `.agents/skills/moderngl-python-bridge/SKILL.md` before writing `meshes.py`, `shaders.py`, or `renderer.py`.

**Supporting skills during development:**
- Apply `uv-package-manager` to every dependency change, lockfile update, and run command.
- Apply `python-testing-patterns` to every test in `tests/`: keep them headless and build on the fixtures in `tests/conftest.py`.
- Apply `python-performance-optimization` when profiling and optimizing hot loops (capture, perception, simulation, rendering, readback).

---

## Architecture & Separation Guardrails

1. **Strict Headless Simulation Boundary:**
   - `gesture.py`, `timeline.py`, `swarm.py`, and `config.py` MUST remain pure Python + NumPy with **zero** OpenGL, webcam (`cv2.VideoCapture`), audio device, or OS GUI dependencies.
   - All unit tests in `tests/` must execute headlessly in CI without a webcam or display.
2. **Clean Split Output Contract:**
   - `vcam.py` MUST receive only the **clean, HUD-free composited RGB frame** from `renderer.py`.
   - `hud.py` draws status prompts, countdown timers, and FPS counters **only** on a local copy for the desktop preview window. Never leak HUD text into Zoom, Teams, or Discord.
3. **Zero Network Calls at Runtime:**
   - No code inside `src/itachi_crow_fx/` may perform HTTP requests, telemetry, license checks, or cloud downloads.
   - MediaPipe `.task` / `.tflite` model files are downloaded once during setup via `scripts/download_models.py` and loaded exclusively from local disk (`models/`).
4. **Zero Per-Frame Allocations in Hot Loops:**
   - Pre-allocate NumPy structured arrays for all 3 particle layers (crows, feathers, smoke) and stream to ModernGL instance VBOs via `buffer.orphan()` + `buffer.write(...)`.
5. **Single-Slot Capture Thread:**
   - `capture.py` keeps only the latest webcam frame behind a lightweight lock/swap—never an unbounded queue.

---

## Toolchain & Verification Commands

Always use `uv` (never bare `pip install` or ad-hoc `requirements.txt`):

```powershell
# Sync environment (including pytest & ruff)
uv sync --dev

# Download official MediaPipe models once to models/
uv run python scripts/download_models.py

# Lint & format check
uv run ruff check .
uv run ruff format --check .

# Run automated headless tests
uv run pytest -v

# Run application
uv run python -m itachi_crow_fx
```

Before concluding any phase:
1. Run `uv run ruff check .` and `uv run pytest -v` and ensure both exit with status `0`.
2. Verify all acceptance criteria for the current phase in `PROMPT.md`.
3. **Stop at the end of the phase** and present results for user review before advancing.

---

## License Checkpoint (Mandatory Before Phase 5)

`pyvirtualcam` is listed under **GPLv2** (copyleft) on PyPI and is intentionally placed under `[project.optional-dependencies] vcam` in `pyproject.toml`.

- Before implementing `src/itachi_crow_fx/vcam.py` in Phase 5, **stop and explicitly confirm with the user** whether to proceed with `pyvirtualcam` (personal use or GPLv2-compatible release) or implement a permissively licensed virtual camera backend behind `vcam.py`.
- Keep all other dependencies strictly MIT, BSD, or Apache-2.0 and maintain a complete dependency + license table in `README.md`.
