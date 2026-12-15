# CLAUDE.md

Follow all project rules in [`AGENTS.md`](./AGENTS.md), the technical blueprint in [`ARCHITECTURE.md`](./ARCHITECTURE.md), and the phased implementation plan in [`PROMPT.md`](./PROMPT.md).

## Key Reminders
- **Stack:** Python 3.11+, `uv`, OpenCV, MediaPipe Tasks (local models in `models/`), NumPy, ModernGL (`#version 330 core`), `sounddevice`, `pytest`, `ruff`.
- **Skill bridge:** Translate Three.js/WebGL patterns from `.agents/skills/particles-*` and `shader-effects` using `.agents/skills/moderngl-python-bridge/SKILL.md`.
- **Validation:** Run `uv run ruff check . && uv run pytest -v` at the end of every phase, then stop for review.
- **License gate:** Confirm the `pyvirtualcam` (GPLv2) decision with the user before writing `vcam.py` in Phase 5.
