# Custom 3D Crow Meshes (Optional Override)

By default, `itachi-crow-fx` generates an articulated low-poly 3D crow mesh procedurally in `src/itachi_crow_fx/meshes.py` with zero external assets.

If you want higher visual fidelity, you may drop a **CC0 / Public Domain** triangulated `.obj` mesh into this folder and set `custom_crow_obj = "assets/meshes/crow.obj"` in `config.toml`.

## Required Mesh Contract

1. **License:** CC0 / Public Domain (or MIT/Apache-2.0 with attribution noted in the root `README.md`). Never commit ripped or copyrighted assets.
2. **Coordinate System:**
   - `+Z` = forward (beak direction)
   - `+Y` = up (dorsal side)
   - `+X` / `-X` = wingspan axis (symmetric across `X = 0`)
3. **Scale & Pivot:**
   - Centered at origin `(0, 0, 0)` near the torso centroid.
   - Normalized so total wingspan fits within `[-0.5, +0.5]` on the X axis.
4. **Topology & Budget:**
   - Triangulated faces only (`f v1 v2 v3`).
   - Recommended budget: **150 to 800 triangles** to keep 70+ instanced crows smooth at 30+ FPS.
5. **Wing Articulation Weights (Automatic):**
   - `meshes.py` computes per-vertex `wing_weight` automatically from lateral distance `|x|` (`smoothstep(0.08, 0.45, abs(x))`) so the vertex shader can flap both wings naturally without requiring skeletal rigging.
