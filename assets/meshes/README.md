# 3D Crow Meshes & Blender VAT Animations

## Active Animated VAT Asset (`crow_anim.npz`)

By default (`crow_anim_npz = "assets/meshes/crow_anim.npz"` in `config.toml`), `itachi-crow-fx` renders a **1,606-triangle animated crow** baked as a 25-frame Vertex Animation Texture (`24`-frame seamless wingbeat loop + `1` tucked emergence pose) from `assets/blender/itachi_crow.blend`.

- **Source Attribution:** ["Crow Ascend"](https://sketchfab.com/3d-models/crow-ascend-e2e6d407b18547d2a9ed37a1707042e1) by **Lahcen.el**, licensed under **CC Attribution (CC BY 4.0)**.
- **Re-baking from Blender 5.3+:** Edit `assets/blender/itachi_crow.blend` and run:
  ```powershell
  blender --background assets/blender/itachi_crow.blend --python scripts/export_crow_vat.py
  ```

## Optional Static Override & Procedural Fallback

If `crow_anim_npz = ""` (or absent), `itachi-crow-fx` falls back to either a static `.obj` set via `custom_crow_obj` or the procedural articulated crow mesh in `src/itachi_crow_fx/meshes.py`.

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
