"""Blender script to export assets/blender/itachi_crow.blend -> assets/meshes/crow_anim.npz.

Usage (headless):
    blender --background assets/blender/itachi_crow.blend --python scripts/export_crow_vat.py
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    arm = bpy.data.objects["Object_4"]
    scene = bpy.context.scene
    mesh_names = ["Object_7", "Object_8"]
    frame_indices_blender = list(range(1, 25)) + [26]

    raw_positions: list[np.ndarray] = []
    ref_indices: np.ndarray | None = None
    ref_vcount: int | None = None

    was_hidden = arm.hide_viewport
    arm.hide_viewport = False
    try:
        for f_b in frame_indices_blender:
            scene.frame_set(f_b)
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()

            frame_verts: list[tuple[float, float, float]] = []
            frame_tris: list[tuple[int, int, int]] = []
            vert_offset = 0

            for m_name in mesh_names:
                obj = bpy.data.objects[m_name]
                ev = obj.evaluated_get(deps)
                me = ev.to_mesh()
                me.calc_loop_triangles()
                mat = ev.matrix_world

                # Blender (+X fwd, +Y wingspan, +Z up) -> Engine (+X wingspan, +Y up, +Z fwd), det=+1
                for v in me.vertices:
                    pw = mat @ v.co
                    frame_verts.append((pw.y, pw.z, pw.x))

                for tri in me.loop_triangles:
                    frame_tris.append(
                        (
                            vert_offset + tri.vertices[0],
                            vert_offset + tri.vertices[1],
                            vert_offset + tri.vertices[2],
                        )
                    )
                vert_offset += len(me.vertices)
                ev.to_mesh_clear()

            pos_f = np.asarray(frame_verts, dtype=np.float32)
            tri_f = np.asarray(frame_tris, dtype=np.uint32).ravel()

            if ref_vcount is None:
                ref_vcount = pos_f.shape[0]
                ref_indices = tri_f
            else:
                if pos_f.shape[0] != ref_vcount:
                    raise RuntimeError(
                        f"Vertex count changed at frame {f_b}: {pos_f.shape[0]} vs {ref_vcount}"
                    )
                if not np.array_equal(tri_f, ref_indices):
                    raise RuntimeError(f"Triangulation changed at frame {f_b}")

            raw_positions.append(pos_f)
    finally:
        arm.hide_viewport = was_hidden

    assert ref_indices is not None
    positions = np.stack(raw_positions, axis=0)

    mid_frame = positions[9]
    center = np.array(
        [
            0.5 * (mid_frame[:, 0].min() + mid_frame[:, 0].max()),
            0.5 * (mid_frame[:, 1].min() + mid_frame[:, 1].max()),
            0.5 * (mid_frame[:, 2].min() + mid_frame[:, 2].max()),
        ],
        dtype=np.float32,
    )
    positions -= center[None, None, :]

    max_half_wingspan = float(np.max(np.abs(positions[:, :, 0])))
    positions *= 0.5 / max(1e-6, max_half_wingspan)
    positions = np.ascontiguousarray(positions, dtype=np.float32)

    tris = ref_indices.reshape(-1, 3)
    normals = np.zeros_like(positions, dtype=np.float32)
    for fi in range(positions.shape[0]):
        p = positions[fi]
        v0 = p[tris[:, 0]]
        v1 = p[tris[:, 1]]
        v2 = p[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        n_f = np.zeros_like(p, dtype=np.float32)
        for corner in range(3):
            np.add.at(n_f, tris[:, corner], fn)
        lens = np.linalg.norm(n_f, axis=1, keepdims=True)
        safe = lens[:, 0] > 1e-6
        n_f[safe] /= lens[safe]
        n_f[~safe] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        normals[fi] = n_f

    npz_path = repo_root / "assets" / "meshes" / "crow_anim.npz"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    attribution = (
        "Crow Ascend (https://sketchfab.com/3d-models/crow-ascend-e2e6d407b18547d2a9ed37a1707042e1) "
        "by Lahcen.el, licensed under CC Attribution (CC BY 4.0)."
    )
    np.savez_compressed(
        npz_path,
        positions=positions,
        normals=normals,
        indices=np.ascontiguousarray(ref_indices, dtype=np.uint32),
        loop_frames=np.int32(24),
        tuck_frame=np.int32(24),
        anim_fps=np.float32(30.0),
        attribution=np.array(attribution),
    )
    print(f"Exported {npz_path} ({positions.shape[0]} frames, {positions.shape[1]} verts).")


if __name__ == "__main__":
    main()
