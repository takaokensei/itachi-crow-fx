"""Pre-rendered Blender Cycles VFX plate streaming and silhouette anchoring.

Loads premultiplied RGB + Alpha MP4 plates and synced erosion masks exported
from `scripts/render_blender_vfx.py` with zero OpenGL dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from itachi_crow_fx.config import resolve_path


@dataclass(frozen=True, slots=True)
class PlateFrame:
    """Single synced Blender Cycles VFX overlay frame + erosion bite-map."""

    rgb_premul: np.ndarray
    alpha_u8: np.ndarray
    erosion_f32: np.ndarray
    offset_uv: tuple[float, float]
    scale: float
    back_rgb_premul: np.ndarray | None = None
    back_alpha_u8: np.ndarray | None = None


def estimate_room_grade(
    cam_rgb: np.ndarray | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Estimate live webcam black-level floor and color-temperature tint (< 0.15ms)."""
    if cam_rgb is None or cam_rgb.size == 0:
        return (0.02, 0.02, 0.025), (1.0, 1.0, 1.0)

    sub = cam_rgb[::16, ::16, :].reshape(-1, 3).astype(np.float32)
    if sub.shape[0] < 16:
        return (0.02, 0.02, 0.025), (1.0, 1.0, 1.0)

    p5 = np.percentile(sub, 5.0, axis=0) / 255.0
    floor = np.clip(p5 * 0.75, 0.0, 0.12)

    luma = sub[:, 0] * 0.299 + sub[:, 1] * 0.587 + sub[:, 2] * 0.114
    mid_mask = (luma >= 40.0) & (luma <= 210.0)
    mid = sub[mid_mask] if np.count_nonzero(mid_mask) >= 16 else sub
    mean_rgb = np.mean(mid, axis=0)
    mean_luma = max(12.0, float(np.mean(mean_rgb)))
    tint = np.clip(mean_rgb / mean_luma, 0.88, 1.12)

    return (
        (
            max(0.0, min(0.12, float(floor[0]))),
            max(0.0, min(0.12, float(floor[1]))),
            max(0.0, min(0.12, float(floor[2]))),
        ),
        (
            max(0.88, min(1.12, float(tint[0]))),
            max(0.88, min(1.12, float(tint[1]))),
            max(0.88, min(1.12, float(tint[2]))),
        ),
    )


def compute_silhouette_anchor(
    person_mask: np.ndarray | None,
    ref_center_uv: tuple[float, float] = (0.50, 0.56),
    ref_height_norm: float = 0.72,
) -> tuple[tuple[float, float], float]:
    """Compute bounded (offset_uv, scale) aligning the VFX plate to the user's bust."""
    if person_mask is None or person_mask.size == 0:
        return (0.0, 0.0), 1.0

    step = max(1, min(person_mask.shape[0], person_mask.shape[1]) // 180)
    sub = person_mask[::step, ::step]
    ys, xs = np.nonzero(sub >= 0.5)
    if ys.size < 8:
        return (0.0, 0.0), 1.0

    sh, sw = sub.shape
    u_min = float(np.min(xs)) / max(1.0, float(sw - 1))
    u_max = float(np.max(xs)) / max(1.0, float(sw - 1))
    v_min = float(np.min(ys)) / max(1.0, float(sh - 1))
    v_max = float(np.max(ys)) / max(1.0, float(sh - 1))

    cx = 0.5 * (u_min + u_max)
    cy = 0.5 * (v_min + v_max)
    height_norm = max(0.15, v_max - v_min)

    scale = max(0.75, min(1.30, height_norm / max(0.1, float(ref_height_norm))))
    off_u = max(-0.28, min(0.28, cx - float(ref_center_uv[0])))
    off_v = max(-0.28, min(0.28, cy - float(ref_center_uv[1])))
    return (off_u, off_v), scale


class BlenderPlateClip:
    """Sequential, allocation-light video plate reader for one choreography phase."""

    def __init__(
        self,
        rgb_path: Path,
        alpha_path: Path,
        erosion_path: Path,
        *,
        back_rgb_path: Path | None = None,
        back_alpha_path: Path | None = None,
    ) -> None:
        if not rgb_path.is_file() or not alpha_path.is_file() or not erosion_path.is_file():
            raise FileNotFoundError(
                f"Missing Blender VFX plate asset(s): {rgb_path}, {alpha_path}, {erosion_path}"
            )

        with np.load(erosion_path, allow_pickle=False) as data:
            self._erosion_u8 = np.ascontiguousarray(data["erosion"], dtype=np.uint8)
            self._fps = float(np.asarray(data["fps"]).item()) if "fps" in data else 30.0
            rc = data["ref_center_uv"] if "ref_center_uv" in data else np.array([0.50, 0.56])
            self._ref_center = (float(rc[0]), float(rc[1]))
            self._ref_height = (
                float(np.asarray(data["ref_height_norm"]).item())
                if "ref_height_norm" in data
                else 0.72
            )

        self._rgb_cap = cv2.VideoCapture(str(rgb_path))
        self._alpha_cap = cv2.VideoCapture(str(alpha_path))
        if not self._rgb_cap.isOpened() or not self._alpha_cap.isOpened():
            self.close()
            raise RuntimeError(f"Failed to open Blender plate MP4s: {rgb_path}")

        self._frame_count = int(self._erosion_u8.shape[0])
        self._width = int(self._rgb_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        self._height = int(self._rgb_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

        self._rgb_buf = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        self._alpha_buf = np.zeros((self._height, self._width), dtype=np.uint8)
        self._erosion_buf = np.zeros(self._erosion_u8.shape[1:], dtype=np.float32)

        self._back_rgb_cap: cv2.VideoCapture | None = None
        self._back_alpha_cap: cv2.VideoCapture | None = None
        self._back_rgb_buf: np.ndarray | None = None
        self._back_alpha_buf: np.ndarray | None = None
        if (
            back_rgb_path is not None
            and back_alpha_path is not None
            and back_rgb_path.is_file()
            and back_alpha_path.is_file()
        ):
            b_rc = cv2.VideoCapture(str(back_rgb_path))
            b_ac = cv2.VideoCapture(str(back_alpha_path))
            if b_rc.isOpened() and b_ac.isOpened():
                self._back_rgb_cap = b_rc
                self._back_alpha_cap = b_ac
                self._back_rgb_buf = np.zeros((self._height, self._width, 3), dtype=np.uint8)
                self._back_alpha_buf = np.zeros((self._height, self._width), dtype=np.uint8)
            else:
                b_rc.release()
                b_ac.release()

        self._cursor = -1
        self._anchor_offset = (0.0, 0.0)
        self._anchor_scale = 1.0
        self._closed = False

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps(self) -> float:
        return self._fps

    def reset_for_playback(self, person_mask: np.ndarray | None) -> None:
        """Lock silhouette anchor and rewind sequential decoder cursor to frame 0."""
        self._anchor_offset, self._anchor_scale = compute_silhouette_anchor(
            person_mask,
            self._ref_center,
            self._ref_height,
        )
        if self._cursor != -1:
            self._rgb_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._alpha_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if self._back_rgb_cap is not None and self._back_alpha_cap is not None:
                self._back_rgb_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._back_alpha_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._cursor = -1

    def sample(self, elapsed_s: float) -> PlateFrame:
        """Read or reuse the synced frame matching `elapsed_s` seconds."""
        if self._closed:
            raise RuntimeError("BlenderPlateClip has been closed.")

        has_back = self._back_rgb_cap is not None and self._back_alpha_cap is not None
        idx = max(0, min(self._frame_count - 1, int(elapsed_s * self._fps)))
        if idx != self._cursor:
            if idx < self._cursor or idx - self._cursor > 6:
                self._rgb_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                self._alpha_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                if has_back:
                    assert self._back_rgb_cap is not None and self._back_alpha_cap is not None
                    self._back_rgb_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    self._back_alpha_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                self._cursor = idx - 1

            while self._cursor < idx:
                ok_r, bgr_r = self._rgb_cap.read()
                ok_a, bgr_a = self._alpha_cap.read()
                ok_br, bgr_br = self._back_rgb_cap.read() if has_back else (False, None)
                ok_ba, bgr_ba = self._back_alpha_cap.read() if has_back else (False, None)
                self._cursor += 1
                if not ok_r or not ok_a or bgr_r is None or bgr_a is None:
                    self._rgb_buf.fill(0)
                    self._alpha_buf.fill(0)
                    if self._back_rgb_buf is not None and self._back_alpha_buf is not None:
                        self._back_rgb_buf.fill(0)
                        self._back_alpha_buf.fill(0)
                    break
                if self._cursor == idx:
                    if bgr_r.shape[:2] != (self._height, self._width):
                        bgr_r = cv2.resize(bgr_r, (self._width, self._height))
                    if bgr_a.shape[:2] != (self._height, self._width):
                        bgr_a = cv2.resize(bgr_a, (self._width, self._height))
                    cv2.cvtColor(bgr_r, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
                    np.copyto(self._alpha_buf, bgr_a[:, :, 0])

                    if (
                        has_back
                        and self._back_rgb_buf is not None
                        and self._back_alpha_buf is not None
                    ):
                        if ok_br and ok_ba and bgr_br is not None and bgr_ba is not None:
                            if bgr_br.shape[:2] != (self._height, self._width):
                                bgr_br = cv2.resize(bgr_br, (self._width, self._height))
                            if bgr_ba.shape[:2] != (self._height, self._width):
                                bgr_ba = cv2.resize(bgr_ba, (self._width, self._height))
                            cv2.cvtColor(bgr_br, cv2.COLOR_BGR2RGB, dst=self._back_rgb_buf)
                            np.copyto(self._back_alpha_buf, bgr_ba[:, :, 0])
                        else:
                            self._back_rgb_buf.fill(0)
                            self._back_alpha_buf.fill(0)

        np.multiply(self._erosion_u8[idx], 1.0 / 255.0, out=self._erosion_buf, casting="unsafe")
        return PlateFrame(
            rgb_premul=self._rgb_buf,
            alpha_u8=self._alpha_buf,
            erosion_f32=self._erosion_buf,
            offset_uv=self._anchor_offset,
            scale=self._anchor_scale,
            back_rgb_premul=self._back_rgb_buf,
            back_alpha_u8=self._back_alpha_buf,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._rgb_cap.release()
            self._alpha_cap.release()
            if self._back_rgb_cap is not None:
                self._back_rgb_cap.release()
            if self._back_alpha_cap is not None:
                self._back_alpha_cap.release()


class BlenderPlateLibrary:
    """Manages vanish + reappear Blender Cycles plates with clean missing-asset fallback."""

    def __init__(self, plates_dir: str | Path, *, base_dir: Path | None = None) -> None:
        self._vanish: BlenderPlateClip | None = None
        self._reappear: BlenderPlateClip | None = None

        resolved = resolve_path(str(plates_dir), base_dir)
        if not resolved.is_dir() and base_dir is None and not Path(str(plates_dir)).is_absolute():
            repo_cand = Path(__file__).resolve().parents[2] / str(plates_dir)
            if repo_cand.is_dir():
                resolved = repo_cand

        v_files = (
            resolved / "vanish_rgb.mp4",
            resolved / "vanish_alpha.mp4",
            resolved / "vanish_erosion.npz",
        )
        r_files = (
            resolved / "reappear_rgb.mp4",
            resolved / "reappear_alpha.mp4",
            resolved / "reappear_erosion.npz",
        )
        if all(p.is_file() for p in (*v_files, *r_files)):
            self._vanish = BlenderPlateClip(
                *v_files,
                back_rgb_path=resolved / "vanish_back_rgb.mp4",
                back_alpha_path=resolved / "vanish_back_alpha.mp4",
            )
            self._reappear = BlenderPlateClip(
                *r_files,
                back_rgb_path=resolved / "reappear_back_rgb.mp4",
                back_alpha_path=resolved / "reappear_back_alpha.mp4",
            )

    @property
    def available(self) -> bool:
        return self._vanish is not None and self._reappear is not None

    def begin_vanish(self, person_mask: np.ndarray | None) -> None:
        if self._vanish is not None:
            self._vanish.reset_for_playback(person_mask)

    def begin_reappear(self, person_mask: np.ndarray | None) -> None:
        if self._reappear is not None:
            self._reappear.reset_for_playback(person_mask)

    def sample_vanish(self, elapsed_s: float) -> PlateFrame | None:
        return self._vanish.sample(elapsed_s) if self._vanish is not None else None

    def sample_reappear(self, elapsed_s: float) -> PlateFrame | None:
        return self._reappear.sample(elapsed_s) if self._reappear is not None else None

    def close(self) -> None:
        if self._vanish is not None:
            self._vanish.close()
        if self._reappear is not None:
            self._reappear.close()

    def __enter__(self) -> BlenderPlateLibrary:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
