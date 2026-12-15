"""Local desktop preview window and non-intrusive HUD overlay.

All overlays are drawn strictly onto a fresh BGR copy of the frame so the
clean RGB output remains untouched for the virtual camera contract.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from itachi_crow_fx.perception import IrisCenters


@dataclass(frozen=True, slots=True)
class HudState:
    """Snapshot of status indicators rendered only to the local preview window."""

    fps: float = 0.0
    state_label: str = "READY"
    status_hint: str = "B: Capture BG | D: Mask Debug | H: HUD | Q: Quit"
    show_hud: bool = True
    show_fps: bool = True
    debug_mask_overlay: bool = False
    has_background_plate: bool = False
    bg_countdown_s: float | None = None
    bg_capture_progress: tuple[int, int] | None = None
    banner_message: str | None = None
    hands_detected: int = 0
    iris_centers: IrisCenters | None = None
    hold_progress: float = 0.0
    monochrome_mode: bool = False
    active_particles: int = 0
    vcam_active: bool = False
    audio_muted: bool = False


def _blend_panel(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    color: tuple[int, int, int] = (14, 15, 20),
    alpha: float = 0.68,
    border_color: tuple[int, int, int] | None = (62, 66, 80),
) -> None:
    """Blend a translucent dark rectangle onto canvas in-place."""
    h, w = canvas.shape[:2]
    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(w, x2)
    cy2 = min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    roi = canvas[cy1:cy2, cx1:cx2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    if border_color is not None:
        cv2.rectangle(canvas, (cx1, cy1), (cx2 - 1, cy2 - 1), border_color, 1, cv2.LINE_AA)


def _draw_mask_debug_overlay(
    canvas: np.ndarray,
    person_mask: np.ndarray,
    hands: Sequence[list[dict[str, float]]] | None,
    iris_centers: IrisCenters | None,
) -> None:
    """Visualize feathered person mask, soft boundary band, and tracked landmarks."""
    h, w = canvas.shape[:2]
    if person_mask.shape[:2] != (h, w):
        mask = cv2.resize(person_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        mask = person_mask

    # Subtle crimson tint over foreground silhouette and cyan highlight on soft edges.
    tint = canvas.astype(np.float32)
    fg = np.clip(mask, 0.0, 1.0)[:, :, None]
    crimson = np.array([30.0, 24.0, 190.0], dtype=np.float32)
    tint = tint * (1.0 - 0.30 * fg) + crimson * (0.30 * fg)

    edge_band = ((mask > 0.12) & (mask < 0.88))[:, :, None].astype(np.float32)
    cyan = np.array([235.0, 220.0, 60.0], dtype=np.float32)
    tint = tint * (1.0 - 0.55 * edge_band) + cyan * (0.55 * edge_band)
    canvas[:] = np.clip(tint, 0.0, 255.0).astype(np.uint8)

    if hands:
        for hand in hands:
            for lm in hand:
                px = int(np.clip(lm["x"], 0.0, 1.0) * (w - 1))
                py = int(np.clip(lm["y"], 0.0, 1.0) * (h - 1))
                cv2.circle(canvas, (px, py), 3, (90, 235, 255), -1, cv2.LINE_AA)
            if len(hand) > 9:
                wrist = (
                    int(np.clip(hand[0]["x"], 0.0, 1.0) * (w - 1)),
                    int(np.clip(hand[0]["y"], 0.0, 1.0) * (h - 1)),
                )
                mid_mcp = (
                    int(np.clip(hand[9]["x"], 0.0, 1.0) * (w - 1)),
                    int(np.clip(hand[9]["y"], 0.0, 1.0) * (h - 1)),
                )
                cv2.circle(canvas, wrist, 6, (40, 220, 120), 2, cv2.LINE_AA)
                cv2.circle(canvas, mid_mcp, 6, (40, 180, 255), 2, cv2.LINE_AA)

    if iris_centers is not None:
        for pt in (iris_centers.left_xy, iris_centers.right_xy):
            if pt is None:
                continue
            ix = int(np.clip(pt[0], 0.0, 1.0) * (w - 1))
            iy = int(np.clip(pt[1], 0.0, 1.0) * (h - 1))
            cv2.circle(canvas, (ix, iy), 8, (40, 40, 245), 2, cv2.LINE_AA)
            cv2.circle(canvas, (ix, iy), 2, (160, 160, 255), -1, cv2.LINE_AA)


def _draw_bg_capture_overlay(canvas: np.ndarray, hud_state: HudState) -> None:
    """Draw centered countdown or frame-stacking progress during B capture."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if hud_state.bg_countdown_s is not None:
        seconds_left = max(1, math.ceil(hud_state.bg_countdown_s))
        box_w, box_h = 460, 110
        x1 = (w - box_w) // 2
        y1 = (h - box_h) // 2
        _blend_panel(canvas, x1, y1, x1 + box_w, y1 + box_h, alpha=0.82, border_color=(60, 60, 210))
        title = "STEP OUT OF FRAME"
        sub = f"Capturing room plate in {seconds_left}..."
        cv2.putText(canvas, title, (x1 + 78, y1 + 45), font, 0.85, (230, 230, 240), 2, cv2.LINE_AA)
        cv2.putText(canvas, sub, (x1 + 88, y1 + 82), font, 0.65, (120, 140, 245), 2, cv2.LINE_AA)
        return

    if hud_state.bg_capture_progress is not None:
        collected, total = hud_state.bg_capture_progress
        box_w, box_h = 460, 106
        x1 = (w - box_w) // 2
        y1 = (h - box_h) // 2
        _blend_panel(
            canvas, x1, y1, x1 + box_w, y1 + box_h, alpha=0.82, border_color=(80, 190, 120)
        )
        label = f"Capturing background plate... {collected}/{total}"
        cv2.putText(canvas, label, (x1 + 36, y1 + 44), font, 0.68, (235, 240, 235), 2, cv2.LINE_AA)

        bar_x1, bar_y1 = x1 + 36, y1 + 66
        bar_w, bar_h = box_w - 72, 16
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (65, 70, 80), 1)
        frac = 0.0 if total <= 0 else min(1.0, max(0.0, collected / total))
        fill_w = int(bar_w * frac)
        if fill_w > 0:
            cv2.rectangle(
                canvas,
                (bar_x1 + 1, bar_y1 + 1),
                (bar_x1 + fill_w - 1, bar_y1 + bar_h - 1),
                (85, 210, 130),
                -1,
            )


def compose_preview_frame(
    clean_rgb: np.ndarray,
    hud_state: HudState,
    *,
    person_mask: np.ndarray | None = None,
    hands: Sequence[list[dict[str, float]]] | None = None,
) -> np.ndarray:
    """Render a local BGR preview copy without mutating clean_rgb."""
    canvas = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if hud_state.debug_mask_overlay and person_mask is not None:
        _draw_mask_debug_overlay(canvas, person_mask, hands, hud_state.iris_centers)

    _draw_bg_capture_overlay(canvas, hud_state)

    if not hud_state.show_hud:
        return canvas

    # Top-left status pill
    bg_badge = "BG: READY" if hud_state.has_background_plate else "BG: NOT SET (press B)"
    vcam_badge = "VCAM: ON" if hud_state.vcam_active else "VCAM: OFF"
    top_text = (
        f"{hud_state.state_label}  |  {bg_badge}  |  {vcam_badge}  |  "
        f"Hands: {hud_state.hands_detected}"
    )
    if hud_state.audio_muted:
        top_text += "  |  SFX: MUTE"
    if hud_state.monochrome_mode:
        top_text += "  |  MONO"
    if hud_state.debug_mask_overlay:
        top_text += f"  |  MASK DEBUG ({hud_state.active_particles} pts)"
    (tw, th), _ = cv2.getTextSize(top_text, font, 0.52, 1)
    _blend_panel(canvas, 14, 14, 28 + tw + 14, 24 + th + 14)
    cv2.putText(canvas, top_text, (24, 24 + th), font, 0.52, (235, 236, 242), 1, cv2.LINE_AA)

    # Anticipation hold progress bar while chest seal is held
    if hud_state.hold_progress > 0.01:
        bar_x1, bar_y1 = 14, 24 + th + 20
        bar_w, bar_h = 220, 8
        _blend_panel(canvas, bar_x1, bar_y1, bar_x1 + bar_w, bar_y1 + bar_h, alpha=0.75)
        fill = max(2, int((bar_w - 2) * min(1.0, hud_state.hold_progress)))
        cv2.rectangle(
            canvas,
            (bar_x1 + 1, bar_y1 + 1),
            (bar_x1 + fill, bar_y1 + bar_h - 1),
            (55, 55, 230),
            -1,
        )

    # Top-right FPS pill
    if hud_state.show_fps:
        fps_text = f"{hud_state.fps:4.1f} FPS"
        (fw, fh), _ = cv2.getTextSize(fps_text, font, 0.54, 1)
        box_x1 = max(14, w - fw - 38)
        _blend_panel(canvas, box_x1, 14, w - 14, 24 + fh + 14)
        fps_color = (95, 225, 140) if hud_state.fps >= 28.0 else (90, 195, 245)
        cv2.putText(canvas, fps_text, (box_x1 + 12, 24 + fh), font, 0.54, fps_color, 1, cv2.LINE_AA)

    # Optional top-center transient banner
    if hud_state.banner_message:
        (bw, bh), _ = cv2.getTextSize(hud_state.banner_message, font, 0.56, 1)
        bx1 = max(14, (w - bw) // 2 - 14)
        bx2 = min(w - 14, bx1 + bw + 28)
        _blend_panel(canvas, bx1, 56, bx2, 66 + bh + 12, border_color=(70, 70, 210))
        cv2.putText(
            canvas,
            hud_state.banner_message,
            (bx1 + 14, 64 + bh),
            font,
            0.56,
            (240, 240, 248),
            1,
            cv2.LINE_AA,
        )

    # Bottom-left minimal control hint
    (hw, hh), _ = cv2.getTextSize(hud_state.status_hint, font, 0.50, 1)
    _blend_panel(canvas, 14, max(14, h - hh - 30), min(w - 14, 38 + hw), h - 14)
    cv2.putText(
        canvas,
        hud_state.status_hint,
        (24, h - 22),
        font,
        0.50,
        (215, 218, 228),
        1,
        cv2.LINE_AA,
    )

    return canvas


class PreviewWindow:
    """Thin wrapper over OpenCV HighGUI window for local preview display."""

    def __init__(self, title: str, width: int, height: int) -> None:
        self._title = title
        self._closed = False
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, width, height)

    def show(self, bgr_frame: np.ndarray) -> None:
        if not self._closed:
            cv2.imshow(self._title, bgr_frame)

    def poll_key(self) -> int:
        return cv2.waitKey(1) & 0xFF

    def is_closed(self) -> bool:
        if self._closed:
            return True
        try:
            visible = cv2.getWindowProperty(self._title, cv2.WND_PROP_VISIBLE)
            return visible < 1
        except cv2.error:
            return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(cv2.error):
            cv2.destroyWindow(self._title)
