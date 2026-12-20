"""Temporal video CV: broadcast sequence simulator, scene-cut detection, Kalman tracking & optical-flow gating."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN, PinholeCamera, estimate_height_from_reference
from cv_metrology.pipeline import (
    FrameMeasurement,
    MetrologyPipeline,
    PipelineConfig,
    _find_ball_candidate,
)
from cv_metrology.simulator import _apply_jpeg_roundtrip, _make_turf_background


BroadcastPhase = Literal["wide_pre", "zoom_pan", "waggle", "address", "impact", "tracer_post"]


@dataclass
class BroadcastFrameMeta:
    frame_index: int
    segment_id: int
    phase: BroadcastPhase
    is_address_clean: bool
    ball_diam_px: float


@dataclass
class BroadcastSequence:
    frames_bgr: list[np.ndarray]
    meta: list[BroadcastFrameMeta]
    true_tee_height_in: float
    elevation_deg: float
    cut_indices: list[int]
    address_range: tuple[int, int]
    width: int
    height: int


def _make_wide_fairway_bg(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Distinct sky + distant fairway + scorebug scene simulating wide pre-shot broadcast camera."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    horizon = height * 0.42
    sky_t = np.clip(yy / max(1.0, horizon), 0.0, 1.0)
    sky_bgr = np.stack(
        [
            225.0 - 35.0 * sky_t,
            188.0 - 20.0 * sky_t,
            125.0 + 30.0 * sky_t,
        ],
        axis=-1,
    )
    # Soft white clouds in upper sky
    cloud = np.exp(-((yy - height * 0.18) ** 2) / (height * 0.02)) * np.exp(
        -((xx - width * 0.35) ** 2) / (width * 0.09)
    )
    sky_bgr = np.clip(sky_bgr + 45.0 * cloud[..., None], 0, 255)

    # Fairway + tree line below horizon
    fw_t = np.clip((yy - horizon) / max(1.0, height - horizon), 0.0, 1.0)
    fw_bgr = np.stack(
        [
            48.0 - 12.0 * fw_t,
            128.0 - 28.0 * fw_t,
            72.0 - 18.0 * fw_t,
        ],
        axis=-1,
    )
    canvas = np.where((yy < horizon)[..., None], sky_bgr, fw_bgr)
    # Tiny distant trees band
    tree_h = horizon + 6.0 * np.sin(xx * 0.08) + 4.0 * np.sin(xx * 0.21)
    tree_mask = (yy >= horizon - 14.0) & (yy <= tree_h)
    canvas[tree_mask] = np.array([34.0, 68.0, 42.0], dtype=np.float32)

    # Dark lower-left TV scorebug graphic bar
    canvas[int(height * 0.84) : int(height * 0.94), int(width * 0.04) : int(width * 0.42)] = np.array(
        [48.0, 32.0, 24.0], dtype=np.float32
    )
    canvas += rng.normal(0.0, 2.2, size=canvas.shape).astype(np.float32)
    return np.clip(canvas, 0, 255).astype(np.float32)


def _make_tracer_sky_bg(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Distinct bright blue sky/horizon scene simulating post-impact ball-tracer shot."""
    yy, _ = np.mgrid[0:height, 0:width].astype(np.float32)
    t = yy / float(height)
    canvas = np.stack(
        [
            238.0 - 48.0 * t,
            175.0 - 30.0 * t,
            88.0 + 38.0 * t,
        ],
        axis=-1,
    )
    horizon = int(height * 0.78)
    canvas[horizon:, :] = np.array([42.0, 82.0, 52.0], dtype=np.float32)
    canvas += rng.normal(0.0, 2.0, size=canvas.shape).astype(np.float32)
    return np.clip(canvas, 0, 255).astype(np.float32)


def _render_tee_frame_fast(
    bg_base: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
    ball_cx: float,
    ball_cy: float,
    ball_radius: float,
    exposed_px: float,
    grass_occ_px: float,
    add_club_occ: bool,
    add_glove_distractor: bool,
    blur_k: int,
    jpeg_q: int,
    rng: np.random.Generator,
    draw_ball: bool = True,
) -> np.ndarray:
    height, width = bg_base.shape[:2]
    canvas = bg_base.copy()

    ball_bottom_y = ball_cy + ball_radius
    true_turf_y = ball_bottom_y + exposed_px
    visible_turf_y = true_turf_y - grass_occ_px

    # Foreground turf strip darkening
    fg_alpha = np.clip((yy - (visible_turf_y - 2.0)) / 5.0, 0.0, 1.0)[..., None]
    fg_tint = np.array([38.0, 102.0, 48.0], dtype=np.float32)
    canvas = canvas * (1.0 - 0.34 * fg_alpha) + fg_tint * (0.34 * fg_alpha)

    # Soft contact shadow
    sh_dx = (xx - ball_cx) / max(1.0, ball_radius * 1.15)
    sh_dy = (yy - (visible_turf_y + 2.0)) / max(1.0, ball_radius * 0.25)
    sh_mask = np.exp(-1.8 * (sh_dx**2 + sh_dy**2))
    canvas *= 1.0 - 0.20 * sh_mask[..., None]

    # Wooden tee peg
    tee_half_w = max(1.25, ball_radius * 0.17)
    x_alpha = np.clip(0.5 - (np.abs(xx - ball_cx) - tee_half_w), 0.0, 1.0)
    y_top_alpha = np.clip(yy - (ball_bottom_y - 1.5), 0.0, 1.0)
    y_bot_alpha = np.clip((true_turf_y + 0.5) - yy, 0.0, 1.0)
    tee_alpha = x_alpha * y_top_alpha * y_bot_alpha
    u_tee = np.clip((xx - ball_cx) / max(1e-3, tee_half_w), -1.0, 1.0)
    cyl = 0.78 + 0.28 * np.sqrt(np.clip(1.0 - u_tee**2, 0.0, 1.0))
    tee_bgr = np.stack([92.0 * cyl, 162.0 * cyl, 218.0 * cyl], axis=-1)
    canvas = canvas * (1.0 - tee_alpha[..., None]) + tee_bgr * tee_alpha[..., None]

    # Optional foreground grass blades
    if grass_occ_px > 0.2:
        blade_top = visible_turf_y + 0.7 * np.sin(xx * 0.9 + 0.4)
        blade_mask = np.clip(yy - (blade_top - 0.5), 0.0, 1.0)
        corridor = (np.abs(xx - ball_cx) < max(4.0, ball_radius * 1.8)).astype(np.float32)
        b_alpha = blade_mask * corridor * (yy <= true_turf_y + 2.0)
        canvas = canvas * (1.0 - b_alpha[..., None]) + np.array([34.0, 108.0, 44.0], dtype=np.float32) * b_alpha[..., None]

    # Golf ball (if still on tee or inside frame)
    if draw_ball and (-ball_radius < ball_cx < width + ball_radius) and (-ball_radius < ball_cy < height + ball_radius):
        dist = np.sqrt((xx - ball_cx) ** 2 + (yy - ball_cy) ** 2)
        ball_alpha = np.clip(0.5 - (dist - ball_radius), 0.0, 1.0)
        nx = np.clip((xx - ball_cx) / max(1e-3, ball_radius), -1.0, 1.0)
        ny = np.clip((yy - ball_cy) / max(1e-3, ball_radius), -1.0, 1.0)
        nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))
        lambert = np.clip(nx * (-0.35) + ny * (-0.45) + nz * 0.82, 0.0, 1.0)
        intensity = 166.0 + 80.0 * lambert - np.clip(ny * 0.4, 0.0, 1.0) * 18.0
        ball_gray = np.clip(intensity + 2.5 * np.sin(xx * 1.4) * np.sin(yy * 1.4), 150.0, 253.0)
        ball_bgr = np.stack([ball_gray * 0.99, ball_gray, ball_gray], axis=-1)
        canvas = canvas * (1.0 - ball_alpha[..., None]) + ball_bgr * ball_alpha[..., None]

    # Optional white-glove distractor flashing off to the side during waggle
    if add_glove_distractor:
        gcx = ball_cx + float(rng.choice([-1.0, 1.0])) * ball_radius * float(rng.uniform(2.6, 3.8))
        gcy = ball_cy + float(rng.uniform(-ball_radius * 1.8, -ball_radius * 0.6))
        gr = ball_radius * 0.68
        g_mask = np.clip(0.5 - (np.sqrt((xx - gcx) ** 2 + (yy - gcy) ** 2) - gr), 0.0, 1.0)
        canvas = canvas * (1.0 - g_mask[..., None]) + np.array([232.0, 236.0, 238.0], dtype=np.float32) * g_mask[..., None]

    # Optional clubhead occluding tee or ball during waggle / downswing
    if add_club_occ:
        oc_x0 = ball_cx + float(rng.uniform(-ball_radius * 0.3, ball_radius * 0.6))
        oc_mask = (
            (np.abs(xx - oc_x0) < ball_radius * 0.65)
            & (yy > ball_cy - ball_radius * 0.25)
            & (yy < true_turf_y + ball_radius * 0.7)
        )
        canvas[oc_mask] = canvas[oc_mask] * 0.22 + np.array([30.0, 34.0, 38.0], dtype=np.float32) * 0.78

    canvas += rng.normal(0.0, 2.4, size=canvas.shape).astype(np.float32)
    img = np.clip(canvas, 0, 255).astype(np.uint8)

    if blur_k >= 3:
        k = blur_k if blur_k % 2 == 1 else blur_k + 1
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    else:
        img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.35, 0.75)))

    return _apply_jpeg_roundtrip(img, quality=jpeg_q)


def generate_broadcast_sequence(
    true_tee_height_in: float = 1.75,
    target_ball_diam_px: float = 36.0,
    elevation_deg: float = 12.0,
    grass_occlusion_in: float = 0.0,
    width: int = 480,
    height: int = 270,
    seed: int = 42,
) -> BroadcastSequence:
    """
    Generate an uncut 120-frame (4.0s @ 30fps) synthetic broadcast drive clip.

    Phases:
      0..21:   wide_pre      (sky + distant fairway + scorebug)
      22..36:  zoom_pan      (HARD CUT -> camera zooms 16 -> target_diam & pans into place)
      37..51:  waggle        (clubhead occlusions + white-glove distractor flash)
      52..87:  address       (36 stationary pre-impact frames, 2-3 random mild-blur breeze frames)
      88..103: impact        (swing blur + ball launches rapidly off tee)
      104..119: tracer_post  (HARD CUT -> blue sky tracer shot)
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    wide_bg = _make_wide_fairway_bg(width, height, rng)
    tee_bg = _make_turf_background(width, height, rng)
    tracer_bg = _make_tracer_sky_bg(width, height, rng)

    base_cx = width * 0.5 + float(rng.uniform(-18.0, 18.0))
    base_cy = height * 0.43 + float(rng.uniform(-8.0, 8.0))

    distance_m = 10.0
    distance_in = (distance_m * 1000.0) / 25.4
    cos_t = np.cos(np.deg2rad(elevation_deg))

    frames: list[np.ndarray] = []
    meta: list[BroadcastFrameMeta] = []

    # Occasional breeze/mild-blur frames inside the address window
    address_blur_indices = set(rng.choice(np.arange(54, 86), size=3, replace=False).tolist())

    for idx in range(120):
        jpeg_q = int(rng.integers(64, 89))
        if idx < 22:
            # Segment 0: Wide pre-shot with slight pan
            shift = int(round((idx - 11) * 0.4))
            img = np.roll(wide_bg, shift, axis=1)
            img = np.clip(img + rng.normal(0.0, 1.5, size=img.shape), 0, 255).astype(np.uint8)
            frames.append(_apply_jpeg_roundtrip(img, quality=jpeg_q))
            meta.append(BroadcastFrameMeta(idx, 0, "wide_pre", False, 0.0))

        elif idx < 37:
            # Segment 1: Zoom-in & pan settling onto the tee box
            t = (idx - 22) / 14.0
            d_px = 16.0 + t * (target_ball_diam_px - 16.0)
            pan_dx = (1.0 - t) * (-32.0)
            px_per_in = d_px / GOLF_BALL_DIAMETER_IN
            cam = PinholeCamera(focal_px=px_per_in * distance_in, distance_m=distance_m, elevation_deg=elevation_deg)
            img = _render_tee_frame_fast(
                tee_bg, yy, xx,
                ball_cx=base_cx + pan_dx,
                ball_cy=base_cy + (1.0 - t) * 10.0,
                ball_radius=d_px / 2.0,
                exposed_px=cam.vertical_length_px(true_tee_height_in),
                grass_occ_px=cam.vertical_length_px(grass_occlusion_in),
                add_club_occ=False,
                add_glove_distractor=False,
                blur_k=5 if t < 0.7 else 3,
                jpeg_q=jpeg_q,
                rng=rng,
            )
            frames.append(img)
            meta.append(BroadcastFrameMeta(idx, 1, "zoom_pan", False, float(d_px)))

        elif idx < 52:
            # Segment 1: Waggle (clubhead occlusion & flashing white glove)
            d_px = target_ball_diam_px
            px_per_in = d_px / GOLF_BALL_DIAMETER_IN
            cam = PinholeCamera(focal_px=px_per_in * distance_in, distance_m=distance_m, elevation_deg=elevation_deg)
            w_club = (idx % 3 == 0) or (idx in {41, 42, 47})
            w_glove = idx in {39, 40, 44, 45, 48}
            img = _render_tee_frame_fast(
                tee_bg, yy, xx,
                ball_cx=base_cx + float(rng.normal(0.0, 0.5)),
                ball_cy=base_cy + float(rng.normal(0.0, 0.5)),
                ball_radius=d_px / 2.0,
                exposed_px=cam.vertical_length_px(true_tee_height_in),
                grass_occ_px=cam.vertical_length_px(grass_occlusion_in),
                add_club_occ=w_club,
                add_glove_distractor=w_glove,
                blur_k=5 if w_club else 0,
                jpeg_q=jpeg_q,
                rng=rng,
            )
            frames.append(img)
            meta.append(BroadcastFrameMeta(idx, 1, "waggle", False, float(d_px)))

        elif idx < 88:
            # Segment 1: Golden Pre-Impact Address Window (stationary)
            d_px = target_ball_diam_px
            px_per_in = d_px / GOLF_BALL_DIAMETER_IN
            cam = PinholeCamera(focal_px=px_per_in * distance_in, distance_m=distance_m, elevation_deg=elevation_deg)
            is_breeze_blur = idx in address_blur_indices
            img = _render_tee_frame_fast(
                tee_bg, yy, xx,
                ball_cx=base_cx + float(rng.normal(0.0, 0.45)),
                ball_cy=base_cy + float(rng.normal(0.0, 0.45)),
                ball_radius=d_px / 2.0,
                exposed_px=cam.vertical_length_px(true_tee_height_in),
                grass_occ_px=cam.vertical_length_px(grass_occlusion_in),
                add_club_occ=False,
                add_glove_distractor=False,
                blur_k=7 if is_breeze_blur else 0,
                jpeg_q=jpeg_q,
                rng=rng,
            )
            frames.append(img)
            meta.append(BroadcastFrameMeta(idx, 1, "address", (not is_breeze_blur), float(d_px)))

        elif idx < 104:
            # Segment 1: Downswing & Impact Launch
            d_px = target_ball_diam_px
            px_per_in = d_px / GOLF_BALL_DIAMETER_IN
            cam = PinholeCamera(focal_px=px_per_in * distance_in, distance_m=distance_m, elevation_deg=elevation_deg)
            step = idx - 88
            # Ball stays on tee for first 2 frames (heavy swing blur/club), then rockets up-right
            if step <= 2:
                bx, by = base_cx + step * 3.0, base_cy - step * 2.5
                draw_ball = True
                club = True
            else:
                bx = base_cx + (step - 1) * 18.0
                by = base_cy - (step - 1) * 15.0
                draw_ball = bx < width + 20 and by > -20
                club = step < 6
            img = _render_tee_frame_fast(
                tee_bg, yy, xx,
                ball_cx=bx,
                ball_cy=by,
                ball_radius=d_px / 2.0,
                exposed_px=cam.vertical_length_px(true_tee_height_in),
                grass_occ_px=cam.vertical_length_px(grass_occlusion_in),
                add_club_occ=club,
                add_glove_distractor=False,
                blur_k=11,
                jpeg_q=jpeg_q,
                rng=rng,
                draw_ball=draw_ball,
            )
            frames.append(img)
            meta.append(BroadcastFrameMeta(idx, 1, "impact", False, float(d_px)))

        else:
            # Segment 2: Post-impact sky tracer shot
            step = idx - 104
            img = tracer_bg.copy()
            dot_x = int(width * 0.28 + step * 8.0)
            dot_y = int(height * 0.68 - step * 6.5)
            cv2.circle(img, (dot_x, dot_y), 3, (250, 250, 255), -1)
            img = np.clip(img, 0, 255).astype(np.uint8)
            frames.append(_apply_jpeg_roundtrip(img, quality=jpeg_q))
            meta.append(BroadcastFrameMeta(idx, 2, "tracer_post", False, 0.0))

    _ = cos_t  # retained explicitly via PinholeCamera
    return BroadcastSequence(
        frames_bgr=frames,
        meta=meta,
        true_tee_height_in=true_tee_height_in,
        elevation_deg=elevation_deg,
        cut_indices=[22, 104],
        address_range=(52, 87),
        width=width,
        height=height,
    )


def compute_cut_scores(frames_bgr: list[np.ndarray]) -> np.ndarray:
    """Compute HSV (H, S) Bhattacharyya histogram distance between consecutive frames."""
    if len(frames_bgr) <= 1:
        return np.zeros(len(frames_bgr), dtype=np.float64)

    hists: list[np.ndarray] = []
    for img in frames_bgr:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        hists.append(h)

    scores = np.zeros(len(frames_bgr), dtype=np.float64)
    for i in range(1, len(frames_bgr)):
        scores[i] = float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA))
    return scores


def detect_scene_cuts(
    frames_bgr: list[np.ndarray],
    threshold: float = 0.42,
    min_gap: int = 5,
) -> tuple[list[int], np.ndarray]:
    """Flag hard broadcast shot boundaries via Bhattacharyya distance spikes with NMS."""
    scores = compute_cut_scores(frames_bgr)
    cuts: list[int] = []
    for i in range(1, len(scores)):
        if scores[i] > threshold:
            if cuts and (i - cuts[-1]) < min_gap:
                if scores[i] > scores[cuts[-1]]:
                    cuts[-1] = i
            else:
                cuts.append(i)
    return cuts, scores


class KalmanBallTracker:
    """5-state constant-velocity linear Kalman filter: [cx, cy, vx, vy, diam]."""

    def __init__(self, max_jump_px: float = 18.0, process_var: float = 0.35, meas_var: float = 1.6) -> None:
        self.max_jump_px = max_jump_px
        self.process_var = process_var
        self.meas_var = meas_var
        self.x: Optional[np.ndarray] = None  # (5,)
        self.P: Optional[np.ndarray] = None  # (5, 5)
        self.missed: int = 0
        self.hits: int = 0
        self.F = np.array(
            [
                [1, 0, 1, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        self.Q = np.eye(5, dtype=np.float64) * process_var
        self.Q[2, 2] *= 1.5
        self.Q[3, 3] *= 1.5
        self.R = np.diag([meas_var, meas_var, meas_var * 2.0])

    def step(
        self,
        measurement: Optional[tuple[float, float, float]],
    ) -> tuple[bool, float, Optional[tuple[float, float, float]]]:
        """
        Update tracker with (cx, cy, diam) or None.

        Returns (associated_ok, speed_px_per_frame, state_cx_cy_d).
        """
        if self.x is None:
            if measurement is None:
                return False, 0.0, None
            cx, cy, d = measurement
            self.x = np.array([cx, cy, 0.0, 0.0, d], dtype=np.float64)
            self.P = np.eye(5, dtype=np.float64) * 5.0
            self.hits = 1
            self.missed = 0
            return True, 0.0, (cx, cy, d)

        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        associated = False
        if measurement is not None:
            cx, cy, d = measurement
            dist = float(np.hypot(cx - x_pred[0], cy - x_pred[1]))
            # Gate sudden distractor jumps (e.g., flashing white glove)
            if dist <= self.max_jump_px:
                z = np.array([cx, cy, d], dtype=np.float64)
                y = z - (self.H @ x_pred)
                S = self.H @ P_pred @ self.H.T + self.R
                K = P_pred @ self.H.T @ np.linalg.inv(S)
                self.x = x_pred + K @ y
                self.P = (np.eye(5) - K @ self.H) @ P_pred
                self.missed = 0
                self.hits += 1
                associated = True
            else:
                self.x = x_pred
                self.P = P_pred
                self.missed += 1
        else:
            self.x = x_pred
            self.P = P_pred
            self.missed += 1

        speed = float(np.hypot(self.x[2], self.x[3]))
        return associated, speed, (float(self.x[0]), float(self.x[1]), float(self.x[4]))


def compute_roi_flow_mag(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> float:
    """Compute 75th-percentile Farneback optical flow magnitude inside the ball+tee ROI."""
    h_img, w_img = prev_gray.shape[:2]
    bx, by, bw, bh = bbox
    pad_x = max(14, bw)
    pad_top = max(10, int(bh * 0.7))
    pad_bot = max(24, int(bh * 1.9))
    x0 = max(0, bx - pad_x)
    y0 = max(0, by - pad_top)
    x1 = min(w_img, bx + bw + pad_x)
    y1 = min(h_img, by + bh + pad_bot)

    p_roi = prev_gray[y0:y1, x0:x1]
    c_roi = curr_gray[y0:y1, x0:x1]
    if p_roi.shape[0] < 12 or p_roi.shape[1] < 12:
        return 0.0

    flow = cv2.calcOpticalFlowFarneback(
        p_roi, c_roi, None,
        pyr_scale=0.5, levels=2, winsize=9, iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
    )
    mag = np.hypot(flow[..., 0], flow[..., 1])
    return float(np.percentile(mag, 75))


class VideoMetrologyConfig(BaseModel):
    cut_threshold: float = 0.42
    min_zoom_px: float = 20.0
    max_flow_px: float = 0.55
    max_track_speed_px: float = 1.6
    max_jump_px: float = 18.0
    pipeline_config: PipelineConfig = Field(default_factory=PipelineConfig)


class VideoMetrologyResult(BaseModel):
    height_in: Optional[float] = None
    height_mm: Optional[float] = None
    ci_95_lo_in: Optional[float] = None
    ci_95_hi_in: Optional[float] = None
    selected_frames: int = 0
    total_frames: int = 0
    detected_cuts: list[int] = Field(default_factory=list)
    selected_segment_range: tuple[int, int] = (0, 0)
    impact_frame: Optional[int] = None
    p50_latency_ms: float = 0.0
    cut_scores: list[float] = Field(default_factory=list)
    flow_mags: list[float] = Field(default_factory=list)
    track_speeds: list[float] = Field(default_factory=list)
    quality_scores: list[float] = Field(default_factory=list)
    selected_mask: list[bool] = Field(default_factory=list)
    per_frame_heights: list[Optional[float]] = Field(default_factory=list)


class VideoMetrologyProcessor:
    """End-to-end uncut broadcast video pipeline: Cuts -> Kalman -> Optical Flow -> Gate -> Median."""

    def __init__(self, config: VideoMetrologyConfig | None = None) -> None:
        self.config = config or VideoMetrologyConfig()
        self.frame_pipe = MetrologyPipeline(self.config.pipeline_config)

    def _split_segments(self, n_frames: int, cuts: list[int]) -> list[tuple[int, int]]:
        bounds = [0] + [c for c in cuts if 0 < c < n_frames] + [n_frames]
        return [(bounds[i], bounds[i + 1] - 1) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]

    def _select_tee_segment(
        self,
        frames_bgr: list[np.ndarray],
        segments: list[tuple[int, int]],
    ) -> tuple[int, int]:
        """Pick the camera segment containing the highest count of strong circular ball detections."""
        best_seg = segments[0]
        best_score = -1
        for s0, s1 in segments:
            # Sample up to 20 evenly spaced frames per segment for fast triage
            step = max(1, (s1 - s0 + 1) // 20)
            hits = 0
            for idx in range(s0, s1 + 1, step):
                bbox, circ = _find_ball_candidate(frames_bgr[idx], min_diam_px=self.config.min_zoom_px * 0.75)
                if bbox is not None and circ >= 0.78 and max(bbox[2], bbox[3]) >= self.config.min_zoom_px:
                    hits += 1
            if hits > best_score:
                best_score = hits
                best_seg = (s0, s1)
        return best_seg

    def process_sequence(self, frames_bgr: list[np.ndarray]) -> VideoMetrologyResult:
        n = len(frames_bgr)
        if n == 0:
            return VideoMetrologyResult()

        t_total_start = time.perf_counter()
        cuts, cut_scores = detect_scene_cuts(frames_bgr, threshold=self.config.cut_threshold)
        segments = self._split_segments(n, cuts)
        seg_start, seg_end = self._select_tee_segment(frames_bgr, segments)

        tracker = KalmanBallTracker(max_jump_px=self.config.max_jump_px)
        grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in frames_bgr]

        flow_mags = [0.0] * n
        track_speeds = [0.0] * n
        quality_scores = [0.0] * n
        selected_mask = [False] * n
        per_frame_heights: list[Optional[float]] = [None] * n
        impact_frame: Optional[int] = None
        seen_stationary_count = 0

        latencies_ms: list[float] = []
        selected_heights: list[float] = []

        for idx in range(seg_start, seg_end + 1):
            t0 = time.perf_counter()
            img = frames_bgr[idx]
            bbox, _ = _find_ball_candidate(img, min_diam_px=self.config.min_zoom_px * 0.65)
            meas_xyz: Optional[tuple[float, float, float]] = None
            if bbox is not None:
                bx, by, bw, bh = bbox
                meas_xyz = (bx + bw / 2.0, by + bh / 2.0, float(max(bw, bh)))

            assoc_ok, speed, _ = tracker.step(meas_xyz)
            track_speeds[idx] = speed

            if idx > seg_start and bbox is not None:
                flow_mags[idx] = compute_roi_flow_mag(grays[idx - 1], grays[idx], bbox)
            elif idx > seg_start:
                flow_mags[idx] = 5.0

            fm: FrameMeasurement = self.frame_pipe.measure_frame(img, frame_index=idx)
            quality_scores[idx] = fm.quality_score
            per_frame_heights[idx] = fm.height_in

            # Stop accepting frames once ball visibly launches or disappears after address
            if seen_stationary_count >= 5 and (speed > 3.5 or tracker.missed >= 2):
                impact_frame = idx
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                break

            is_still = (idx > seg_start) and (flow_mags[idx] <= self.config.max_flow_px) and (speed <= self.config.max_track_speed_px)
            is_zoom_ok = fm.ball_diam_px is not None and fm.ball_diam_px >= self.config.min_zoom_px

            if fm.accepted and assoc_ok and is_still and is_zoom_ok and fm.height_in is not None:
                selected_mask[idx] = True
                selected_heights.append(float(fm.height_in))
                seen_stationary_count += 1

            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p50_ms = float(np.percentile(latencies_ms, 50)) if latencies_ms else float((time.perf_counter() - t_total_start) * 1000.0)
        if not selected_heights:
            return VideoMetrologyResult(
                total_frames=n,
                detected_cuts=cuts,
                selected_segment_range=(seg_start, seg_end),
                impact_frame=impact_frame,
                p50_latency_ms=p50_ms,
                cut_scores=cut_scores.tolist(),
                flow_mags=flow_mags,
                track_speeds=track_speeds,
                quality_scores=quality_scores,
                selected_mask=selected_mask,
                per_frame_heights=per_frame_heights,
            )

        vals = np.asarray(selected_heights, dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma_rob = max(1.4826 * mad, 0.015)
        keep = np.abs(vals - med) <= self.config.pipeline_config.mad_outlier_z * sigma_rob
        clean_vals = vals[keep] if np.any(keep) else vals

        final_h = float(np.median(clean_vals))
        rng = np.random.default_rng(self.config.pipeline_config.seed)
        if len(clean_vals) >= 2:
            boot_idx = rng.integers(0, len(clean_vals), size=(1000, len(clean_vals)))
            boot_meds = np.median(clean_vals[boot_idx], axis=1)
            ci_lo, ci_hi = float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5))
        else:
            est0 = estimate_height_from_reference(
                exposed_px=final_h * (self.config.min_zoom_px / GOLF_BALL_DIAMETER_IN),
                ref_diam_px=self.config.min_zoom_px,
                elevation_deg=self.config.pipeline_config.elevation_deg,
            )
            ci_lo, ci_hi = est0.ci_95_lo_in, est0.ci_95_hi_in

        return VideoMetrologyResult(
            height_in=final_h,
            height_mm=final_h * 25.4,
            ci_95_lo_in=ci_lo,
            ci_95_hi_in=ci_hi,
            selected_frames=int(len(clean_vals)),
            total_frames=n,
            detected_cuts=cuts,
            selected_segment_range=(seg_start, seg_end),
            impact_frame=impact_frame,
            p50_latency_ms=p50_ms,
            cut_scores=cut_scores.tolist(),
            flow_mags=flow_mags,
            track_speeds=track_speeds,
            quality_scores=quality_scores,
            selected_mask=selected_mask,
            per_frame_heights=per_frame_heights,
        )
