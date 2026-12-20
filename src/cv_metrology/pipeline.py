"""Multi-stage coarse-to-fine monocular metrology pipeline with continuous quality scoring."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN, estimate_height_from_reference


class PipelineConfig(BaseModel):
    """Configurable thresholds for the 4-stage metrology pipeline."""

    upscale_factor: int = Field(default=4, ge=1, le=8)
    min_ball_diam_px: float = Field(default=10.0, ge=4.0)
    min_circularity: float = Field(default=0.72, ge=0.3, le=1.0)
    min_sharpness_laplacian: float = Field(default=95.0, ge=0.0)
    min_tee_snr: float = Field(default=22.0, ge=0.0)
    min_quality_score: float = Field(default=0.56, ge=0.0, le=1.0)
    elevation_deg: float = Field(default=0.0, ge=0.0, lt=80.0)
    mad_outlier_z: float = Field(default=3.0, ge=1.5)
    n_bootstrap: int = Field(default=1000, ge=100)
    seed: int = 42


class FrameMeasurement(BaseModel):
    """Per-frame structured telemetry from detection, gating, and sub-pixel localization."""

    frame_index: int
    accepted: bool
    reject_reason: Optional[str] = None
    sharpness_score: float = 0.0
    circularity: float = 0.0
    tee_snr: float = 0.0
    quality_score: float = 0.0
    ball_cx_px: Optional[float] = None
    ball_cy_px: Optional[float] = None
    ball_diam_px: Optional[float] = None
    exposed_tee_px: Optional[float] = None
    height_in: Optional[float] = None
    height_mm: Optional[float] = None
    latency_ms: float = 0.0


class ClipMetrologyResult(BaseModel):
    """Aggregated clip-level physical measurement with bootstrap confidence interval."""

    method: str
    accepted_frames: int
    total_frames: int
    acceptance_rate: float
    height_in: Optional[float] = None
    height_mm: Optional[float] = None
    ci_95_lo_in: Optional[float] = None
    ci_95_hi_in: Optional[float] = None
    spread_mad_in: Optional[float] = None
    mean_ball_diam_px: Optional[float] = None
    p50_latency_ms: float = 0.0
    frame_results: list[FrameMeasurement] = Field(default_factory=list)


def _find_ball_candidate(
    image_bgr: np.ndarray,
    min_diam_px: float = 8.0,
) -> tuple[Optional[tuple[int, int, int, int]], float]:
    """
    Stage 2: Fast full-frame coarse detector locating the bright low-saturation golf ball.

    Returns ((x, y, w, h), circularity) or (None, 0.0).
    """
    h_img, w_img = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 138], dtype=np.uint8),
        np.array([180, 74, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bbox: Optional[tuple[int, int, int, int]] = None
    best_score = -1.0
    best_circ = 0.0
    min_area = np.pi * (min_diam_px / 2.0) ** 2 * 0.60

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 1e-6:
            continue
        circ = float(4.0 * np.pi * area / (perim * perim))
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = min(w, h) / max(1.0, max(w, h))
        # Soft spatial prior favoring central broadcast tee-box framing over edge distractors
        cx_norm = abs((x + w / 2.0) / float(w_img) - 0.5)
        cy_norm = abs((y + h / 2.0) / float(h_img) - 0.45)
        center_prior = float(np.exp(-2.8 * (cx_norm**2 + cy_norm**2)))
        score = area * (circ**2) * aspect * (0.4 + 0.6 * center_prior)
        if score > best_score:
            best_score = score
            best_bbox = (int(x), int(y), int(w), int(h))
            best_circ = circ

    return best_bbox, best_circ


def _fit_circle_kasa(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle fit (cx, cy, radius) for sub-pixel rim points."""
    a_mat = np.column_stack([2.0 * xs, 2.0 * ys, np.ones_like(xs)])
    b_vec = xs**2 + ys**2
    sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    cx, cy, c_val = float(sol[0]), float(sol[1]), float(sol[2])
    r = float(np.sqrt(max(1e-6, c_val + cx * cx + cy * cy)))
    return cx, cy, r


def _roi_sharpness(roi_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _compute_quality_score(sharpness: float, circularity: float, tee_snr: float) -> float:
    """
    Smooth composite [0, 1] quality score for PR curve and threshold tuning.

    Uses a geometric mean so degradation in sharpness, ball circularity, OR tee continuity
    pulls the overall score down smoothly.
    """
    s_sharp = float(np.clip((sharpness - 35.0) / 240.0, 0.0, 1.0))
    s_circ = float(np.clip((circularity - 0.55) / 0.34, 0.0, 1.0))
    s_tee = float(np.clip((tee_snr - 12.0) / 72.0, 0.0, 1.0))
    return float((s_sharp * s_circ * s_tee) ** (1.0 / 3.0))


def _measure_subpixel_in_roi(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    upscale: int = 4,
) -> tuple[float, float, float, float, float]:
    """
    Stage 3: Sub-pixel ball rim circle fit + wood-vs-turf tee base localization + tee continuity SNR.

    Returns (ball_cx_px, ball_cy_px, ball_diam_px, exposed_tee_px, tee_snr).
    """
    h_img, w_img = image_bgr.shape[:2]
    bx, by, bw, bh = bbox
    est_d = float(max(bw, bh))

    pad_x = int(max(6, round(est_d * 0.45)))
    pad_top = int(max(6, round(est_d * 0.40)))
    pad_bot = int(max(16, round(est_d * 2.25)))

    rx0 = max(0, bx - pad_x)
    ry0 = max(0, by - pad_top)
    rx1 = min(w_img, bx + bw + pad_x)
    ry1 = min(h_img, by + bh + pad_bot)

    roi_bgr = image_bgr[ry0:ry1, rx0:rx1]
    roi_up = cv2.resize(
        roi_bgr,
        (roi_bgr.shape[1] * upscale, roi_bgr.shape[0] * upscale),
        interpolation=cv2.INTER_CUBIC,
    )
    uh, uw = roi_up.shape[:2]
    u_float = float(upscale)

    c0_x = (bx + bw / 2.0 - rx0) * u_float
    c0_y = (by + bh / 2.0 - ry0) * u_float
    r0 = (est_d / 2.0) * u_float

    b_ch = roi_up[:, :, 0].astype(np.float32)
    g_ch = roi_up[:, :, 1].astype(np.float32)
    r_ch = roi_up[:, :, 2].astype(np.float32)
    lum = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch
    excess_g = g_ch - 0.5 * (r_ch + b_ch)
    white_score = lum - 1.2 * np.maximum(0.0, excess_g)

    edge_xs: list[float] = []
    edge_ys: list[float] = []
    r_min = max(2.0, r0 * 0.55)
    r_max = r0 * 1.38
    n_samples = max(28, int(round(r_max - r_min)) * 2)
    rs = np.linspace(r_min, r_max, n_samples)

    for deg in np.linspace(0.0, 360.0, 72, endpoint=False):
        if 55.0 <= deg <= 125.0:
            continue
        ang = np.deg2rad(deg)
        pxs = c0_x + rs * np.cos(ang)
        pys = c0_y + rs * np.sin(ang)
        if np.any(pxs < 1) or np.any(pxs >= uw - 2) or np.any(pys < 1) or np.any(pys >= uh - 2):
            continue
        ix = np.round(pxs).astype(np.int32)
        iy = np.round(pys).astype(np.int32)
        prof = white_score[iy, ix]
        grad = np.diff(prof)
        if len(grad) < 3:
            continue
        g_idx = int(np.argmin(grad))
        if grad[g_idx] >= -1.5:
            continue
        offset = 0.0
        if 0 < g_idx < len(grad) - 1:
            y_m, y_0, y_p = float(grad[g_idx - 1]), float(grad[g_idx]), float(grad[g_idx + 1])
            denom = y_m - 2.0 * y_0 + y_p
            if abs(denom) > 1e-6:
                offset = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5))
        r_edge = float(rs[g_idx] + (rs[1] - rs[0]) * (0.5 + offset))
        edge_xs.append(float(c0_x + r_edge * np.cos(ang)))
        edge_ys.append(float(c0_y + r_edge * np.sin(ang)))

    if len(edge_xs) >= 12:
        ex = np.asarray(edge_xs, dtype=np.float64)
        ey = np.asarray(edge_ys, dtype=np.float64)
        cx_u, cy_u, r_u = _fit_circle_kasa(ex, ey)
        dists = np.sqrt((ex - cx_u) ** 2 + (ey - cy_u) ** 2)
        resid = np.abs(dists - r_u)
        med_r = float(np.median(resid))
        inliers = resid <= max(1.5, 3.0 * 1.4826 * med_r)
        if int(np.sum(inliers)) >= 10:
            cx_u, cy_u, r_u = _fit_circle_kasa(ex[inliers], ey[inliers])
    else:
        cx_u, cy_u, r_u = c0_x, c0_y, r0

    ball_bottom_u = cy_u + r_u

    # Tee-to-turf sub-pixel transition & continuity check directly beneath ball bottom
    strip_half_w = max(2, int(round(r_u * 0.14)))
    sx0 = max(0, int(round(cx_u)) - strip_half_w)
    sx1 = min(uw, int(round(cx_u)) + strip_half_w + 1)
    y_start = max(0, int(round(ball_bottom_u + 0.08 * r_u)))
    y_end = min(uh - 1, int(round(ball_bottom_u + 4.2 * r_u)))

    tee_snr = 0.0
    if y_end - y_start < 4 or sx1 <= sx0:
        exposed_px = 0.0
    else:
        warm_strip = (r_ch[y_start:y_end, sx0:sx1] - g_ch[y_start:y_end, sx0:sx1]).mean(axis=1)
        lum_strip = lum[y_start:y_end, sx0:sx1].mean(axis=1)
        warm_smooth = np.convolve(warm_strip, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
        w_max = float(np.max(warm_smooth[: max(3, len(warm_smooth) // 2)]))
        w_min = float(np.median(warm_smooth[int(len(warm_smooth) * 0.78) :])) if len(warm_smooth) >= 12 else float(np.min(warm_smooth))
        raw_contrast = max(0.0, w_max - w_min)

        if raw_contrast < 10.0:
            exposed_px = 0.0
            tee_snr = 0.0
        else:
            midpoint = 0.5 * (w_max + w_min)
            peak_idx = int(np.argmax(warm_smooth[: max(3, len(warm_smooth) // 2)]))
            cross_idx = None
            for idx in range(peak_idx, len(warm_smooth) - 1):
                if warm_smooth[idx] >= midpoint and warm_smooth[idx + 1] < midpoint:
                    cross_idx = idx
                    break
            if cross_idx is None:
                above = np.where(warm_smooth >= midpoint)[0]
                turf_u = float(y_start + (above[-1] if len(above) > 0 else 0))
                shaft_end = int(above[-1]) if len(above) > 0 else 0
            else:
                v0 = float(warm_smooth[cross_idx])
                v1 = float(warm_smooth[cross_idx + 1])
                frac = (v0 - midpoint) / max(1e-6, v0 - v1)
                turf_u = float(y_start + cross_idx + frac)
                shaft_end = cross_idx

            # Penalize tee-only occlusions (dark achromatic clubhead band vs green turf shadow,
            # or a broken tee shaft with a second warm segment after crossing).
            post_cross = warm_smooth[shaft_end + 1 : min(len(warm_smooth), shaft_end + int(round(1.6 * r_u)))]
            has_second_tee_blob = bool(len(post_cross) >= 4 and np.max(post_cross) > w_min + 0.55 * raw_contrast)
            roi_check = min(len(lum_strip), int(round(2.6 * r_u)))
            neutral_dark_frac = (
                float(np.mean((lum_strip[:roi_check] < 92.0) & (np.abs(warm_strip[:roi_check]) < 20.0)))
                if roi_check >= 6
                else 0.0
            )
            penalty = 1.0
            if has_second_tee_blob:
                penalty *= 0.28
            if neutral_dark_frac > 0.16:
                penalty *= 0.25
            tee_snr = float(raw_contrast * penalty)
            exposed_px = max(0.0, (turf_u - ball_bottom_u) / u_float)

    ball_cx_orig = rx0 + cx_u / u_float
    ball_cy_orig = ry0 + cy_u / u_float
    ball_diam_orig = (2.0 * r_u) / u_float
    return ball_cx_orig, ball_cy_orig, ball_diam_orig, exposed_px, tee_snr


class MetrologyPipeline:
    """4-stage coarse-to-fine monocular metrology pipeline with continuous quality scoring."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def measure_frame(self, image_bgr: np.ndarray, frame_index: int = 0) -> FrameMeasurement:
        t0 = time.perf_counter()
        bbox, circ = _find_ball_candidate(image_bgr, min_diam_px=self.config.min_ball_diam_px * 0.75)
        if bbox is None:
            return FrameMeasurement(
                frame_index=frame_index,
                accepted=False,
                reject_reason="no_ball_candidate",
                quality_score=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        bx, by, bw, bh = bbox
        h_img, w_img = image_bgr.shape[:2]
        pad = max(6, int(max(bw, bh) * 0.35))
        roi_gate = image_bgr[
            max(0, by - pad) : min(h_img, by + bh + pad),
            max(0, bx - pad) : min(w_img, bx + bw + pad),
        ]
        sharp = _roi_sharpness(roi_gate)

        cx, cy, diam_px, exposed_px, tee_snr = _measure_subpixel_in_roi(
            image_bgr, bbox, upscale=self.config.upscale_factor
        )
        q_score = _compute_quality_score(sharp, circ, tee_snr)

        reject_reason: Optional[str] = None
        if diam_px < self.config.min_ball_diam_px:
            reject_reason = "ball_too_small"
        elif circ < self.config.min_circularity:
            reject_reason = "low_circularity_or_occluded"
        elif sharp < self.config.min_sharpness_laplacian:
            reject_reason = "motion_blur"
        elif tee_snr < self.config.min_tee_snr:
            reject_reason = "tee_occluded"
        elif q_score < self.config.min_quality_score:
            reject_reason = "low_quality_score"

        if reject_reason is not None:
            return FrameMeasurement(
                frame_index=frame_index,
                accepted=False,
                reject_reason=reject_reason,
                sharpness_score=sharp,
                circularity=circ,
                tee_snr=tee_snr,
                quality_score=q_score,
                ball_diam_px=diam_px,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        est = estimate_height_from_reference(
            exposed_px=exposed_px,
            ref_diam_px=diam_px,
            ref_diam_in=GOLF_BALL_DIAMETER_IN,
            elevation_deg=self.config.elevation_deg,
        )
        return FrameMeasurement(
            frame_index=frame_index,
            accepted=True,
            sharpness_score=sharp,
            circularity=circ,
            tee_snr=tee_snr,
            quality_score=q_score,
            ball_cx_px=cx,
            ball_cy_px=cy,
            ball_diam_px=diam_px,
            exposed_tee_px=exposed_px,
            height_in=est.height_in,
            height_mm=est.height_mm,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def measure_clip(
        self,
        frames_bgr: list[np.ndarray],
        method_name: str = "multiframe-gated-coarse-to-fine",
    ) -> ClipMetrologyResult:
        measurements = [self.measure_frame(img, idx) for idx, img in enumerate(frames_bgr)]
        accepted = [m for m in measurements if m.accepted and m.height_in is not None]
        latencies = [m.latency_ms for m in measurements] or [0.0]

        if not accepted:
            return ClipMetrologyResult(
                method=method_name,
                accepted_frames=0,
                total_frames=len(frames_bgr),
                acceptance_rate=0.0,
                p50_latency_ms=float(np.percentile(latencies, 50)),
                frame_results=measurements,
            )

        vals = np.asarray([m.height_in for m in accepted], dtype=np.float64)
        diams = np.asarray([m.ball_diam_px for m in accepted], dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma_rob = max(1.4826 * mad, 0.015)
        keep = np.abs(vals - med) <= self.config.mad_outlier_z * sigma_rob
        clean_vals = vals[keep] if np.any(keep) else vals

        final_h = float(np.median(clean_vals))
        rng = np.random.default_rng(self.config.seed)
        if len(clean_vals) >= 2:
            boot_idx = rng.integers(0, len(clean_vals), size=(self.config.n_bootstrap, len(clean_vals)))
            boot_meds = np.median(clean_vals[boot_idx], axis=1)
            ci_lo, ci_hi = float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5))
        else:
            m0 = accepted[0]
            est0 = estimate_height_from_reference(
                exposed_px=float(m0.exposed_tee_px or 0.0),
                ref_diam_px=float(m0.ball_diam_px or 1.0),
                elevation_deg=self.config.elevation_deg,
            )
            ci_lo, ci_hi = est0.ci_95_lo_in, est0.ci_95_hi_in

        return ClipMetrologyResult(
            method=method_name,
            accepted_frames=int(len(clean_vals)),
            total_frames=len(frames_bgr),
            acceptance_rate=float(len(clean_vals) / max(1, len(frames_bgr))),
            height_in=final_h,
            height_mm=final_h * 25.4,
            ci_95_lo_in=ci_lo,
            ci_95_hi_in=ci_hi,
            spread_mad_in=mad,
            mean_ball_diam_px=float(np.mean(diams)),
            p50_latency_ms=float(np.percentile(latencies, 50)),
            frame_results=measurements,
        )


class NaiveSingleStageEstimator:
    """Ablation baseline: single un-gated frame, integer bounding-box edges, no angle fix."""

    def measure_frame(self, image_bgr: np.ndarray) -> FrameMeasurement:
        t0 = time.perf_counter()
        bbox, circ = _find_ball_candidate(image_bgr, min_diam_px=6.0)
        if bbox is None:
            return FrameMeasurement(
                frame_index=0,
                accepted=False,
                reject_reason="no_ball_candidate",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        bx, by, bw, bh = bbox
        diam_px = float(bh)
        ball_bottom_y = by + bh

        h_img, w_img = image_bgr.shape[:2]
        sx0 = max(0, bx)
        sx1 = min(w_img, bx + bw)
        sy0 = min(h_img - 1, ball_bottom_y)
        sy1 = min(h_img, ball_bottom_y + int(max(12, bh * 2.5)))
        strip = image_bgr[sy0:sy1, sx0:sx1]
        if strip.size == 0:
            exposed_px = 0.0
        else:
            warm = (strip[:, :, 2].astype(np.int16) - strip[:, :, 1].astype(np.int16)) > 15
            ys = np.where(np.any(warm, axis=1))[0]
            exposed_px = float(ys[-1] + 1) if len(ys) > 0 else 0.0

        est = estimate_height_from_reference(
            exposed_px=exposed_px,
            ref_diam_px=max(1.0, diam_px),
            elevation_deg=0.0,
            sigma_exposed_px=1.0,
            sigma_ref_px=1.0,
        )
        return FrameMeasurement(
            frame_index=0,
            accepted=True,
            circularity=circ,
            ball_cx_px=bx + bw / 2.0,
            ball_cy_px=by + bh / 2.0,
            ball_diam_px=diam_px,
            exposed_tee_px=exposed_px,
            height_in=est.height_in,
            height_mm=est.height_mm,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
