"""Step 4: Test-time augmentation uncertainty, split conformal intervals, risk-coverage curves, and shot-level aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import cv2
import numpy as np
import torch

from cv_metrology.broadcast_stills import (
    PATCH_SIZE,
    BroadcastKeypointUNet,
    _patch_to_tensor,
    keypoints_to_height_in,
)

# Default 8-member TTA schedule: 5 translations (base + 4 cardinal shifts) + 3 horizontally flipped views.
DEFAULT_TTA_SHIFTS: tuple[tuple[int, int, bool], ...] = (
    (0, 0, False),
    (-3, 0, False),
    (3, 0, False),
    (0, -3, False),
    (0, 3, False),
    (0, 0, True),
    (-2, 0, True),
    (2, 0, True),
)


@dataclass(frozen=True)
class UncertaintyPrediction:
    """Single-frame height estimate with TTA epistemic/localization uncertainty diagnostics."""

    height_in: float
    sigma_in: float
    kp_dispersion_px: float
    heatmap_entropy: float
    mean_keypoints_xy: np.ndarray  # (5, 2)
    tta_heights_in: tuple[float, ...]
    tee_base_visibility: float = 1.0


@dataclass(frozen=True)
class ConformalCalibration:
    """Split-conformal calibration parameters fitted on held-out validation predictions."""

    alpha: float
    target_coverage: float
    sigma_floor_in: float
    q_hat: float
    n_cal: int


@dataclass(frozen=True)
class RiskCoverageResult:
    """Selective prediction (risk-vs-coverage) curve and summary metrics."""

    coverages: tuple[float, ...]
    selective_risks: tuple[float, ...]
    oracle_risks: tuple[float, ...]
    aurc: float
    oracle_aurc: float
    e_aurc: float
    full_coverage_risk: float


@dataclass(frozen=True)
class ShotAggregationResult:
    """Multi-frame shot-level measurement with abstention support."""

    accepted: bool
    height_in: Optional[float]
    n_total_frames: int
    n_accepted_frames: int
    n_used_after_mad: int
    median_tta_sigma_in: float
    interframe_std_in: float
    abstain_reason: Optional[str] = None


@dataclass(frozen=True)
class BroadcastCoverageFunnel:
    """Decomposes end-to-end broadcast shot coverage into upstream availability vs. model abstention."""

    p_shot_shown: float
    p_usable_angle_and_phase: float
    p_min_ball_resolution: float
    p_model_accepts: float

    @property
    def end_to_end_coverage(self) -> float:
        return float(
            self.p_shot_shown
            * self.p_usable_angle_and_phase
            * self.p_min_ball_resolution
            * self.p_model_accepts
        )


def _shift_patch(patch_bgr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return patch_bgr
    h, w = patch_bgr.shape[:2]
    mat = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(patch_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def predict_with_tta_uncertainty(
    model: BroadcastKeypointUNet,
    patch_bgr: np.ndarray,
    elevation_deg: float = 0.0,
    tta_spec: Sequence[tuple[int, int, bool]] = DEFAULT_TTA_SHIFTS,
) -> UncertaintyPrediction:
    """
    Run a batched test-time augmentation ensemble (small shifts + horizontal flips with left/right
    keypoint swap) to estimate both physical height and frame-level localization uncertainty.
    """
    dev = next(model.parameters()).device
    orig_h, orig_w = patch_bgr.shape[:2]
    base_patch = (
        patch_bgr
        if (orig_h == PATCH_SIZE and orig_w == PATCH_SIZE)
        else cv2.resize(patch_bgr, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    )

    tensors: list[torch.Tensor] = []
    for dx, dy, do_flip in tta_spec:
        aug = _shift_patch(base_patch, dx, dy)
        if do_flip:
            aug = cv2.flip(aug, 1)
        tensors.append(_patch_to_tensor(aug))

    batch = torch.stack(tensors, dim=0).to(dev)
    model.eval()
    with torch.no_grad():
        if hasattr(model, "forward_with_visibility"):
            coords_t, probs_t, vis_logits_t = model.forward_with_visibility(batch)
            vis_prob = float(torch.sigmoid(vis_logits_t).mean().item())
        else:
            coords_t, probs_t = model(batch)
            vis_prob = 1.0

    coords_np = coords_t.detach().cpu().numpy().astype(np.float32)  # (M, 5, 2)
    # Shannon entropy of the unaugmented (or first) spatial probability distribution
    base_probs = probs_t[0].detach().cpu().numpy().reshape(5, -1)
    base_probs = np.clip(base_probs, 1e-12, 1.0)
    heatmap_entropy = float(-np.sum(base_probs * np.log(base_probs), axis=-1).mean())

    unwarped_kps = np.empty_like(coords_np)
    heights: list[float] = []
    for i, (dx, dy, do_flip) in enumerate(tta_spec):
        kps = coords_np[i].copy()
        if do_flip:
            kps[:, 0] = float(PATCH_SIZE - 1) - kps[:, 0]
            # Swap ball_left (2) and ball_right (3) after horizontal flip
            kps[[2, 3]] = kps[[3, 2]]
        kps[:, 0] -= float(dx)
        kps[:, 1] -= float(dy)
        if orig_h != PATCH_SIZE or orig_w != PATCH_SIZE:
            kps[:, 0] *= float(orig_w) / float(PATCH_SIZE)
            kps[:, 1] *= float(orig_h) / float(PATCH_SIZE)
        unwarped_kps[i] = kps
        heights.append(keypoints_to_height_in(kps, elevation_deg=elevation_deg))

    h_arr = np.asarray(heights, dtype=np.float64)
    height_med = float(np.median(h_arr))
    sigma_in = float(np.std(h_arr, ddof=1)) if len(h_arr) > 1 else 0.0

    # Mean Euclidean std of keypoints across TTA members
    kp_mean = np.mean(unwarped_kps, axis=0)
    kp_disp = float(np.sqrt(np.mean(np.sum((unwarped_kps - kp_mean[None, :, :]) ** 2, axis=-1))))

    return UncertaintyPrediction(
        height_in=height_med,
        sigma_in=sigma_in,
        kp_dispersion_px=kp_disp,
        heatmap_entropy=heatmap_entropy,
        mean_keypoints_xy=kp_mean.astype(np.float32),
        tta_heights_in=tuple(float(v) for v in heights),
        tee_base_visibility=vis_prob,
    )


def fit_split_conformal(
    val_preds: Sequence[float],
    val_trues: Sequence[float],
    val_sigmas: Sequence[float],
    alpha: float = 0.10,
    sigma_floor_in: float = 0.015,
) -> ConformalCalibration:
    """
    Fit normalized split-conformal prediction intervals on a calibration/validation set.

    Nonconformity score: s_i = |y_i - y_hat_i| / max(sigma_i, sigma_floor_in).
    Finite-sample coverage guarantee: P(y in [y_hat - q_hat*sigma_eff, y_hat + q_hat*sigma_eff]) >= 1 - alpha
    under exchangeability.
    """
    n = len(val_preds)
    if n == 0 or len(val_trues) != n or len(val_sigmas) != n:
        raise ValueError("val_preds, val_trues, and val_sigmas must be non-empty and equal length.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1).")

    preds = np.asarray(val_preds, dtype=np.float64)
    trues = np.asarray(val_trues, dtype=np.float64)
    sigmas = np.maximum(np.asarray(val_sigmas, dtype=np.float64), sigma_floor_in)

    scores = np.sort(np.abs(trues - preds) / sigmas)
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    q_hat = float(scores[k - 1])
    return ConformalCalibration(
        alpha=float(alpha),
        target_coverage=round(1.0 - float(alpha), 4),
        sigma_floor_in=float(sigma_floor_in),
        q_hat=q_hat,
        n_cal=n,
    )


def conformal_interval(
    pred_in: float,
    sigma_in: float,
    cal: ConformalCalibration,
) -> tuple[float, float]:
    """Return calibrated prediction interval `(lo_in, hi_in)` for a single frame."""
    half_width = cal.q_hat * max(float(sigma_in), cal.sigma_floor_in)
    return (max(0.0, float(pred_in) - half_width), float(pred_in) + half_width)


def evaluate_conformal_intervals(
    test_preds: Sequence[float],
    test_trues: Sequence[float],
    test_sigmas: Sequence[float],
    cal: ConformalCalibration,
) -> dict[str, float]:
    """Evaluate empirical coverage and average half-width on held-out test samples."""
    covered = 0
    half_widths: list[float] = []
    for p, y, s in zip(test_preds, test_trues, test_sigmas):
        lo, hi = conformal_interval(p, s, cal)
        if lo <= y <= hi:
            covered += 1
        half_widths.append(0.5 * (hi - lo))
    n = max(1, len(test_preds))
    mean_hw_in = float(np.mean(half_widths)) if half_widths else 0.0
    return {
        "target_coverage": cal.target_coverage,
        "empirical_coverage": round(covered / n, 4),
        "q_hat": round(cal.q_hat, 4),
        "mean_half_width_in": round(mean_hw_in, 4),
        "mean_half_width_mm": round(mean_hw_in * 25.4, 2),
        "n_test": len(test_preds),
    }


def compute_risk_coverage_curve(
    abs_errors: Sequence[float],
    uncertainties: Sequence[float],
) -> RiskCoverageResult:
    """
    Compute selective prediction risk-vs-coverage curve (Geifman & El-Yaniv) and AURC.

    Samples are sorted from lowest to highest uncertainty; at coverage k/N, selective risk is
    the mean absolute error over the k most confident predictions.
    """
    n = len(abs_errors)
    if n == 0 or len(uncertainties) != n:
        raise ValueError("abs_errors and uncertainties must be non-empty and equal length.")

    errs = np.asarray(abs_errors, dtype=np.float64)
    uncs = np.asarray(uncertainties, dtype=np.float64)

    order = np.argsort(uncs, kind="mergesort")
    sorted_errs = errs[order]
    cum_risks = np.cumsum(sorted_errs) / np.arange(1, n + 1, dtype=np.float64)

    oracle_errs = np.sort(errs)
    oracle_risks = np.cumsum(oracle_errs) / np.arange(1, n + 1, dtype=np.float64)

    coverages = np.arange(1, n + 1, dtype=np.float64) / float(n)
    aurc = float(np.mean(cum_risks))
    oracle_aurc = float(np.mean(oracle_risks))

    return RiskCoverageResult(
        coverages=tuple(float(c) for c in coverages),
        selective_risks=tuple(float(r) for r in cum_risks),
        oracle_risks=tuple(float(r) for r in oracle_risks),
        aurc=aurc,
        oracle_aurc=oracle_aurc,
        e_aurc=max(0.0, aurc - oracle_aurc),
        full_coverage_risk=float(cum_risks[-1]),
    )


def risk_at_coverage(rc: RiskCoverageResult, target_coverage: float) -> float:
    """Return selective risk (MAE) at the specified target coverage in (0, 1]."""
    if not (0.0 < target_coverage <= 1.0):
        raise ValueError("target_coverage must be in (0, 1].")
    n = len(rc.coverages)
    idx = min(n - 1, max(0, int(round(target_coverage * n)) - 1))
    return float(rc.selective_risks[idx])


def coverage_at_risk_budget(
    rc: RiskCoverageResult,
    max_risk: float,
    min_samples: int = 5,
) -> float:
    """Return the highest coverage `c` at which selective MAE stays `<= max_risk`."""
    best_cov = 0.0
    for i, (cov, risk) in enumerate(zip(rc.coverages, rc.selective_risks)):
        if (i + 1) < min_samples and len(rc.coverages) >= min_samples:
            continue
        if risk <= max_risk:
            best_cov = cov
    return float(best_cov)


def composite_uncertainty_score(
    pred: UncertaintyPrediction,
    entropy_ref: float = 2.6,
    entropy_weight: float = 0.025,
    kp_disp_weight: float = 0.015,
) -> float:
    """
    Combine TTA height std (`sigma_in`) with Soft-Argmax heatmap entropy excess and 2D keypoint
    dispersion. Pure `sigma_in` can miss confident collapse under severe blur/occlusion (where
    `max(0, exposed_px)` clamps all TTA draws near 0.0), whereas diffuse heatmaps always spike
    `heatmap_entropy` and `kp_dispersion_px`.
    """
    ent_excess = max(0.0, float(pred.heatmap_entropy) - float(entropy_ref))
    return float(pred.sigma_in + entropy_weight * ent_excess + kp_disp_weight * pred.kp_dispersion_px)


def aggregate_shot_predictions(
    frame_preds: Sequence[UncertaintyPrediction],
    max_sigma_in: float = 0.06,
    min_accepted_frames: int = 3,
    mad_z: float = 3.0,
    max_heatmap_entropy: Optional[float] = None,
    max_kp_dispersion_px: Optional[float] = None,
    max_composite_score: Optional[float] = None,
    entropy_ref: float = 2.6,
    min_tee_base_visibility: Optional[float] = None,
) -> ShotAggregationResult:
    """
    Aggregate multiple frames from a single shot's takeaway window into one shot-level measurement.

    Steps:
    1. Drop frames whose tee-base visibility falls below `min_tee_base_visibility` (persistent
       grass occlusion) or whose TTA uncertainty / heatmap entropy / keypoint dispersion /
       composite score exceeds the configured gate.
    2. Abstain at the shot level if fewer than `min_accepted_frames` pass.
    3. Apply MAD outlier trimming on surviving frame heights and return the median.
    """
    n_total = len(frame_preds)
    n_occluded = 0
    accepted: list[UncertaintyPrediction] = []
    for fp in frame_preds:
        if min_tee_base_visibility is not None and fp.tee_base_visibility < min_tee_base_visibility:
            n_occluded += 1
            continue
        if fp.sigma_in > max_sigma_in:
            continue
        if max_heatmap_entropy is not None and fp.heatmap_entropy > max_heatmap_entropy:
            continue
        if max_kp_dispersion_px is not None and fp.kp_dispersion_px > max_kp_dispersion_px:
            continue
        if max_composite_score is not None and composite_uncertainty_score(fp, entropy_ref=entropy_ref) > max_composite_score:
            continue
        accepted.append(fp)
    n_acc = len(accepted)
    if n_acc < min_accepted_frames:
        reason = (
            f"tee_base_occluded_{n_occluded}_of_{n_total}_frames"
            if (min_tee_base_visibility is not None and n_occluded > n_total - min_accepted_frames)
            else f"only_{n_acc}_of_{min_accepted_frames}_confident_frames"
        )
        return ShotAggregationResult(
            accepted=False,
            height_in=None,
            n_total_frames=n_total,
            n_accepted_frames=n_acc,
            n_used_after_mad=0,
            median_tta_sigma_in=float(np.median([fp.sigma_in for fp in frame_preds])) if n_total else 0.0,
            interframe_std_in=0.0,
            abstain_reason=reason,
        )

    hs = np.asarray([fp.height_in for fp in accepted], dtype=np.float64)
    sigs = np.asarray([fp.sigma_in for fp in accepted], dtype=np.float64)

    if len(hs) >= 4:
        med = float(np.median(hs))
        mad = float(np.median(np.abs(hs - med)))
        robust_sigma = 1.4826 * mad
        if robust_sigma > 1e-4:
            inliers = np.abs(hs - med) <= mad_z * robust_sigma
            if int(np.sum(inliers)) >= min_accepted_frames:
                hs = hs[inliers]
                sigs = sigs[inliers]

    return ShotAggregationResult(
        accepted=True,
        height_in=float(np.median(hs)),
        n_total_frames=n_total,
        n_accepted_frames=n_acc,
        n_used_after_mad=int(len(hs)),
        median_tta_sigma_in=float(np.median(sigs)),
        interframe_std_in=float(np.std(hs, ddof=1)) if len(hs) > 1 else 0.0,
        abstain_reason=None,
    )


def stabilize_roi_centers_phase_corr(
    frames_bgr: Sequence[np.ndarray],
    init_center_xy: tuple[float, float],
    search_window_px: int = 160,
    max_step_px: float = 12.0,
) -> list[tuple[float, float]]:
    """
    Track sub-pixel camera-tower wind sway across a shot's takeaway window via Hann-windowed
    Fourier phase correlation on a local turf patch around `init_center_xy`.

    Unlike assuming a fixed pixel coordinate across all 12-25 takeaway frames, this keeps the
    stationary teed ball centered in the native `112x112` crop even under telephoto wind jitter,
    haze, or warm twilight lighting.
    """
    if len(frames_bgr) == 0:
        return []
    centers: list[tuple[float, float]] = [(float(init_center_xy[0]), float(init_center_xy[1]))]
    if len(frames_bgr) == 1:
        return centers

    h, w = frames_bgr[0].shape[:2]
    win = min(search_window_px, h - 2, w - 2)
    half = win // 2
    hann = cv2.createHanningWindow((win, win), cv2.CV_32F)

    def _crop_gray(img: np.ndarray, cx: float, cy: float) -> np.ndarray:
        x0 = max(0, min(w - win, int(round(cx)) - half))
        y0 = max(0, min(h - win, int(round(cy)) - half))
        gray = cv2.cvtColor(img[y0 : y0 + win, x0 : x0 + win], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray -= float(np.mean(gray))
        return gray

    ref_cx, ref_cy = centers[0]
    ref_patch = _crop_gray(frames_bgr[0], ref_cx, ref_cy)
    cur_cx, cur_cy = ref_cx, ref_cy

    for frame in frames_bgr[1:]:
        cur_patch = _crop_gray(frame, cur_cx, cur_cy)
        (shift_x, shift_y), response = cv2.phaseCorrelate(ref_patch, cur_patch, hann)
        # phaseCorrelate(src1, src2) returns the translation (dx, dy) of src2 relative to src1
        if response >= 0.08 and math.hypot(shift_x, shift_y) <= max_step_px:
            cur_cx = float(np.clip(cur_cx + shift_x, half, w - half))
            cur_cy = float(np.clip(cur_cy + shift_y, half, h - half))
        centers.append((cur_cx, cur_cy))
    return centers
