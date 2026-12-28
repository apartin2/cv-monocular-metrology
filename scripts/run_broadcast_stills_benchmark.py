"""Run Part 5 benchmark: Real full-body golfer tee stills, phase gating, metrology-safe distortion multiplier, and GPU Keypoint U-Net."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cv_metrology.broadcast_stills import (
    PATCH_SIZE,
    REAL_GOLFER_STILLS_MANIFEST,
    BroadcastKeypointUNet,
    GolferStillRecord,
    TeedBallPatchSample,
    apply_metrology_safe_broadcast_distortion,
    apply_naive_non_isotropic_augmentation,
    apply_yuv420_h264_simulation,
    ensure_real_stills_cached,
    evaluate_address_phase_gate,
    extract_kinematic_address_roi,
    measure_patch_classical_opencv,
    predict_patch_height_unet,
    render_counterfactual_on_real_turf,
    train_keypoint_unet,
)
from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN
from cv_metrology.pipeline import _find_ball_candidate

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "real_stills"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

TEE_STYLES = ("white_painted", "natural_wood", "two_tone_step", "dark_matte", "yellow_plastic")


def _extract_real_turf_bank(
    stills: dict[str, np.ndarray],
    records: list[GolferStillRecord],
    rng: np.random.Generator,
    crops_per_still: int = 8,
) -> list[np.ndarray]:
    """Sample diverse real tee-box grass patches around each scene's clean turf region."""
    patches: list[np.ndarray] = []
    for rec in records:
        img = stills[rec.still_id]
        h, w = img.shape[:2]
        tcx, tcy = rec.clean_turf_center_4k
        for k in range(crops_per_still):
            jx = int(rng.integers(-95, 96)) if k > 0 else 0
            jy = int(rng.integers(-55, 56)) if k > 0 else 0
            sz = int(rng.choice([128, 148, 168]))
            x0 = int(np.clip(tcx + jx - sz // 2, 0, w - sz))
            y0 = int(np.clip(tcy + jy - sz // 2, 0, h - sz))
            crop = img[y0 : y0 + sz, x0 : x0 + sz].copy()
            if k % 2 == 1:
                crop = cv2.flip(crop, 1)
            patches.append(crop)
    return patches


def _evaluate_fullframe_triage_and_distractors(stills: dict[str, np.ndarray]) -> dict:
    """Compare Full-Frame Naive HSV vs. Kinematic Stance ROI + Clubhead/Post-Impact Phase Gate across all 8 real stills."""
    per_still = []
    naive_ball_locks_1080p = 0
    gate_exact_matches_4k = 0
    gate_exact_matches_1080p = 0

    for rec in REAL_GOLFER_STILLS_MANIFEST:
        img_4k = stills[rec.still_id]
        h4, w4 = img_4k.shape[:2]
        scale_1080 = 1920.0 / float(w4)
        h1080 = int(round(h4 * scale_1080))
        img_1080 = cv2.resize(img_4k, (1920, h1080), interpolation=cv2.INTER_AREA)

        # 1. Naive Full-Frame HSV on 1080p broadcast frame
        bbox_1080, circ_1080 = _find_ball_candidate(img_1080, min_diam_px=9.0)
        true_rcx_1080 = rec.address_roi_center_4k[0] * scale_1080
        true_rcy_1080 = rec.address_roi_center_4k[1] * scale_1080
        if bbox_1080 is not None:
            det_cx = bbox_1080[0] + bbox_1080[2] * 0.5
            det_cy = bbox_1080[1] + bbox_1080[3] * 0.5
            dist_1080 = float(math.hypot(det_cx - true_rcx_1080, det_cy - true_rcy_1080))
        else:
            det_cx, det_cy, dist_1080 = -1.0, -1.0, 9999.0

        is_valid_naive_lock = rec.tee_measurable and dist_1080 <= 45.0
        if is_valid_naive_lock:
            naive_ball_locks_1080p += 1

        # 2. Kinematic ROI + Phase Gate at 4K and 1080p
        gate_4k = evaluate_address_phase_gate(
            img_4k, rec.address_roi_center_4k, roi_size=160, min_ball_diam_px=18.0, max_ball_diam_px=80.0
        )
        gate_1080 = evaluate_address_phase_gate(
            img_1080,
            (true_rcx_1080, true_rcy_1080),
            roi_size=96,
            min_ball_diam_px=10.0,
            max_ball_diam_px=45.0,
        )
        if gate_4k.accepted == rec.tee_measurable:
            gate_exact_matches_4k += 1
        if gate_1080.accepted == rec.tee_measurable:
            gate_exact_matches_1080p += 1

        per_still.append(
            {
                "still_id": rec.still_id,
                "license": rec.license_name,
                "photographer": rec.photographer,
                "swing_phase": rec.swing_phase,
                "tee_measurable": rec.tee_measurable,
                "naive_1080p_det_xy": [round(det_cx, 1), round(det_cy, 1)],
                "naive_1080p_dist_to_tee_px": round(dist_1080, 1),
                "naive_1080p_locked_true_ball": bool(is_valid_naive_lock),
                "gate_4k_accepted": gate_4k.accepted,
                "gate_4k_predicted_phase": gate_4k.predicted_phase,
                "gate_4k_circularity": gate_4k.ball_circularity,
                "gate_4k_below_dark_ratio": gate_4k.below_ball_dark_ratio,
                "gate_1080p_accepted": gate_1080.accepted,
                "gate_1080p_predicted_phase": gate_1080.predicted_phase,
            }
        )

    # 160-frame perturbed 1080p broadcast triage stress test (8 real stills x 20 jitter/codec/exposure draws)
    rng = np.random.default_rng(2026)
    tp = fp = tn = fn = 0
    for rec in REAL_GOLFER_STILLS_MANIFEST:
        img_4k = stills[rec.still_id]
        h4, w4 = img_4k.shape[:2]
        s1080 = 1920.0 / float(w4)
        img_1080_base = cv2.resize(img_4k, (1920, int(round(h4 * s1080))), interpolation=cv2.INTER_AREA)
        base_cx = rec.address_roi_center_4k[0] * s1080
        base_cy = rec.address_roi_center_4k[1] * s1080
        for _ in range(20):
            # Pose-anchor jitter (±14 px), 4:2:0 H.264 compression, and gain shift
            j_cx = base_cx + float(rng.uniform(-14.0, 14.0))
            j_cy = base_cy + float(rng.uniform(-14.0, 14.0))
            roi_raw, _ = extract_kinematic_address_roi(img_1080_base, (j_cx, j_cy), roi_size=120)
            roi_deg = apply_yuv420_h264_simulation(roi_raw, jpeg_quality=int(rng.integers(52, 84)))
            gain = float(rng.uniform(0.90, 1.12))
            roi_deg = np.clip(roi_deg.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            dec = evaluate_address_phase_gate(
                roi_deg, (60.0, 60.0), roi_size=112, min_ball_diam_px=10.0, max_ball_diam_px=45.0
            )
            if rec.tee_measurable and dec.accepted:
                tp += 1
            elif rec.tee_measurable and not dec.accepted:
                fn += 1
            elif (not rec.tee_measurable) and dec.accepted:
                fp += 1
            else:
                tn += 1

    prec = tp / max(1, tp + fp)
    rec_score = tp / max(1, tp + fn)
    f1 = 2 * prec * rec_score / max(1e-8, prec + rec_score)

    return {
        "total_real_stills": len(REAL_GOLFER_STILLS_MANIFEST),
        "measurable_unobstructed_stills": 2,
        "naive_fullframe_1080p_valid_locks": naive_ball_locks_1080p,
        "kinematic_gate_4k_exact_matches": gate_exact_matches_4k,
        "kinematic_gate_1080p_exact_matches": gate_exact_matches_1080p,
        "perturbed_160_frame_1080p_stress_test": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec_score, 4),
            "f1": round(f1, 4),
            "accuracy": round((tp + tn) / 160.0, 4),
        },
        "per_still": per_still,
    }


def _build_seed_and_augmented_sets(
    train_turf: list[np.ndarray],
    test_turf: list[np.ndarray],
) -> tuple[
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
]:
    """
    Build strictly scene-disjoint train/val/test sets:
    - 48 base seed patches on the 6 training golfer scenes
    - 40x Naive Non-Isotropic augmented train set (1,920 patches)
    - 40x Metrology-Safe Broadcast Distortion train set (1,920 patches across 4K, 1080p, 720p)
    - 120 validation patches (from training scenes)
    - 360 out-of-scene test patches on unseen `still_06` & `still_07` (Mike Weir Torrey Pines) turf
      (120 at 4K, 120 at 1080p, 120 at 720p across all 5 tee styles)
    """
    rng = np.random.default_rng(42)

    # 48 clean seed patches from the 6 training scenes
    seed_patches: list[TeedBallPatchSample] = []
    for i in range(48):
        bg = train_turf[i % len(train_turf)]
        style = TEE_STYLES[i % len(TEE_STYLES)]
        h_in = float(rng.uniform(0.45, 1.95))
        rad = float(rng.uniform(16.0, 24.5))
        seed_patches.append(render_counterfactual_on_real_turf(bg, h_in, rad, style, rng))

    # Multiply 48 seed patches x 40 = 1,920 patches under both augmentation strategies
    tiers = ("4K", "1080p", "720p")
    naive_aug_train: list[TeedBallPatchSample] = []
    safe_aug_train: list[TeedBallPatchSample] = []
    for s in seed_patches:
        for m in range(40):
            tier = tiers[m % 3]
            safe_aug_train.append(apply_metrology_safe_broadcast_distortion(s, target_tier=tier, rng=rng))
            naive_aug_train.append(apply_naive_non_isotropic_augmentation(s, rng=rng))

    # Validation set (120 patches across tiers on training scenes)
    val_samples: list[TeedBallPatchSample] = []
    for i in range(120):
        bg = train_turf[i % len(train_turf)]
        style = TEE_STYLES[i % len(TEE_STYLES)]
        base = render_counterfactual_on_real_turf(
            bg, float(rng.uniform(0.45, 1.95)), float(rng.uniform(16.0, 23.0)), style, rng
        )
        val_samples.append(apply_metrology_safe_broadcast_distortion(base, target_tier=tiers[i % 3], rng=rng))

    # Out-of-scene Test set (360 patches strictly on held-out still_06 & still_07 Torrey Pines turf!)
    test_samples: list[TeedBallPatchSample] = []
    for tier in tiers:
        for i in range(120):
            bg = test_turf[i % len(test_turf)]
            style = TEE_STYLES[i % len(TEE_STYLES)]
            base = render_counterfactual_on_real_turf(
                bg, float(rng.uniform(0.45, 1.95)), float(rng.uniform(17.5, 22.5)), style, rng
            )
            test_samples.append(apply_metrology_safe_broadcast_distortion(base, target_tier=tier, rng=rng))

    return seed_patches, naive_aug_train, safe_aug_train, val_samples, test_samples


def _eval_unet_on_samples(
    model: BroadcastKeypointUNet,
    samples: list[TeedBallPatchSample],
) -> dict:
    dev = next(model.parameters()).device
    xs_cpu = torch.stack([
        torch.from_numpy(
            np.transpose(
                (cv2.cvtColor(s.patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32))
                / np.array([0.229, 0.224, 0.225], dtype=np.float32),
                (2, 0, 1),
            )
        )
        for s in samples
    ])

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred_chunks = []
    with torch.no_grad():
        for start in range(0, len(samples), 32):
            xb = xs_cpu[start : start + 32].to(dev, non_blocking=True)
            coords_b, _ = model(xb)
            pred_chunks.append(coords_b.detach().cpu())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
    pred_kps = torch.cat(pred_chunks, dim=0).numpy()

    by_tier: dict[str, list[float]] = {"4K": [], "1080p": [], "720p": []}
    kp_errs_by_tier: dict[str, list[float]] = {"4K": [], "1080p": [], "720p": []}
    wood_1080_errs: list[float] = []
    nonwood_1080_errs: list[float] = []

    from cv_metrology.broadcast_stills import keypoints_to_height_in

    for i, s in enumerate(samples):
        h_pred = keypoints_to_height_in(pred_kps[i])
        err_in = abs(h_pred - s.true_height_in)
        kp_px = float(np.linalg.norm(pred_kps[i] - s.keypoints_xy, axis=-1).mean())
        by_tier[s.resolution_tier].append(err_in)
        kp_errs_by_tier[s.resolution_tier].append(kp_px)
        if s.resolution_tier == "1080p":
            if s.tee_style == "natural_wood":
                wood_1080_errs.append(err_in)
            else:
                nonwood_1080_errs.append(err_in)

    summary = {"ms_per_patch": round(elapsed_ms, 3), "tiers": {}}
    all_errs = []
    for tier in ("4K", "1080p", "720p"):
        arr = np.asarray(by_tier[tier], dtype=np.float64)
        all_errs.extend(by_tier[tier])
        summary["tiers"][tier] = {
            "mae_in": round(float(np.mean(arr)), 4),
            "mae_mm": round(float(np.mean(arr) * 25.4), 2),
            "p95_in": round(float(np.percentile(arr, 95)), 4),
            "kp_px": round(float(np.mean(kp_errs_by_tier[tier])), 3),
        }
    all_arr = np.asarray(all_errs, dtype=np.float64)
    summary["overall_mae_in"] = round(float(np.mean(all_arr)), 4)
    summary["overall_mae_mm"] = round(float(np.mean(all_arr) * 25.4), 2)
    summary["overall_p95_in"] = round(float(np.percentile(all_arr, 95)), 4)
    summary["wood_1080p_mae_mm"] = round(float(np.mean(wood_1080_errs) * 25.4), 2)
    summary["painted_1080p_mae_mm"] = round(float(np.mean(nonwood_1080_errs) * 25.4), 2)
    return summary


def _eval_classical_on_samples(samples: list[TeedBallPatchSample]) -> dict:
    by_tier: dict[str, list[float]] = {"4K": [], "1080p": [], "720p": []}
    wood_1080_errs: list[float] = []
    nonwood_1080_errs: list[float] = []
    valid = 0
    t0 = time.perf_counter()
    for s in samples:
        pred = measure_patch_classical_opencv(s.patch_bgr)
        if pred is None:
            err_in = s.true_height_in  # missed detection fallback
        else:
            valid += 1
            err_in = abs(pred - s.true_height_in)
        by_tier[s.resolution_tier].append(err_in)
        if s.resolution_tier == "1080p":
            if s.tee_style == "natural_wood":
                wood_1080_errs.append(err_in)
            else:
                nonwood_1080_errs.append(err_in)
    ms_per_patch = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))
    summary = {
        "ms_per_patch": round(ms_per_patch, 3),
        "detection_rate": round(valid / max(1, len(samples)), 4),
        "tiers": {},
    }
    all_errs = []
    for tier in ("4K", "1080p", "720p"):
        arr = np.asarray(by_tier[tier], dtype=np.float64)
        all_errs.extend(by_tier[tier])
        summary["tiers"][tier] = {
            "mae_in": round(float(np.mean(arr)), 4),
            "mae_mm": round(float(np.mean(arr) * 25.4), 2),
            "p95_in": round(float(np.percentile(arr, 95)), 4),
        }
    all_arr = np.asarray(all_errs, dtype=np.float64)
    summary["overall_mae_in"] = round(float(np.mean(all_arr)), 4)
    summary["overall_mae_mm"] = round(float(np.mean(all_arr) * 25.4), 2)
    summary["overall_p95_in"] = round(float(np.percentile(all_arr, 95)), 4)
    summary["wood_1080p_mae_mm"] = round(float(np.mean(wood_1080_errs) * 25.4), 2)
    summary["painted_1080p_mae_mm"] = round(float(np.mean(nonwood_1080_errs) * 25.4), 2)
    return summary


def _evaluate_untouched_real_holdout_photos(
    stills: dict[str, np.ndarray],
    model_safe: BroadcastKeypointUNet,
) -> tuple[list[dict], list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, float, float, Optional[float]]]]:
    """
    Zero-synthetic-pixel evaluation directly on the untouched real golfer photographs:
    - `still_06_backswing_straw_hat` (two-tone blue/orange step tee, 1.278 in)
    - `still_07_tour_mike_weir_us_open` (PGA TOUR Mike Weir 2008 U.S. Open white tee, 1.024 in)
    Evaluated at Native 4K, Broadcast 1080p (0.50x + YUV 4:2:0), and 720p (0.333x + YUV 4:2:0).
    """
    results = []
    vis_items = []
    measurable_recs = [r for r in REAL_GOLFER_STILLS_MANIFEST if r.tee_measurable]

    for rec in measurable_recs:
        img_4k = stills[rec.still_id]
        bcx, bcy = float(rec.ball_cx_4k), float(rec.ball_cy_4k)
        br = float(rec.ball_radius_4k)
        tby = float(rec.tee_base_y_4k)
        true_h_in = float(rec.true_height_in)

        # Extract native 96x96 patch centered cleanly around the teed ball + tee shaft
        x0 = int(round(bcx - PATCH_SIZE * 0.5))
        y0 = int(round(bcy - PATCH_SIZE * 0.34))
        patch_4k = img_4k[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE].copy()
        gt_kps = np.array(
            [
                [bcx - x0, bcy - br - y0],
                [bcx - x0, bcy + br - y0],
                [bcx - br - x0, bcy - y0],
                [bcx + br - x0, bcy - y0],
                [bcx - x0, tby - y0],
            ],
            dtype=np.float32,
        )

        for tier, sf in (("4K", 1.0), ("1080p", 0.50), ("720p", 0.333)):
            if sf < 0.99:
                 blurred = cv2.GaussianBlur(patch_4k, (3, 3), 0.55 if tier == "1080p" else 0.85)
                 low = cv2.resize(
                     blurred,
                     (max(16, int(round(PATCH_SIZE * sf))), max(16, int(round(PATCH_SIZE * sf)))),
                     interpolation=cv2.INTER_AREA,
                 )
                 low = apply_yuv420_h264_simulation(low, jpeg_quality=66)
                 patch_eval = cv2.resize(low, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_CUBIC)
            else:
                patch_eval = patch_4k.copy()

            pred_unet_in, pred_kps = predict_patch_height_unet(model_safe, patch_eval)
            pred_opencv_in = measure_patch_classical_opencv(patch_eval)
            unet_err_mm = abs(pred_unet_in - true_h_in) * 25.4
            opencv_err_mm = abs((pred_opencv_in or 0.0) - true_h_in) * 25.4

            results.append(
                {
                    "still_id": rec.still_id,
                    "tier": tier,
                    "effective_ball_diam_px": round(2.0 * br * sf, 1),
                    "true_height_in": round(true_h_in, 4),
                    "true_height_mm": round(true_h_in * 25.4, 2),
                    "unet_pred_in": round(pred_unet_in, 4),
                    "unet_err_mm": round(unet_err_mm, 2),
                    "classical_opencv_pred_in": round(pred_opencv_in, 4) if pred_opencv_in is not None else None,
                    "classical_opencv_err_mm": round(opencv_err_mm, 2),
                }
            )
            if tier in ("4K", "1080p"):
                vis_items.append(
                    (rec.still_id, tier, patch_eval, gt_kps, pred_kps, true_h_in, pred_unet_in, pred_opencv_in)
                )

    return results, vis_items


def _plot_fig10_triage_grid(stills: dict[str, np.ndarray], triage: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=160)
    fig.suptitle(
        "Real Full-Body Broadcast Stills: Naive Full-Frame HSV Distractors vs. Kinematic ROI + Phase Gate",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    per_map = {d["still_id"]: d for d in triage["per_still"]}
    for idx, rec in enumerate(REAL_GOLFER_STILLS_MANIFEST):
        ax = axes[idx // 4, idx % 4]
        img = stills[rec.still_id]
        h4, w4 = img.shape[:2]
        s1080 = 1920.0 / float(w4)
        img_1080 = cv2.resize(img, (1920, int(round(h4 * s1080))), interpolation=cv2.INTER_AREA)
        vis = cv2.cvtColor(img_1080, cv2.COLOR_BGR2RGB)

        # Golfer stance box (cyan)
        gx, gy, gw, gh = [int(round(v * s1080)) for v in rec.golfer_bbox_4k]
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (0, 210, 255), 5)

        # Kinematic address ROI (green if accepted, orange-red if occluded/empty)
        rcx = int(round(rec.address_roi_center_4k[0] * s1080))
        rcy = int(round(rec.address_roi_center_4k[1] * s1080))
        info = per_map[rec.still_id]
        roi_color = (30, 235, 90) if info["gate_1080p_accepted"] else (245, 95, 40)
        cv2.rectangle(vis, (rcx - 56, rcy - 56), (rcx + 56, rcy + 56), roi_color, 6)

        # Naive Full-Frame HSV false-positive lock (magenta circle + X)
        nx, ny = info["naive_1080p_det_xy"]
        if nx >= 0:
            ix, iy = int(round(nx)), int(round(ny))
            cv2.circle(vis, (ix, iy), 38, (235, 40, 210), 6)
            cv2.line(vis, (ix - 26, iy - 26), (ix + 26, iy + 26), (235, 40, 210), 6)
            cv2.line(vis, (ix - 26, iy + 26), (ix + 26, iy - 26), (235, 40, 210), 6)

        ax.imshow(vis)
        ax.set_xticks([])
        ax.set_yticks([])
        status_tag = "ACCEPT (Measure)" if info["gate_1080p_accepted"] else f"REJECT ({info['gate_1080p_predicted_phase'].replace('_', ' ')})"
        short_name = (
            "TOUR: Mike Weir (U.S. Open)"
            if "mike_weir" in rec.still_id
            else ("TOUR: Ernie Els (Finish)" if "ernie_els" in rec.still_id else rec.still_id.replace("still_", "#").replace("_", " ")[:26])
        )
        ax.set_title(
            f"{short_name}\nGate: {status_tag}\nNaive HSV err: {info['naive_1080p_dist_to_tee_px']:.0f} px",
            fontsize=8.8,
            fontweight="bold" if info["gate_1080p_accepted"] else "normal",
            color="#146c2e" if info["gate_1080p_accepted"] else "#8a2d0b",
        )

    fig.text(
        0.5,
        0.015,
        "Cyan = Golfer Stance Anchor | Green/Orange Box = Native Kinematic Address ROI | Magenta X = Naive Full-Frame HSV False Lock (hats, shirts, shoes, markers). Photos: CC BY / CC BY-SA Wikimedia Commons.",
        ha="center",
        fontsize=9.2,
        style="italic",
        color="#333333",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig11_ablation(
    classical: dict,
    seed_only: dict,
    naive_aug: dict,
    safe_aug: dict,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=160)
    fig.suptitle(
        "Out-of-Scene Broadcast Tee-Height Accuracy: Distortion Multiplier & Tee-Color Generalization",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )

    tiers = ["4K (~40px ball)", "1080p (~20px ball)", "720p (~13px ball)"]
    t_keys = ["4K", "1080p", "720p"]
    x = np.arange(len(tiers))
    w = 0.19

    series = [
        ("Classical OpenCV (R-G Wood)", classical, "#7f8c8d"),
        ("UNet: Small Seed Only (1x, N=48)", seed_only, "#e67e22"),
        ("UNet: Naive Aspect-Stretch Aug (40x)", naive_aug, "#c0392b"),
        ("UNet: Metrology-Safe Broadcast Aug (40x)", safe_aug, "#1e8449"),
    ]

    for i, (label, d, col) in enumerate(series):
        vals = [d["tiers"][k]["mae_mm"] for k in t_keys]
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() * 0.5,
                v + 0.18,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax1.axhline(2.54, color="#2c3e50", linestyle="--", linewidth=1.1, label='0.10" (2.54 mm) Broadcast Budget')
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontsize=9.8)
    ax1.set_ylabel("Out-of-Scene Tee-Height MAE (mm, lower is better)", fontsize=10)
    ax1.set_title("A. Resolution Pyramid & Augmentation Regime (Unseen Scenes)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.2, loc="upper left")
    ymax1 = max(max(d["tiers"][k]["mae_mm"] for k in t_keys) for _, d, _ in series)
    ax1.set_ylim(0, ymax1 * 1.34)

    # Panel B: 1080p Natural Wood vs. Painted/White/Two-Tone Step Tees
    groups = ["Natural Wood Tees (1080p)", "Painted / White / Step Tees (1080p)"]
    gx = np.arange(len(groups))
    for i, (label, d, col) in enumerate(series):
        vals = [d["wood_1080p_mae_mm"], d["painted_1080p_mae_mm"]]
        bars = ax2.bar(gx + (i - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() * 0.5,
                v + 0.18,
                f"{v:.1f} mm",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax2.axhline(2.54, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=10)
    ax2.set_ylabel("1080p Broadcast MAE (mm, lower is better)", fontsize=10)
    ax2.set_title("B. Why Chromatic R-G Breaks on TOUR White & Step Tees", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ymax2 = max(max(d["wood_1080p_mae_mm"], d["painted_1080p_mae_mm"]) for _, d, _ in series)
    ax2.set_ylim(0, ymax2 * 1.22)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fig12_real_holdout(vis_items: list, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6), dpi=160)
    fig.suptitle(
        "Zero-Synthetic-Pixel Holdout Test on Untouched Real Golfer Photos (4K Master vs. 1080p 4:2:0 Broadcast)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    for ax, (sid, tier, patch_bgr, gt_kps, pred_kps, true_in, unet_in, ocv_in) in zip(axes, vis_items):
        rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)

        # Plot ground-truth landmarks (green circles) and UNet Soft-Argmax predictions (gold stars)
        ax.scatter(gt_kps[:4, 0], gt_kps[:4, 1], c="#2ecc71", s=38, marker="o", label="4K Ground Truth")
        ax.plot([gt_kps[1, 0], gt_kps[4, 0]], [gt_kps[1, 1], gt_kps[4, 1]], color="#2ecc71", linewidth=2.2)
        ax.scatter([gt_kps[4, 0]], [gt_kps[4, 1]], c="#2ecc71", s=52, marker="s")

        ax.scatter(pred_kps[:4, 0], pred_kps[:4, 1], c="#f1c40f", edgecolors="#111111", s=55, marker="*", zorder=5, label="UNet Soft-Argmax")
        ax.plot([pred_kps[1, 0], pred_kps[4, 0]], [pred_kps[1, 1], pred_kps[4, 1]], color="#f39c12", linestyle="--", linewidth=2.0, zorder=4)
        ax.scatter([pred_kps[4, 0]], [pred_kps[4, 1]], c="#e74c3c", edgecolors="white", s=62, marker="D", zorder=6, label="Pred Tee Base")

        title_who = "Two-Tone Step Tee (#06)" if "06" in sid else "Mike Weir U.S. Open (#07)"
        ocv_str = f'{ocv_in:.3f}" ({abs(ocv_in - true_in)*25.4:.1f}mm)' if ocv_in is not None else "missed"
        ax.set_title(
            f"{title_who} [{tier}]\nTrue: {true_in:.3f}\" | UNet: {unet_in:.3f}\" ({abs(unet_in-true_in)*25.4:.1f}mm)\nOpenCV R-G: {ocv_str}",
            fontsize=8.7,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].legend(loc="upper right", fontsize=7.6, framealpha=0.88)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading 8 real public-license 4K golfer tee-shot stills...")
    stills = ensure_real_stills_cached(DATA_DIR)

    print("2. Running full-frame distractor & kinematic swing-phase gate audit...")
    triage_res = _evaluate_fullframe_triage_and_distractors(stills)
    print(
        f"   Naive 1080p valid locks: {triage_res['naive_fullframe_1080p_valid_locks']}/2 | "
        f"Kinematic Gate 1080p exact: {triage_res['kinematic_gate_1080p_exact_matches']}/8 | "
        f"160-frame F1: {triage_res['perturbed_160_frame_1080p_stress_test']['f1']}"
    )

    print("3. Building leave-scene-out real-turf counterfactual & 40x distortion datasets...")
    rng = np.random.default_rng(42)
    train_recs = [r for r in REAL_GOLFER_STILLS_MANIFEST if not r.tee_measurable]
    test_recs = [r for r in REAL_GOLFER_STILLS_MANIFEST if r.tee_measurable]
    train_turf = _extract_real_turf_bank(stills, train_recs, rng, crops_per_still=10)
    test_turf = _extract_real_turf_bank(stills, test_recs, rng, crops_per_still=12)

    seed_48, naive_1920, safe_1920, val_120, test_360 = _build_seed_and_augmented_sets(train_turf, test_turf)

    print("4. Training & evaluating models (GTX 1660 Ti CUDA if available)...")
    classical_eval = _eval_classical_on_samples(test_360)

    # Small seed (48 patches)
    m_seed, info_seed = train_keypoint_unet(seed_48, val_120, epochs=50, batch_size=16, lr=2.5e-3, base_ch=16, seed=42)
    seed_eval = _eval_unet_on_samples(m_seed, test_360)
    print(f"   Seed Only (1x): {info_seed['train_seconds']}s | 1080p MAE={seed_eval['tiers']['1080p']['mae_mm']} mm")
    del m_seed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Naive non-isotropic classification aug (1,920 patches)
    m_naive, info_naive = train_keypoint_unet(naive_1920, val_120, epochs=18, batch_size=32, lr=2.5e-3, base_ch=16, seed=42)
    naive_eval = _eval_unet_on_samples(m_naive, test_360)
    print(f"   Naive Aug (40x): {info_naive['train_seconds']}s | 1080p MAE={naive_eval['tiers']['1080p']['mae_mm']} mm")
    del m_naive
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Metrology-safe broadcast distortion multiplier (1,920 patches)
    m_safe, info_safe = train_keypoint_unet(safe_1920, val_120, epochs=18, batch_size=32, lr=2.5e-3, base_ch=16, seed=42)
    safe_eval = _eval_unet_on_samples(m_safe, test_360)
    print(f"   Metrology-Safe Aug (40x): {info_safe['train_seconds']}s | 1080p MAE={safe_eval['tiers']['1080p']['mae_mm']} mm")

    # Measure CPU single-patch latency too for fair runtime comparison against OpenCV
    m_safe_cpu = BroadcastKeypointUNet(base_ch=16, num_keypoints=5)
    m_safe_cpu.load_state_dict({k: v.cpu() for k, v in m_safe.state_dict().items()})
    m_safe_cpu.eval()
    cpu_times = []
    for s in test_360[:40]:
        t0 = time.perf_counter()
        predict_patch_height_unet(m_safe_cpu, s.patch_bgr)
        cpu_times.append((time.perf_counter() - t0) * 1000.0)
    safe_eval["cpu_p50_ms_per_patch"] = round(float(np.median(cpu_times)), 3)

    print("5. Evaluating untouched real holdout photos (still_06 & Mike Weir U.S. Open still_07)...")
    real_holdout_res, vis_items = _evaluate_untouched_real_holdout_photos(stills, m_safe)

    print("6. Rendering figures 10, 11, 12...")
    _plot_fig10_triage_grid(stills, triage_res, FIGURES_DIR / "10_real_stills_kinematic_triage.png")
    _plot_fig11_ablation(
        classical_eval,
        seed_eval,
        naive_eval,
        safe_eval,
        FIGURES_DIR / "11_distortion_multiplier_and_resolution_ablation.png",
    )
    _plot_fig12_real_holdout(vis_items, FIGURES_DIR / "12_real_tour_holdout_overlays.png")

    total_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "total_runtime_seconds": total_sec,
        "hardware": {
            "device": info_safe["device"],
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "unet_params": info_safe["params"],
        },
        "fullframe_triage_and_phase_gate": triage_res,
        "out_of_scene_ablation_360_patches": {
            "train_scenes": [r.still_id for r in train_recs],
            "held_out_test_scenes": [r.still_id for r in test_recs],
            "classical_opencv_c2f": classical_eval,
            "unet_seed_only_1x_48": {"train_info": info_seed, "metrics": seed_eval},
            "unet_naive_non_isotropic_40x_1920": {"train_info": info_naive, "metrics": naive_eval},
            "unet_metrology_safe_40x_1920": {"train_info": info_safe, "metrics": safe_eval},
        },
        "untouched_real_photos_holdout": real_holdout_res,
    }

    out_json = RESULTS_DIR / "broadcast_stills_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save concise markdown summary
    md_lines = [
        "# Part 5 — Real Full-Body Golfer Stills & Broadcast Distortion Multiplier Summary",
        "",
        f"- Runtime: `{total_sec}s` on `{payload['hardware']['gpu_name']}` (`BroadcastKeypointUNet`: `{info_safe['params']:,}` params)",
        f"- Full-frame 1080p Naive HSV valid ball locks: `{triage_res['naive_fullframe_1080p_valid_locks']}/2` vs. Kinematic ROI + Phase Gate: `{triage_res['kinematic_gate_1080p_exact_matches']}/8` (`160`-frame F1 = `{triage_res['perturbed_160_frame_1080p_stress_test']['f1']}`)",
        "",
        "## Out-of-Scene Resolution & Augmentation Ablation (`N = 360` unseen Torrey Pines / Course patches)",
        "",
        "| Method | 4K MAE (mm) | 1080p MAE (mm) | 720p MAE (mm) | 1080p Wood (mm) | 1080p Painted/White (mm) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Classical OpenCV C2F (R-G) | {classical_eval['tiers']['4K']['mae_mm']} | {classical_eval['tiers']['1080p']['mae_mm']} | {classical_eval['tiers']['720p']['mae_mm']} | {classical_eval['wood_1080p_mae_mm']} | {classical_eval['painted_1080p_mae_mm']} |",
        f"| UNet Small Seed Only (1x, N=48) | {seed_eval['tiers']['4K']['mae_mm']} | {seed_eval['tiers']['1080p']['mae_mm']} | {seed_eval['tiers']['720p']['mae_mm']} | {seed_eval['wood_1080p_mae_mm']} | {seed_eval['painted_1080p_mae_mm']} |",
        f"| UNet Naive Aspect-Stretch Aug (40x) | {naive_eval['tiers']['4K']['mae_mm']} | {naive_eval['tiers']['1080p']['mae_mm']} | {naive_eval['tiers']['720p']['mae_mm']} | {naive_eval['wood_1080p_mae_mm']} | {naive_eval['painted_1080p_mae_mm']} |",
        f"| **UNet Metrology-Safe Broadcast Aug (40x)** | **{safe_eval['tiers']['4K']['mae_mm']}** | **{safe_eval['tiers']['1080p']['mae_mm']}** | **{safe_eval['tiers']['720p']['mae_mm']}** | **{safe_eval['wood_1080p_mae_mm']}** | **{safe_eval['painted_1080p_mae_mm']}** |",
    ]
    (RESULTS_DIR / "broadcast_stills_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
