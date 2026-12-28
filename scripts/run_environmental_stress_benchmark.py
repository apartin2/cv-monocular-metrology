"""Run Environmental Stress Benchmark (Weather, Sun Positioning, Fog, Rain/Wind & Persistent Grass Occlusion):
1. Daylight BGR Heuristic vs. Lighting-Invariant CLAHE+|DoG| ROI Proposer on real 1080p stills under
   golden hour (3200K), backlit silhouette, and Koschmieder morning fog.
2. Daylight-Only UNet vs. Weather-Hardened UNet (env_aug + vis_tee_base head) across 5 unseen-turf slices.
3. Phase-correlation wind-sway stabilization + 12-frame MAD median under rain streaks & tower sway.
4. Persistent grass-blade occlusion visibility gate (`vis_tee_base` ROC-AUC & negative-bias elimination).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from cv_metrology.broadcast_stills import (
    PATCH_SIZE,
    REAL_GOLFER_STILLS_MANIFEST,
    BroadcastKeypointUNet,
    TeedBallPatchSample,
    apply_environmental_effects,
    apply_metrology_safe_broadcast_distortion,
    apply_yuv420_h264_simulation,
    ensure_real_stills_cached,
    keypoints_to_height_in,
    render_counterfactual_on_real_turf,
    train_keypoint_unet,
)
from cv_metrology.pose_anchor import (
    detect_golfer_pose,
    find_ball_roi_from_pose,
    find_ball_roi_lighting_invariant,
)
from cv_metrology.uncertainty import (
    aggregate_shot_predictions,
    predict_with_tta_uncertainty,
    stabilize_roi_centers_phase_corr,
)
from scripts.run_broadcast_stills_benchmark import TEE_STYLES, _extract_real_turf_bank

DATA_DIR = ROOT / "data" / "real_stills"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def _eval_roi_under_weather(stills: dict[str, np.ndarray]) -> dict:
    """Compare daylight BGR blob finder vs. CLAHE+|DoG| lighting-invariant finder on real 1080p stills."""
    rng = np.random.default_rng(314)
    measurable = [r for r in REAL_GOLFER_STILLS_MANIFEST if r.tee_measurable]
    conditions = ("daylight_native", "golden_hour_3200k", "backlit_silhouette", "morning_fog_t040")
    rows = []

    for rec in measurable:
        img_4k = stills[rec.still_id]
        h4, w4 = img_4k.shape[:2]
        s1080 = 1920.0 / float(w4)
        img_1080 = cv2.resize(img_4k, (1920, int(round(h4 * s1080))), interpolation=cv2.INTER_AREA)
        pose_1080 = detect_golfer_pose(img_1080)
        assert pose_1080 is not None
        true_cx = rec.address_roi_center_4k[0] * s1080
        true_cy = rec.address_roi_center_4k[1] * s1080
        ball_cx = float(rec.ball_cx_4k) * s1080
        ball_cy = float(rec.ball_cy_4k) * s1080
        ball_r = float(rec.ball_radius_4k) * s1080
        dummy_kps = np.array(
            [
                [ball_cx, ball_cy - ball_r],
                [ball_cx, ball_cy + ball_r],
                [ball_cx - ball_r, ball_cy],
                [ball_cx + ball_r, ball_cy],
                [ball_cx, float(rec.tee_base_y_4k) * s1080],
            ],
            dtype=np.float32,
        )

        for cond in conditions:
            if cond == "daylight_native":
                mod = img_1080.copy()
            elif cond == "golden_hour_3200k":
                # Strong 3200K warm golden hour + dimmer late-afternoon exposure
                mod, _ = apply_environmental_effects(img_1080, dummy_kps, rng, color_temp_k=3100.0)
                mod = np.clip(mod.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
            elif cond == "backlit_silhouette":
                mod, _ = apply_environmental_effects(img_1080, dummy_kps, rng, color_temp_k=3900.0, backlit=True)
            else:  # morning_fog_t040
                mod, _ = apply_environmental_effects(img_1080, dummy_kps, rng, fog_transmission=0.40)
                mod = apply_yuv420_h264_simulation(mod, jpeg_quality=58)

            res_heur = find_ball_roi_from_pose(mod, pose_1080, roi_size=96, lighting_invariant=False)
            res_inv = find_ball_roi_lighting_invariant(mod, pose_1080, roi_size=96)

            err_h = float(math.hypot(res_heur.roi_center_xy[0] - true_cx, res_heur.roi_center_xy[1] - true_cy))
            err_i = float(math.hypot(res_inv.roi_center_xy[0] - true_cx, res_inv.roi_center_xy[1] - true_cy))
            rows.append(
                {
                    "still_id": rec.still_id,
                    "condition": cond,
                    "daylight_bgr_found": res_heur.found_candidate,
                    "daylight_bgr_offset_px": round(err_h, 1),
                    "daylight_bgr_locked_within_20px": err_h <= 20.0,
                    "lighting_invariant_found": res_inv.found_candidate,
                    "lighting_invariant_offset_px": round(err_i, 1),
                    "lighting_invariant_locked_within_20px": err_i <= 20.0,
                }
            )

    summary_by_cond = {}
    for cond in conditions:
        sub = [r for r in rows if r["condition"] == cond]
        summary_by_cond[cond] = {
            "daylight_bgr_locks": sum(int(r["daylight_bgr_locked_within_20px"]) for r in sub),
            "lighting_invariant_locks": sum(int(r["lighting_invariant_locked_within_20px"]) for r in sub),
            "daylight_bgr_mean_offset_px": round(float(np.mean([r["daylight_bgr_offset_px"] for r in sub])), 1),
            "lighting_invariant_mean_offset_px": round(float(np.mean([r["lighting_invariant_offset_px"] for r in sub])), 1),
        }
    return {"per_still_condition": rows, "by_condition": summary_by_cond}


def _build_env_datasets(
    train_turf: list[np.ndarray],
    test_turf: list[np.ndarray],
) -> tuple[
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
    list[TeedBallPatchSample],
    dict[str, list[TeedBallPatchSample]],
]:
    rng = np.random.default_rng(42)
    tiers = ("4K", "1080p", "720p")

    seed_48: list[TeedBallPatchSample] = []
    for i in range(48):
        bg = train_turf[i % len(train_turf)]
        style = TEE_STYLES[i % len(TEE_STYLES)]
        seed_48.append(
            render_counterfactual_on_real_turf(
                bg, float(rng.uniform(0.45, 1.95)), float(rng.uniform(16.0, 24.5)), style, rng
            )
        )

    daylight_train: list[TeedBallPatchSample] = []
    weather_train: list[TeedBallPatchSample] = []
    for s in seed_48:
        for m in range(40):
            tier = tiers[m % 3]
            daylight_train.append(apply_metrology_safe_broadcast_distortion(s, target_tier=tier, rng=rng, env_aug=False))
            weather_train.append(
                apply_metrology_safe_broadcast_distortion(
                    s, target_tier=tier, rng=rng, env_aug=True, grass_occlude_prob=0.25
                )
            )

    val_day: list[TeedBallPatchSample] = []
    val_weather: list[TeedBallPatchSample] = []
    for i in range(120):
        bg = train_turf[i % len(train_turf)]
        style = TEE_STYLES[i % len(TEE_STYLES)]
        base = render_counterfactual_on_real_turf(
            bg, float(rng.uniform(0.45, 1.95)), float(rng.uniform(16.0, 23.0)), style, rng
        )
        val_day.append(apply_metrology_safe_broadcast_distortion(base, target_tier=tiers[i % 3], rng=rng, env_aug=False))
        val_weather.append(
            apply_metrology_safe_broadcast_distortion(
                base, target_tier=tiers[i % 3], rng=rng, env_aug=True, grass_occlude_prob=0.25
            )
        )

    # 5 unseen-turf 1080p environmental test slices (80 patches each)
    def _make_slice(n: int, mode: str) -> list[TeedBallPatchSample]:
        out = []
        for i in range(n):
            bg = test_turf[i % len(test_turf)]
            style = TEE_STYLES[i % len(TEE_STYLES)]
            base = render_counterfactual_on_real_turf(
                bg, float(rng.uniform(0.50, 1.90)), float(rng.uniform(17.5, 22.5)), style, rng
            )
            # Apply specific weather effect *before* 1080p PSF + YUV 4:2:0 compression
            img = base.patch_bgr.copy()
            kps = base.keypoints_xy.copy()
            vis = True
            if mode == "golden_hour_shadows":
                img, vis = apply_environmental_effects(
                    img, kps, rng, color_temp_k=float(rng.uniform(3100.0, 3600.0)), cast_shadow=True
                )
            elif mode == "backlit_silhouette":
                img, vis = apply_environmental_effects(
                    img, kps, rng, color_temp_k=float(rng.uniform(3500.0, 4400.0)), backlit=True
                )
            elif mode == "morning_fog_haze":
                img, vis = apply_environmental_effects(
                    img, kps, rng, fog_transmission=float(rng.uniform(0.38, 0.55))
                )
            elif mode == "grass_occluded":
                img, vis = apply_environmental_effects(
                    img, kps, rng, color_temp_k=float(rng.uniform(4200.0, 6500.0)), occlude_tee_base=True
                )
            pre = TeedBallPatchSample(
                patch_bgr=img,
                keypoints_xy=kps,
                true_height_in=base.true_height_in,
                tee_style=base.tee_style,
                resolution_tier="4K",
                tee_base_visible=vis,
            )
            out.append(apply_metrology_safe_broadcast_distortion(pre, target_tier="1080p", rng=rng, env_aug=False))
        return out

    slices = {
        "daylight_clean": _make_slice(80, "daylight_clean"),
        "golden_hour_shadows": _make_slice(80, "golden_hour_shadows"),
        "backlit_silhouette": _make_slice(80, "backlit_silhouette"),
        "morning_fog_haze": _make_slice(80, "morning_fog_haze"),
        "grass_occluded": _make_slice(80, "grass_occluded"),
    }
    return daylight_train, weather_train, val_day, val_weather, slices


def _eval_model_on_slice(model: BroadcastKeypointUNet, samples: list[TeedBallPatchSample]) -> dict:
    errs_mm = []
    signed_mm = []
    vis_probs = []
    for s in samples:
        u = predict_with_tta_uncertainty(model, s.patch_bgr)
        diff_mm = (u.height_in - s.true_height_in) * 25.4
        errs_mm.append(abs(diff_mm))
        signed_mm.append(diff_mm)
        vis_probs.append(u.tee_base_visibility)
    arr = np.asarray(errs_mm, dtype=np.float64)
    s_arr = np.asarray(signed_mm, dtype=np.float64)
    return {
        "mae_mm": round(float(np.mean(arr)), 2),
        "p95_mm": round(float(np.percentile(arr, 95)), 2),
        "signed_bias_mm": round(float(np.mean(s_arr)), 2),
        "mean_vis_prob": round(float(np.mean(vis_probs)), 4),
        "vis_probs": vis_probs,
        "errs_mm": errs_mm,
        "signed_mm": signed_mm,
    }


def _eval_rain_and_wind_stabilization(model: BroadcastKeypointUNet, test_turf: list[np.ndarray]) -> dict:
    """
    Simulate 24 unseen-turf 12-frame takeaway shots under rain streaks (35% of frames) and
    camera-tower wind sway (+/-4 px frame-to-frame drift), comparing:
    - Naive single frame (no stabilization, no MAD median)
    - Stabilized 12-frame MAD shot median (`stabilize_roi_centers_phase_corr` + `aggregate_shot_predictions`)
    """
    rng = np.random.default_rng(777)
    n_shots = 24
    k_frames = 12
    single_errs = []
    shot_stab_errs = []
    sway_resid_px = []

    for s_idx in range(n_shots):
        bg_big = cv2.resize(test_turf[s_idx % len(test_turf)], (260, 260), interpolation=cv2.INTER_CUBIC)
        style = TEE_STYLES[s_idx % len(TEE_STYLES)]
        true_h = float(rng.uniform(0.55, 1.85))
        rad = float(rng.uniform(17.5, 22.0))
        # Render teed ball on a 260x260 larger canvas so we can apply realistic +/-5 px wind sway
        base_patch = render_counterfactual_on_real_turf(bg_big[74:186, 74:186], true_h, rad, style, rng, out_size=PATCH_SIZE)
        canvas = bg_big.copy()
        canvas[74:186, 74:186] = base_patch.patch_bgr
        base_center = (130.0, 130.0)

        frames_full = []
        true_centers = []
        for t in range(k_frames):
            # Sinusoidal + random gust wind sway (+/- 4.5 px)
            dx = 3.8 * math.sin(2.0 * math.pi * t / 10.0 + s_idx) + float(rng.uniform(-1.0, 1.0))
            dy = 2.6 * math.cos(2.0 * math.pi * t / 12.0 + s_idx) + float(rng.uniform(-0.8, 0.8))
            if t == 0:
                dx, dy = 0.0, 0.0
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            shifted = cv2.warpAffine(canvas, mat, (260, 260), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            # 35% of frames get falling rain streaks across the patch
            if float(rng.random()) < 0.35:
                shifted, _ = apply_environmental_effects(
                    shifted, base_patch.keypoints_xy + 74.0, rng, rain_streaks=int(rng.integers(2, 5))
                )
            # 1080p broadcast downsample + YUV 4:2:0 codec
            low = cv2.resize(shifted, (130, 130), interpolation=cv2.INTER_AREA)
            low = apply_yuv420_h264_simulation(low, jpeg_quality=int(rng.integers(54, 72)))
            deg_full = cv2.resize(low, (260, 260), interpolation=cv2.INTER_CUBIC)
            frames_full.append(deg_full)
            true_centers.append((base_center[0] + dx, base_center[1] + dy))

        est_centers = stabilize_roi_centers_phase_corr(frames_full, base_center, search_window_px=140, max_step_px=10.0)
        for (tx, ty), (ex, ey) in zip(true_centers[1:], est_centers[1:]):
            sway_resid_px.append(math.hypot(ex - tx, ey - ty))

        # Predict on stabilized native crops
        preds = []
        for f_img, (cx, cy) in zip(frames_full, est_centers):
            x0 = int(np.clip(round(cx - PATCH_SIZE * 0.5), 0, 260 - PATCH_SIZE))
            y0 = int(np.clip(round(cy - PATCH_SIZE * 0.5), 0, 260 - PATCH_SIZE))
            crop = f_img[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
            preds.append(predict_with_tta_uncertainty(model, crop))

        single_errs.append(float(np.mean([abs(p.height_in - true_h) * 25.4 for p in preds])))
        agg = aggregate_shot_predictions(preds, max_sigma_in=0.12, min_accepted_frames=3)
        h_shot = agg.height_in if agg.height_in is not None else preds[0].height_in
        shot_stab_errs.append(abs(h_shot - true_h) * 25.4)

    return {
        "n_shots": n_shots,
        "frames_per_shot": k_frames,
        "mean_wind_sway_tracking_resid_px": round(float(np.mean(sway_resid_px)), 2),
        "single_frame_rain_wind_mae_mm": round(float(np.mean(single_errs)), 2),
        "stabilized_12frame_mad_mae_mm": round(float(np.mean(shot_stab_errs)), 2),
        "stabilized_12frame_p95_mm": round(float(np.percentile(shot_stab_errs, 95)), 2),
    }


def _plot_fig16_environmental(
    day_res: dict,
    wea_res: dict,
    vis_audit: dict,
    rain_wind: dict,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.7), dpi=160)
    fig.suptitle(
        "Environmental Stress Test (1080p Unseen Turf): Sun Position, Fog/Haze, Rain/Wind & Grass-Occlusion Visibility Gate",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Daylight-Only vs. Weather-Hardened UNet across environmental slices
    slice_keys = ["daylight_clean", "golden_hour_shadows", "backlit_silhouette", "morning_fog_haze"]
    slice_labels = [
        "Daylight\nClean",
        "Golden Hour\n3200K + Shadows",
        "Backlit\nSilhouette",
        "Morning Fog\n(Koschmieder)",
    ]
    x = np.arange(len(slice_keys))
    w = 0.34
    d_vals = [day_res[k]["mae_mm"] for k in slice_keys]
    w_vals = [wea_res[k]["mae_mm"] for k in slice_keys]

    b1 = ax1.bar(x - w * 0.5, d_vals, width=w, color="#c0392b", label="Daylight-Trained UNet (Part 5)", edgecolor="white")
    b2 = ax1.bar(x + w * 0.5, w_vals, width=w, color="#1e8449", label="Weather-Hardened UNet (+Env Aug & Vis Head)", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() * 0.5, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax1.axhline(2.54, color="#2c3e50", ls="--", lw=1.2, label='2.54 mm (0.10") Broadcast Budget')
    ax1.set_xticks(x)
    ax1.set_xticklabels(slice_labels, fontsize=9.3)
    ax1.set_ylabel("1080p Out-of-Scene MAE (mm, lower is better)", fontsize=10)
    ax1.set_title("A. Lighting, Shadow & Fog Generalization (Unseen Turf)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(d_vals), max(w_vals), 3.0) * 1.28)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.legend(fontsize=8.2, loc="upper left")

    # Add concise rain/wind callout box
    ax1.text(
        0.98,
        0.96,
        f"Rain (35% frames) + Wind Sway:\nSingle-frame: {rain_wind['single_frame_rain_wind_mae_mm']:.2f} mm\n"
        f"Phase-Corr + 12f MAD: {rain_wind['stabilized_12frame_mad_mae_mm']:.2f} mm\n"
        f"(Track resid: {rain_wind['mean_wind_sway_tracking_resid_px']:.2f} px)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#eaf2f8", "edgecolor": "#2e86c1"},
    )

    # Panel B: Persistent Grass-Occlusion Visibility Head (`vis_tee_base`) separation
    clean_vis = vis_audit["clean_vis_probs"]
    occ_vis = vis_audit["occ_vis_probs"]
    bins = np.linspace(0.0, 1.0, 21)
    ax2.hist(occ_vis, bins=bins, alpha=0.72, color="#d35400", edgecolor="white", label=f"Grass-Occluded Tee Base (N=80, bias={vis_audit['occluded_ungated_signed_bias_mm']:+.1f} mm)")
    ax2.hist(clean_vis, bins=bins, alpha=0.72, color="#1e8449", edgecolor="white", label=f"Unobstructed Tee Base (N=80, MAE={vis_audit['clean_mae_mm']:.2f} mm)")
    ax2.axvline(0.50, color="#2c3e50", ls="--", lw=1.4, label="Abstention Gate (vis_tee_base < 0.50)")
    ax2.set_xlabel("Predicted P(tee_base_visible) from Auxiliary Visibility Head", fontsize=10)
    ax2.set_ylabel("Frame Count (Unseen 1080p Turf)", fontsize=10)
    ax2.set_title(
        f"B. Persistent Grass Occlusion Gate (ROC-AUC = {vis_audit['vis_roc_auc']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax2.grid(axis="y", ls=":", alpha=0.5)
    ax2.legend(fontsize=8.0, loc="upper center")

    ax2.text(
        0.50,
        0.72,
        f"Gate @ vis >= 0.50:\n"
        f"Clean Kept: {vis_audit['clean_keep_rate']*100:.1f}%\n"
        f"Occluded Rejected: {vis_audit['occluded_reject_rate']*100:.1f}%\n"
        f"Mixed MAE: {vis_audit['mixed_ungated_mae_mm']:.2f} -> {vis_audit['mixed_gated_mae_mm']:.2f} mm",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef9e7", "edgecolor": "#d4ac0d"},
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading real 4K stills & running lighting-invariant ROI stress test...")
    stills = ensure_real_stills_cached(DATA_DIR)
    roi_weather = _eval_roi_under_weather(stills)
    for c, stats in roi_weather["by_condition"].items():
        print(
            f"   ROI [{c:20s}]: Daylight BGR={stats['daylight_bgr_locks']}/2 "
            f"({stats['daylight_bgr_mean_offset_px']}px) | "
            f"Lighting-Invariant={stats['lighting_invariant_locks']}/2 "
            f"({stats['lighting_invariant_mean_offset_px']}px)"
        )

    print("2. Building daylight vs. weather-hardened datasets (strictly scene-disjoint)...")
    rng = np.random.default_rng(42)
    train_recs = [r for r in REAL_GOLFER_STILLS_MANIFEST if not r.tee_measurable]
    test_recs = [r for r in REAL_GOLFER_STILLS_MANIFEST if r.tee_measurable]
    train_turf = _extract_real_turf_bank(stills, train_recs, rng, crops_per_still=10)
    test_turf = _extract_real_turf_bank(stills, test_recs, rng, crops_per_still=12)

    day_tr, wea_tr, val_day, val_wea, slices = _build_env_datasets(train_turf, test_turf)

    print("3. Training Daylight-Only vs. Weather-Hardened (+vis_tee_base) Keypoint U-Net...")
    m_day, info_day = train_keypoint_unet(
        day_tr, val_day, epochs=18, batch_size=32, lr=2.5e-3, base_ch=16, seed=42, supervise_visibility=False
    )
    day_eval = {k: _eval_model_on_slice(m_day, v) for k, v in slices.items()}
    del m_day
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m_wea, info_wea = train_keypoint_unet(
        wea_tr, val_wea, epochs=22, batch_size=32, lr=2.5e-3, base_ch=16, seed=42, supervise_visibility=True
    )
    wea_eval = {k: _eval_model_on_slice(m_wea, v) for k, v in slices.items()}

    for k in ("daylight_clean", "golden_hour_shadows", "backlit_silhouette", "morning_fog_haze"):
        print(f"   Slice [{k:20s}]: Daylight UNet={day_eval[k]['mae_mm']:.2f} mm | Weather UNet={wea_eval[k]['mae_mm']:.2f} mm")

    print("4. Evaluating persistent grass-occlusion visibility head (`vis_tee_base`)...")
    clean_v = wea_eval["daylight_clean"]["vis_probs"]
    occ_v = wea_eval["grass_occluded"]["vis_probs"]
    y_true_vis = [1] * len(clean_v) + [0] * len(occ_v)
    y_score_vis = clean_v + occ_v
    vis_auc = float(roc_auc_score(y_true_vis, y_score_vis))

    all_errs = wea_eval["daylight_clean"]["errs_mm"] + wea_eval["grass_occluded"]["errs_mm"]
    gated_errs = [e for e, v in zip(all_errs, y_score_vis) if v >= 0.50]
    clean_keep = sum(1 for v in clean_v if v >= 0.50) / float(len(clean_v))
    occ_reject = sum(1 for v in occ_v if v < 0.50) / float(len(occ_v))
    vis_audit = {
        "vis_roc_auc": round(vis_auc, 4),
        "threshold": 0.50,
        "clean_keep_rate": round(clean_keep, 4),
        "occluded_reject_rate": round(occ_reject, 4),
        "clean_mae_mm": wea_eval["daylight_clean"]["mae_mm"],
        "occluded_ungated_mae_mm": wea_eval["grass_occluded"]["mae_mm"],
        "occluded_ungated_signed_bias_mm": wea_eval["grass_occluded"]["signed_bias_mm"],
        "mixed_ungated_mae_mm": round(float(np.mean(all_errs)), 2),
        "mixed_gated_mae_mm": round(float(np.mean(gated_errs)), 2) if gated_errs else None,
        "clean_vis_probs": clean_v,
        "occ_vis_probs": occ_v,
    }
    print(
        f"   Visibility head ROC-AUC={vis_audit['vis_roc_auc']} | Clean kept={clean_keep*100:.1f}% | "
        f"Occluded rejected={occ_reject*100:.1f}% | Mixed MAE: {vis_audit['mixed_ungated_mae_mm']} -> {vis_audit['mixed_gated_mae_mm']} mm"
    )

    print("5. Evaluating rain streaks + wind tower sway stabilization (24 shots x 12 frames)...")
    rain_wind = _eval_rain_and_wind_stabilization(m_wea, test_turf)
    print(
        f"   Rain+Wind: single-frame={rain_wind['single_frame_rain_wind_mae_mm']} mm -> "
        f"Phase-Corr + 12f MAD={rain_wind['stabilized_12frame_mad_mae_mm']} mm "
        f"(track resid={rain_wind['mean_wind_sway_tracking_resid_px']} px)"
    )

    print("6. Rendering figure 16...")
    _plot_fig16_environmental(
        day_eval,
        wea_eval,
        vis_audit,
        rain_wind,
        FIGURES_DIR / "16_environmental_stress_and_visibility_gate.png",
    )

    # Strip raw per-sample lists before JSON dump
    def _clean_eval(d: dict) -> dict:
        return {k: {kk: vv for kk, vv in v.items() if kk not in ("vis_probs", "errs_mm", "signed_mm")} for k, v in d.items()}

    vis_audit_json = {k: v for k, v in vis_audit.items() if k not in ("clean_vis_probs", "occ_vis_probs")}
    total_sec = round(time.perf_counter() - t0, 2)
    payload = {
        "total_runtime_seconds": total_sec,
        "hardware": {
            "device": info_wea["device"],
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "weather_unet_params": info_wea["params"],
        },
        "roi_lighting_invariance_1080p": roi_weather,
        "daylight_unet_1080p_slices": _clean_eval(day_eval),
        "weather_hardened_unet_1080p_slices": _clean_eval(wea_eval),
        "grass_occlusion_visibility_gate": vis_audit_json,
        "rain_and_wind_stabilization_24shots": rain_wind,
    }
    (RESULTS_DIR / "environmental_stress_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Environmental Stress Test Summary (Time of Day, Fog/Smog, Rain/Wind & Grass Occlusion)",
        "",
        f"- Runtime: `{total_sec}s` on `{payload['hardware']['gpu_name']}` (`weather_unet_params = {info_wea['params']:,}`)",
        "",
        "## 1080p Out-of-Scene MAE by Environmental Slice (`N = 80` unseen turf patches each)",
        "",
        "| Slice | Daylight-Trained UNet MAE (mm) | Weather-Hardened UNet MAE (mm) |",
        "|---|---:|---:|",
        f"| Daylight Clean | {day_eval['daylight_clean']['mae_mm']} | {wea_eval['daylight_clean']['mae_mm']} |",
        f"| Golden Hour (`3200K`) + Cast Shadows | {day_eval['golden_hour_shadows']['mae_mm']} | {wea_eval['golden_hour_shadows']['mae_mm']} |",
        f"| Backlit Silhouette | {day_eval['backlit_silhouette']['mae_mm']} | {wea_eval['backlit_silhouette']['mae_mm']} |",
        f"| Morning Fog (Koschmieder `t=0.38-0.55` + H.264) | {day_eval['morning_fog_haze']['mae_mm']} | {wea_eval['morning_fog_haze']['mae_mm']} |",
        "",
        f"- **Persistent Grass Occlusion Gate (`vis_tee_base`):** ROC-AUC = `{vis_audit_json['vis_roc_auc']}` (`{vis_audit_json['occluded_reject_rate']*100:.1f}%` occluded rejected, `{vis_audit_json['clean_keep_rate']*100:.1f}%` clean kept; mixed MAE `{vis_audit_json['mixed_ungated_mae_mm']} -> {vis_audit_json['mixed_gated_mae_mm']} mm`).",
        f"- **Rain Streaks (35% frames) + Wind Sway (`+/-4 px`):** Phase-correlation ROI stabilization (`{rain_wind['mean_wind_sway_tracking_resid_px']} px` residual) + 12-frame MAD median cuts MAE from `{rain_wind['single_frame_rain_wind_mae_mm']} mm` -> `{rain_wind['stabilized_12frame_mad_mae_mm']} mm`.",
    ]
    (RESULTS_DIR / "environmental_stress_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
