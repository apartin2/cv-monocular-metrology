"""Run the hardened synthetic broadcast monocular metrology benchmark (with PR curve & confusion matrix)."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN, expected_sigma_in
from cv_metrology.pipeline import (
    MetrologyPipeline,
    NaiveSingleStageEstimator,
    PipelineConfig,
)
from cv_metrology.simulator import generate_clip


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
BLUE = "#2563EB"
RED = "#DC2626"
SLATE = "#64748B"


def _error_metrics(preds: list[float], truth: list[float]) -> dict[str, float]:
    errs = np.asarray(preds, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    abs_errs = np.abs(errs)
    return {
        "mae_in": float(np.mean(abs_errs)),
        "mae_mm": float(np.mean(abs_errs) * 25.4),
        "rmse_in": float(np.sqrt(np.mean(errs**2))),
        "p95_abs_err_in": float(np.percentile(abs_errs, 95)),
        "signed_bias_in": float(np.mean(errs)),
    }


def _plot_ablation(ablation_rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=200)

    names = [r["short_label"] for r in ablation_rows]
    maes_mm = [r["mae_mm"] for r in ablation_rows]
    p95_mm = [r["p95_abs_err_in"] * 25.4 for r in ablation_rows]
    colors = [RED, SLATE, AMBER, NAVY]

    x = np.arange(len(names))
    bars = ax1.bar(x, maes_mm, color=colors, width=0.58)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=14, ha="right", fontsize=8.8)
    ax1.set_ylabel("Mean Absolute Error (mm, lower is better)")
    ax1.set_title("Hardened Ablation: MAE (N = 60 Realistic Clips)", fontweight="bold")
    ax1.set_ylim(0, max(maes_mm) * 1.28)
    ax1.grid(axis="y", alpha=0.25)
    for b, row in zip(bars, ablation_rows):
        ax1.annotate(
            f"{row['mae_mm']:.2f} mm\n({row['mae_in']:.3f}\")",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )

    bars2 = ax2.bar(x, p95_mm, color=colors, width=0.58, alpha=0.88)
    ax2.axhline(2.54, color=TEAL, ls="--", lw=1.4, label="0.10\" (2.54 mm) Target Tolerance")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=14, ha="right", fontsize=8.8)
    ax2.set_ylabel("95th Percentile Absolute Error (mm)")
    ax2.set_title("Tail Error Under Mild/Heavy Blur, JPEG & Occlusion", fontweight="bold")
    ax2.set_ylim(0, max(p95_mm) * 1.26)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    for b, row in zip(bars2, ablation_rows):
        v_in = row["p95_abs_err_in"]
        ax2.annotate(
            f"{v_in * 25.4:.1f} mm\n({v_in:.2f}\")",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0,
        )

    fig.suptitle(
        "Hardened Broadcast Simulation (JPEG + Optical Softening + Grazing/Tee Occlusion + ±2° Tilt Noise)",
        fontsize=11.4, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_zoom_uncertainty(zoom_data: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=200)

    diams = [z["ball_diam_px"] for z in zoom_data]
    emp_mae = [z["empirical_mae_in"] for z in zoom_data]
    emp_p95 = [z["empirical_p95_in"] for z in zoom_data]
    theo_1s_sub = [z["theoretical_sigma_subpx_in"] for z in zoom_data]
    theo_1s_int = [z["theoretical_sigma_int_in"] for z in zoom_data]

    ax.plot(diams, theo_1s_int, "--", color=RED, lw=1.8, label="Analytical 1σ — Integer Box (±1.0 px jitter)")
    ax.plot(diams, theo_1s_sub, "-.", color=TEAL, lw=1.9, label="Analytical 1σ — Sub-Pixel (±0.35 px jitter)")
    ax.plot(diams, emp_p95, "s:", color=AMBER, lw=1.8, markersize=5.5, label="Empirical P95 Error (Gated Multi-Frame)")
    ax.plot(diams, emp_mae, "o-", color=NAVY, lw=2.3, markersize=6.5, label="Empirical MAE (Gated Multi-Frame)")
    ax.axhline(0.10, color="#15803D", ls=":", lw=1.4, label="0.10\" (2.54 mm) Accuracy Budget")

    ax.set_xlabel("Reference Golf Ball Diameter in Frame (pixels — proxy for camera zoom)")
    ax.set_ylabel("Tee-Height Error (inches, lower is better)")
    ax.set_title("Camera Zoom Quantization Floor: Hardened Simulation vs. Pinhole Theory", fontsize=11.4, fontweight="bold")
    ax.set_xticks(diams)
    ax.set_ylim(0, max(max(theo_1s_int), max(emp_p95)) * 1.15)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_biases(
    elev_data: list[dict[str, Any]],
    occ_data: list[dict[str, Any]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=200)

    angs = [e["elevation_deg"] for e in elev_data]
    b_uncorr = [e["bias_uncorrected_in"] for e in elev_data]
    b_corr = [e["bias_corrected_in"] for e in elev_data]
    theo_uncorr = [e["theoretical_uncorrected_bias_in"] for e in elev_data]

    ax1.axhline(0.0, color="#0F172A", lw=1.0, alpha=0.5)
    ax1.plot(angs, theo_uncorr, "--", color=RED, lw=1.7, label="Theory: h·(cos(θ) − 1)")
    ax1.plot(angs, b_uncorr, "o-", color=AMBER, lw=2.1, markersize=6, label="Measured (Uncorrected)")
    ax1.plot(angs, b_corr, "s-", color=NAVY, lw=2.2, markersize=6, label="Measured (With 1/cos(θ) Fix)")
    ax1.set_xlabel("Camera Elevation Tilt Angle θ (degrees)")
    ax1.set_ylabel("Signed Height Bias (predicted − true, inches)")
    ax1.set_title("Foreshortening Bias vs. Camera Elevation (True h = 1.75\")", fontweight="bold")
    ax1.set_xticks(angs)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.4, frameon=True)

    occs = [o["grass_occlusion_in"] for o in occ_data]
    o_bias = [o["signed_bias_in"] for o in occ_data]
    ax2.axhline(0.0, color="#0F172A", lw=1.0, alpha=0.5)
    ax2.plot(occs, [-v for v in occs], "--", color=RED, lw=1.7, label="Idealized Hidden Base (−grass_occ)")
    ax2.plot(occs, o_bias, "o-", color=TEAL, lw=2.2, markersize=6.5, label="Measured Signed Bias")
    ax2.set_xlabel("Foreground Grass Occlusion Over Tee Base (inches)")
    ax2.set_ylabel("Signed Height Bias (predicted − true, inches)")
    ax2.set_title("Irreducible Turf-Occlusion Underestimation Bias", fontweight="bold")
    ax2.set_xticks(occs)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.4, frameon=True)

    fig.suptitle("Two Systematic Biases You Cannot Fix With More Training Frames", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_pr_and_confusion(
    precisions: np.ndarray,
    recalls: np.ndarray,
    pr_auc: float,
    roc_auc: float,
    op_prec: float,
    op_rec: float,
    base_rate: float,
    cm: dict[str, int],
    subtype_rates: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.5), dpi=200, gridspec_kw={"width_ratios": [1.2, 1.0, 1.15]})

    # Panel 1: Precision-Recall Curve
    ax1.plot(recalls, precisions, color=NAVY, lw=2.3, label=f"Composite Quality Score\n(PR-AUC = {pr_auc:.3f}, ROC-AUC = {roc_auc:.3f})")
    ax1.axhline(base_rate, color=SLATE, ls="--", lw=1.2, label=f"No-Skill Baseline ({base_rate:.2f} clean rate)")
    ax1.scatter([op_rec], [op_prec], color=RED, s=75, zorder=5,
                label=f"Gate Operating Point\n(P={op_prec:.3f}, R={op_rec:.3f})")
    ax1.set_xlabel("Recall (Clean Frames Kept)")
    ax1.set_ylabel("Precision (Accepted Frames Actually Clean)")
    ax1.set_title("Frame Gate Precision–Recall Curve", fontweight="bold")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.55, 1.03)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.9, frameon=True)

    # Panel 2: 2x2 Confusion Matrix Heatmap
    mat = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]], dtype=np.int64)
    labels_txt = [
        [f"TP = {cm['tp']}\n(Clean Kept)", f"FN = {cm['fn']}\n(Clean Dropped)"],
        [f"FP = {cm['fp']}\n(Bad Slipped)", f"TN = {cm['tn']}\n(Bad Caught)"],
    ]
    im = ax2.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(1, int(mat.max())))
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Accept", "Reject"], fontsize=9.2, fontweight="bold")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Clean\n(Actual +)", "Degraded\n(Actual −)"], fontsize=9.2, fontweight="bold")
    ax2.set_xlabel("Gate Prediction")
    ax2.set_title(f"2×2 Confusion Matrix (N = {cm['tp'] + cm['fp'] + cm['fn'] + cm['tn']:,})", fontweight="bold")
    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            txt_color = "white" if val > mat.max() * 0.55 else "#0F172A"
            ax2.text(j, i, labels_txt[i][j], ha="center", va="center", color=txt_color, fontsize=9.2, fontweight="bold")

    # Panel 3: Per-subtype rejection rate (where errors actually happen!)
    order = ["heavy_occ", "heavy_blur", "grazing_occ", "tee_occ", "mild_blur", "clean"]
    nice = {
        "heavy_occ": "Heavy Occ.",
        "heavy_blur": "Heavy Blur",
        "grazing_occ": "Grazing Occ.",
        "tee_occ": "Tee-Only Occ.",
        "mild_blur": "Mild Blur",
        "clean": "Clean (FP Drop)",
    }
    present = [k for k in order if k in subtype_rates]
    vals = [subtype_rates[k]["rejected_rate"] * 100.0 for k in present]
    bar_colors = [RED if k == "clean" else (TEAL if v >= 80 else AMBER) for k, v in zip(present, vals)]
    y_pos = np.arange(len(present))
    bars = ax3.barh(y_pos, vals, color=bar_colors, height=0.62)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f"{nice[k]} (n={subtype_rates[k]['n']})" for k in present], fontsize=8.3)
    ax3.set_xlabel("Rejection Rate (%)")
    ax3.set_title("Rejection Rate by Frame Subtype", fontweight="bold")
    ax3.set_xlim(0, 114)
    ax3.invert_yaxis()
    ax3.grid(axis="x", alpha=0.25)
    for b, v in zip(bars, vals):
        ax3.text(v + 1.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold")

    fig.suptitle("Frame Quality Gate Diagnostics: Realistic Overlap Across Blur & Occlusion Subtypes", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Experiment 1: Hardened Architecture Ablation (N=60 clips x 25 frames = 1,500 frames)
    # ------------------------------------------------------------------
    print("1. Running Hardened Architecture Ablation (N=60 realistic clips, 1,500 frames)...")
    n_clips = 60
    truths: list[float] = []
    preds_naive: list[float] = []
    preds_single_c2f: list[float] = []
    preds_multi_uncorr: list[float] = []
    preds_multi_corr: list[float] = []
    acc_rates_corr: list[float] = []
    lat_naive, lat_single, lat_multi = [], [], []

    y_clean_all: list[int] = []
    q_scores_all: list[float] = []
    accepted_all: list[int] = []
    subtype_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "rejected": 0})

    naive_est = NaiveSingleStageEstimator()
    gate_tp = gate_fp = gate_fn = gate_tn = 0

    for i in range(n_clips):
        true_h = float(rng.uniform(0.85, 2.45))
        ball_d = float(rng.uniform(22.0, 54.0))
        elev = float(rng.uniform(6.0, 26.0))
        # Realistic imperfect tilt estimate (±2° 1-sigma camera metadata error)
        est_elev = float(np.clip(elev + rng.normal(0.0, 2.0), 0.0, 75.0))
        clip = generate_clip(
            true_tee_height_in=true_h,
            ball_diam_px=ball_d,
            elevation_deg=elev,
            grass_occlusion_in=0.0,
            n_frames=25,
            n_blur=5,
            n_occluded=4,
            jitter_px=0.65,
            noise_std=2.8,
            realistic_mode=True,
            seed=1000 + i,
        )
        frames_bgr = [f.image_bgr for f in clip.frames]

        m_naive = naive_est.measure_frame(frames_bgr[0])
        lat_naive.append(m_naive.latency_ms)

        pipe_single = MetrologyPipeline(
            PipelineConfig(
                elevation_deg=est_elev,
                min_sharpness_laplacian=0.0,
                min_circularity=0.3,
                min_tee_snr=0.0,
                min_quality_score=0.0,
            )
        )
        m_single = pipe_single.measure_frame(frames_bgr[0])
        lat_single.append(m_single.latency_ms)

        pipe_uncorr = MetrologyPipeline(PipelineConfig(elevation_deg=0.0))
        r_uncorr = pipe_uncorr.measure_clip(frames_bgr, method_name="multiframe-uncorrected")

        pipe_corr = MetrologyPipeline(PipelineConfig(elevation_deg=est_elev))
        r_corr = pipe_corr.measure_clip(frames_bgr, method_name="multiframe-corrected")
        lat_multi.append(r_corr.p50_latency_ms)
        acc_rates_corr.append(r_corr.acceptance_rate)

        for f_gt, f_m in zip(clip.frames, r_corr.frame_results):
            is_c = 1 if f_gt.is_clean else 0
            y_clean_all.append(is_c)
            q_scores_all.append(float(f_m.quality_score))
            accepted_all.append(1 if f_m.accepted else 0)
            subtype_counts[f_gt.degradation_kind]["n"] += 1
            if not f_m.accepted:
                subtype_counts[f_gt.degradation_kind]["rejected"] += 1

            if f_gt.is_clean and f_m.accepted:
                gate_tp += 1
            elif (not f_gt.is_clean) and f_m.accepted:
                gate_fp += 1
            elif f_gt.is_clean and (not f_m.accepted):
                gate_fn += 1
            else:
                gate_tn += 1

        if all(v is not None for v in [m_naive.height_in, m_single.height_in, r_uncorr.height_in, r_corr.height_in]):
            truths.append(true_h)
            preds_naive.append(float(m_naive.height_in))
            preds_single_c2f.append(float(m_single.height_in))
            preds_multi_uncorr.append(float(r_uncorr.height_in))
            preds_multi_corr.append(float(r_corr.height_in))

    y_arr = np.asarray(y_clean_all, dtype=np.int64)
    q_arr = np.asarray(q_scores_all, dtype=np.float64)
    prec_curve, rec_curve, _ = precision_recall_curve(y_arr, q_arr)
    pr_auc = float(average_precision_score(y_arr, q_arr))
    roc_auc = float(roc_auc_score(y_arr, q_arr))
    gate_prec = gate_tp / max(1, gate_tp + gate_fp)
    gate_rec = gate_tp / max(1, gate_tp + gate_fn)
    gate_f1 = 2.0 * gate_prec * gate_rec / max(1e-9, gate_prec + gate_rec)
    base_rate = float(np.mean(y_arr))

    subtype_rates = {
        k: {
            "n": v["n"],
            "rejected": v["rejected"],
            "rejected_rate": float(v["rejected"] / max(1, v["n"])),
        }
        for k, v in subtype_counts.items()
    }

    ablation_rows = [
        {
            "method": "Naive Single-Frame Integer BBox",
            "short_label": "Naive 1-Frame\nInt. BBox",
            **_error_metrics(preds_naive, truths),
            "acceptance_rate": 1.0,
            "p50_frame_ms": float(np.percentile(lat_naive, 50)),
        },
        {
            "method": "Single-Frame C2F Sub-Pixel (Ungated, ±2° Tilt)",
            "short_label": "1-Frame C2F\nSub-Pixel (Ungated)",
            **_error_metrics(preds_single_c2f, truths),
            "acceptance_rate": 1.0,
            "p50_frame_ms": float(np.percentile(lat_single, 50)),
        },
        {
            "method": "Multi-Frame Gated C2F (No Angle Fix)",
            "short_label": "Multi-Frame Gated\n(No Angle Fix)",
            **_error_metrics(preds_multi_uncorr, truths),
            "acceptance_rate": float(np.mean(acc_rates_corr)),
            "p50_frame_ms": float(np.percentile(lat_multi, 50)),
        },
        {
            "method": "Multi-Frame Gated C2F (+ Noisy ±2° Angle Fix)",
            "short_label": "Multi-Frame Gated\n(+ ±2° Angle Fix)",
            **_error_metrics(preds_multi_corr, truths),
            "acceptance_rate": float(np.mean(acc_rates_corr)),
            "p50_frame_ms": float(np.percentile(lat_multi, 50)),
        },
    ]

    for row in ablation_rows:
        print(f"   {row['method']}: MAE={row['mae_mm']:.2f} mm ({row['mae_in']:.3f}\"), P95={row['p95_abs_err_in']:.3f}\", p50={row['p50_frame_ms']:.1f} ms")
    print(f"   Frame Gate: PR-AUC={pr_auc:.3f}, ROC-AUC={roc_auc:.3f} | P={gate_prec:.3f}, R={gate_rec:.3f}, F1={gate_f1:.3f} (TP={gate_tp}, FP={gate_fp}, FN={gate_fn}, TN={gate_tn})")
    for sk, sv in sorted(subtype_rates.items()):
        print(f"     subtype {sk:12s}: n={sv['n']:4d}, rejected={sv['rejected_rate']*100:5.1f}%")

    # ------------------------------------------------------------------
    # Experiment 2: Zoom / Resolution Quantization Sweep (hardened)
    # ------------------------------------------------------------------
    print("2. Running Zoom / Resolution Quantization Sweep (realistic_mode=True)...")
    zoom_grid = [14.0, 18.0, 24.0, 32.0, 44.0, 60.0]
    zoom_results: list[dict[str, Any]] = []
    for d_px in zoom_grid:
        z_preds, z_truth = [], []
        for j in range(10):
            th = float(rng.uniform(1.0, 2.2))
            clip = generate_clip(
                true_tee_height_in=th,
                ball_diam_px=d_px,
                elevation_deg=10.0,
                n_frames=20,
                n_blur=4,
                n_occluded=3,
                jitter_px=0.55,
                noise_std=2.8,
                realistic_mode=True,
                seed=2000 + int(d_px) * 100 + j,
            )
            pipe = MetrologyPipeline(
                PipelineConfig(elevation_deg=10.0, min_ball_diam_px=10.0, min_sharpness_laplacian=80.0, min_quality_score=0.48)
            )
            res = pipe.measure_clip([f.image_bgr for f in clip.frames])
            if res.height_in is not None:
                z_preds.append(res.height_in)
                z_truth.append(th)
        em = _error_metrics(z_preds, z_truth)
        ref_exposed_px = (1.60 / GOLF_BALL_DIAMETER_IN) * d_px * np.cos(np.deg2rad(10.0))
        zoom_results.append(
            {
                "ball_diam_px": d_px,
                "n_clips": len(z_preds),
                "empirical_mae_in": em["mae_in"],
                "empirical_p95_in": em["p95_abs_err_in"],
                "theoretical_sigma_subpx_in": expected_sigma_in(
                    ref_exposed_px, d_px, elevation_deg=10.0, sigma_exposed_px=0.35, sigma_ref_px=0.30
                ),
                "theoretical_sigma_int_in": expected_sigma_in(
                    ref_exposed_px, d_px, elevation_deg=10.0, sigma_exposed_px=1.0, sigma_ref_px=1.0
                ),
            }
        )
        print(f"   d={d_px:4.0f} px (n={len(z_preds)}): MAE={em['mae_in']:.3f}\", P95={em['p95_abs_err_in']:.3f}\"")

    # ------------------------------------------------------------------
    # Experiment 3a: Elevation Foreshortening Bias (0°..30°, exact angle isolated)
    # ------------------------------------------------------------------
    print("3. Running Elevation Angle & Grass Occlusion Bias Sweeps...")
    elev_grid = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0]
    elev_results: list[dict[str, Any]] = []
    for ang in elev_grid:
        u_errs, c_errs = [], []
        for j in range(6):
            clip = generate_clip(
                true_tee_height_in=1.75,
                ball_diam_px=38.0,
                elevation_deg=ang,
                grass_occlusion_in=0.0,
                n_frames=18,
                n_blur=2,
                n_occluded=2,
                realistic_mode=True,
                seed=3000 + int(ang) * 50 + j,
            )
            ru = MetrologyPipeline(PipelineConfig(elevation_deg=0.0)).measure_clip([f.image_bgr for f in clip.frames])
            rc = MetrologyPipeline(PipelineConfig(elevation_deg=ang)).measure_clip([f.image_bgr for f in clip.frames])
            if ru.height_in is not None and rc.height_in is not None:
                u_errs.append(ru.height_in - 1.75)
                c_errs.append(rc.height_in - 1.75)
        elev_results.append(
            {
                "elevation_deg": ang,
                "bias_uncorrected_in": float(np.mean(u_errs)),
                "bias_corrected_in": float(np.mean(c_errs)),
                "theoretical_uncorrected_bias_in": float(1.75 * (np.cos(np.deg2rad(ang)) - 1.0)),
            }
        )

    # ------------------------------------------------------------------
    # Experiment 3b: Grass-Blade Occlusion Bias (0.00"..0.35")
    # ------------------------------------------------------------------
    occ_grid = [0.00, 0.05, 0.10, 0.15, 0.25, 0.35]
    occ_results: list[dict[str, Any]] = []
    for occ in occ_grid:
        o_errs = []
        for j in range(6):
            clip = generate_clip(
                true_tee_height_in=1.75,
                ball_diam_px=38.0,
                elevation_deg=10.0,
                grass_occlusion_in=occ,
                n_frames=18,
                n_blur=2,
                n_occluded=2,
                realistic_mode=True,
                seed=4000 + int(occ * 100) * 10 + j,
            )
            rc = MetrologyPipeline(PipelineConfig(elevation_deg=10.0)).measure_clip([f.image_bgr for f in clip.frames])
            if rc.height_in is not None:
                o_errs.append(rc.height_in - 1.75)
        occ_results.append(
            {
                "grass_occlusion_in": occ,
                "signed_bias_in": float(np.mean(o_errs)),
                "mae_in": float(np.mean(np.abs(o_errs))),
            }
        )

    cm = {"tp": gate_tp, "fp": gate_fp, "fn": gate_fn, "tn": gate_tn}
    _plot_ablation(ablation_rows, FIGURES_DIR / "01_pipeline_ablation_mae.png")
    _plot_zoom_uncertainty(zoom_results, FIGURES_DIR / "02_zoom_resolution_uncertainty.png")
    _plot_biases(elev_results, occ_results, FIGURES_DIR / "03_elevation_and_occlusion_bias.png")
    _plot_pr_and_confusion(
        prec_curve, rec_curve, pr_auc, roc_auc,
        gate_prec, gate_rec, base_rate, cm, subtype_rates,
        FIGURES_DIR / "04_frame_gate_pr_and_confusion.png",
    )

    payload = {
        "realistic_mode": True,
        "tilt_noise_sigma_deg": 2.0,
        "total_simulated_frames_ablation": n_clips * 25,
        "valid_ablation_clips": len(truths),
        "frame_gate_metrics": {
            **cm,
            "precision": float(gate_prec),
            "recall": float(gate_rec),
            "f1": float(gate_f1),
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "clean_base_rate": base_rate,
            "subtype_rejection_rates": subtype_rates,
        },
        "ablation": ablation_rows,
        "zoom_sweep": zoom_results,
        "elevation_bias": elev_results,
        "grass_occlusion_bias": occ_results,
    }
    (RESULTS_DIR / "metrology_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Hardened Monocular Metrology Benchmark Summary (v2)",
        "",
        f"- **Ablation clips:** {len(truths)} / {n_clips} clips ({n_clips * 25:,} frames; JPEG + optical softening + mild/heavy blur + heavy/grazing/tee-only occlusion + ±2° tilt noise)",
        f"- **Frame quality gate:** PR-AUC = {pr_auc:.3f}, ROC-AUC = {roc_auc:.3f} | Operating point P = {gate_prec:.3f}, R = {gate_rec:.3f}, F1 = {gate_f1:.3f}",
        f"- **2×2 Confusion Matrix:** TP = {gate_tp}, FP = {gate_fp}, FN = {gate_fn}, TN = {gate_tn}",
        "",
        "| Method | MAE (in) | MAE (mm) | RMSE (in) | P95 Abs Err (in) | Signed Bias (in) | p50 ms/frame |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        lines.append(
            f"| {r['method']} | {r['mae_in']:.3f} | {r['mae_mm']:.2f} | {r['rmse_in']:.3f} | "
            f"{r['p95_abs_err_in']:.3f} | {r['signed_bias_in']:+.3f} | {r['p50_frame_ms']:.1f} |"
        )
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Done! Saved hardened v2 results and 4 figures.")


if __name__ == "__main__":
    main()
