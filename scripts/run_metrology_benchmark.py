"""Run the reproducible synthetic broadcast monocular metrology benchmark (3,000+ frames)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    ax1.set_title("Pipeline Ablation: MAE (N = 60 Mixed Broadcast Clips)", fontweight="bold")
    ax1.set_ylim(0, max(maes_mm) * 1.25)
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
    ax2.set_title("Tail Error Robustness Under Blur & Occlusion", fontweight="bold")
    ax2.set_ylim(0, max(p95_mm) * 1.24)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    for b, row in zip(bars2, ablation_rows):
        v_in = row["p95_abs_err_in"]
        ax2.annotate(
            f"{v_in * 25.4:.1f} mm\n({v_in:.2f}\")",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0,
        )

    fig.suptitle("Ablation: Why Coarse-to-Fine, Gating & Angle Correction Each Matter", fontsize=12, fontweight="bold", y=1.02)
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
    ax.set_title("Camera Zoom Quantization Floor: Empirical Error vs. Pinhole Theory", fontsize=11.5, fontweight="bold")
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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Experiment 1: Architecture Ablation (N=60 clips x 25 frames = 1,500 frames)
    # ------------------------------------------------------------------
    print("1. Running Architecture Ablation (N=60 varied broadcast clips, 1,500 frames)...")
    n_clips = 60
    truths: list[float] = []
    preds_naive: list[float] = []
    preds_single_c2f: list[float] = []
    preds_multi_uncorr: list[float] = []
    preds_multi_corr: list[float] = []
    acc_rates_corr: list[float] = []
    lat_naive, lat_single, lat_multi = [], [], []

    naive_est = NaiveSingleStageEstimator()
    gate_tp = gate_fp = gate_fn = gate_tn = 0

    for i in range(n_clips):
        true_h = float(rng.uniform(0.85, 2.45))
        ball_d = float(rng.uniform(22.0, 54.0))
        elev = float(rng.uniform(6.0, 26.0))
        clip = generate_clip(
            true_tee_height_in=true_h,
            ball_diam_px=ball_d,
            elevation_deg=elev,
            grass_occlusion_in=0.0,
            n_frames=25,
            n_blur=5,
            n_occluded=3,
            jitter_px=0.6,
            seed=1000 + i,
        )
        frames_bgr = [f.image_bgr for f in clip.frames]

        # Baseline 1: Naive single un-gated frame (index 0) integer bbox
        m_naive = naive_est.measure_frame(frames_bgr[0])
        lat_naive.append(m_naive.latency_ms)

        # Baseline 2: Single un-gated frame (index 0) coarse-to-fine sub-pixel + elevation fix
        pipe_single = MetrologyPipeline(
            PipelineConfig(elevation_deg=elev, min_sharpness_laplacian=0.0, min_circularity=0.3)
        )
        m_single = pipe_single.measure_frame(frames_bgr[0])
        lat_single.append(m_single.latency_ms)

        # Method 3: Multi-frame gated coarse-to-fine (UNCORRECTED angle = 0°)
        pipe_uncorr = MetrologyPipeline(PipelineConfig(elevation_deg=0.0))
        r_uncorr = pipe_uncorr.measure_clip(frames_bgr, method_name="multiframe-uncorrected")

        # Method 4: Multi-frame gated coarse-to-fine (+ elevation cos(theta) correction)
        pipe_corr = MetrologyPipeline(PipelineConfig(elevation_deg=elev))
        r_corr = pipe_corr.measure_clip(frames_bgr, method_name="multiframe-corrected")
        lat_multi.append(r_corr.p50_latency_ms)
        acc_rates_corr.append(r_corr.acceptance_rate)

        # Quality gate confusion counts (positive = clean frame accepted)
        for f_gt, f_m in zip(clip.frames, r_corr.frame_results):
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

    ablation_rows = [
        {
            "method": "Naive Single-Frame Integer BBox",
            "short_label": "Naive 1-Frame\nInt. BBox",
            **_error_metrics(preds_naive, truths),
            "acceptance_rate": 1.0,
            "p50_frame_ms": float(np.percentile(lat_naive, 50)),
        },
        {
            "method": "Single-Frame Coarse-to-Fine Sub-Pixel (+ Angle)",
            "short_label": "1-Frame C2F\nSub-Pixel (Ungated)",
            **_error_metrics(preds_single_c2f, truths),
            "acceptance_rate": 1.0,
            "p50_frame_ms": float(np.percentile(lat_single, 50)),
        },
        {
            "method": "Multi-Frame Gated C2F (Uncorrected Angle)",
            "short_label": "Multi-Frame Gated\n(No Angle Fix)",
            **_error_metrics(preds_multi_uncorr, truths),
            "acceptance_rate": float(np.mean(acc_rates_corr)),
            "p50_frame_ms": float(np.percentile(lat_multi, 50)),
        },
        {
            "method": "Multi-Frame Gated C2F (+ Elevation Fix)",
            "short_label": "Multi-Frame Gated\n(+ Angle Fix)",
            **_error_metrics(preds_multi_corr, truths),
            "acceptance_rate": float(np.mean(acc_rates_corr)),
            "p50_frame_ms": float(np.percentile(lat_multi, 50)),
        },
    ]

    for row in ablation_rows:
        print(f"   {row['method']}: MAE={row['mae_mm']:.2f} mm ({row['mae_in']:.3f}\"), P95={row['p95_abs_err_in']:.3f}\", p50={row['p50_frame_ms']:.1f} ms")

    gate_prec = gate_tp / max(1, gate_tp + gate_fp)
    gate_rec = gate_tp / max(1, gate_tp + gate_fn)
    print(f"   Frame Gate: precision={gate_prec:.3f}, recall={gate_rec:.3f} (TP={gate_tp}, FP={gate_fp}, FN={gate_fn}, TN={gate_tn})")

    # ------------------------------------------------------------------
    # Experiment 2: Zoom / Resolution Quantization Sweep (6 zooms x 10 clips = 1,200 frames)
    # ------------------------------------------------------------------
    print("2. Running Zoom / Resolution Quantization Sweep...")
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
                n_blur=3,
                n_occluded=2,
                jitter_px=0.5,
                seed=2000 + int(d_px) * 100 + j,
            )
            pipe = MetrologyPipeline(PipelineConfig(elevation_deg=10.0, min_ball_diam_px=10.0, min_sharpness_laplacian=200.0))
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
        print(f"   d={d_px:4.0f} px: MAE={em['mae_in']:.3f}\", P95={em['p95_abs_err_in']:.3f}\"")

    # ------------------------------------------------------------------
    # Experiment 3a: Elevation Foreshortening Bias (0°..30°)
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

    # ------------------------------------------------------------------
    # Render 3 Figures & Save JSON + Summary
    # ------------------------------------------------------------------
    _plot_ablation(ablation_rows, FIGURES_DIR / "01_pipeline_ablation_mae.png")
    _plot_zoom_uncertainty(zoom_results, FIGURES_DIR / "02_zoom_resolution_uncertainty.png")
    _plot_biases(elev_results, occ_results, FIGURES_DIR / "03_elevation_and_occlusion_bias.png")

    payload = {
        "total_simulated_frames_ablation": n_clips * 25,
        "valid_ablation_clips": len(truths),
        "frame_gate_metrics": {
            "tp": gate_tp,
            "fp": gate_fp,
            "fn": gate_fn,
            "tn": gate_tn,
            "precision": float(gate_prec),
            "recall": float(gate_rec),
        },
        "ablation": ablation_rows,
        "zoom_sweep": zoom_results,
        "elevation_bias": elev_results,
        "grass_occlusion_bias": occ_results,
    }
    (RESULTS_DIR / "metrology_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Monocular Metrology Benchmark Summary",
        "",
        f"- **Ablation clips:** {len(truths)} / {n_clips} clips ({n_clips * 25:,} frames; 5 blurred + 3 occluded per clip)",
        f"- **Frame quality gate:** precision = {gate_prec:.3f}, recall = {gate_rec:.3f}",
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
    print("Done! Saved results and 3 figures.")


if __name__ == "__main__":
    main()
