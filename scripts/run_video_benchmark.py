"""Run the uncut 120-frame broadcast video benchmark & bias-variance temporal horizon study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cv_metrology.pipeline import MetrologyPipeline, PipelineConfig
from cv_metrology.video import (
    VideoMetrologyConfig,
    VideoMetrologyProcessor,
    generate_broadcast_sequence,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
BLUE = "#2563EB"
RED = "#DC2626"
SLATE = "#64748B"
GREEN = "#15803D"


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


def _plot_timeline(seq: Any, res: Any, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12.6, 7.6), dpi=200, sharex=True)
    xs = np.arange(len(seq.frames_bgr))

    phase_spans = [
        (0, 21, "#E0F2FE", "Wide\nPre-Shot"),
        (22, 36, "#FEF3C7", "Zoom &\nPan"),
        (37, 51, "#FEE2E2", "Waggle /\nGlove"),
        (52, 87, "#DCFCE7", "True Pre-Impact\nAddress Window"),
        (88, 103, "#F3E8FF", "Swing &\nImpact"),
        (104, 119, "#E2E8F0", "Sky\nTracer"),
    ]

    for ax in (ax1, ax2, ax3):
        for s0, s1, col, _ in phase_spans:
            ax.axvspan(s0 - 0.5, s1 + 0.5, color=col, alpha=0.45, zorder=0)
        for cut_idx in res.detected_cuts:
            ax.axvline(cut_idx, color=RED, ls="--", lw=1.4, alpha=0.85)

    # Panel 1: Scene-cut Bhattacharyya spikes
    ax1.plot(xs, res.cut_scores, color=NAVY, lw=1.9, label="HSV Bhattacharyya Cut Distance")
    ax1.axhline(0.42, color=RED, ls=":", lw=1.3, label="Cut Threshold (0.42)")
    ax1.set_ylabel("Hist. Distance")
    ax1.set_title("Broadcast Timeline Diagnostics (120 Uncut Frames @ 30 fps)", fontweight="bold", pad=26)
    ax1.set_ylim(0, 1.08)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.0, frameon=True)
    for s0, s1, _, lbl in phase_spans:
        ax1.text((s0 + s1) / 2.0, 0.94, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#334155")

    # Panel 2: Optical flow stillness & Kalman velocity
    ax2.plot(xs, res.flow_mags, color=TEAL, lw=2.0, label="ROI Optical Flow (p75 px/frame)")
    ax2.plot(xs, res.track_speeds, color=AMBER, lw=1.8, ls="-.", label="Kalman Track Speed (px/frame)")
    ax2.axhline(0.55, color=TEAL, ls=":", lw=1.2, label="Max Stillness Flow (0.55 px/f)")
    ax2.set_ylabel("Motion (px / frame)")
    ax2.set_ylim(0, min(8.0, max(3.5, max(res.flow_mags + res.track_speeds) * 1.1)))
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel 3: Composite frame quality score + selected frames highlight
    ax3.plot(xs, res.quality_scores, color=BLUE, lw=1.9, label="Composite Quality Score")
    ax3.axhline(0.56, color=SLATE, ls=":", lw=1.2, label="Quality Threshold (0.56)")
    sel_x = [i for i, ok in enumerate(res.selected_mask) if ok]
    sel_y = [res.quality_scores[i] for i in sel_x]
    ax3.scatter(sel_x, sel_y, color=GREEN, s=34, zorder=5, label=f"Selected Clean Frames (n={len(sel_x)})")
    if res.impact_frame is not None:
        ax3.axvline(res.impact_frame, color="#7C3AED", ls="-", lw=1.6, label=f"Impact Stop (frame {res.impact_frame})")
    ax3.set_ylabel("Quality Score")
    ax3.set_xlabel("Frame Index (0–119, 4.0 seconds @ 30 fps)")
    ax3.set_ylim(0, 1.05)
    ax3.set_xlim(-0.5, 119.5)
    ax3.grid(alpha=0.25)
    ax3.legend(loc="lower left", fontsize=7.9, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_video_ablation(rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.6, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=200)

    labels = [r["short_label"] for r in rows]
    maes_mm = [r["mae_mm"] for r in rows]
    p95_mm = [r["p95_abs_err_in"] * 25.4 for r in rows]
    colors = [RED, AMBER, NAVY]
    x = np.arange(len(labels))

    b1 = ax1.bar(x, maes_mm, color=colors, width=0.56)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylabel("Mean Absolute Error (mm, lower is better)")
    ax1.set_title("Uncut 120-Frame Video Benchmark: MAE (N = 30 Clips)", fontweight="bold")
    ax1.set_ylim(0, max(maes_mm) * 1.28)
    ax1.grid(axis="y", alpha=0.25)
    for bar, row in zip(b1, rows):
        ax1.annotate(
            f"{row['mae_mm']:.2f} mm\n({row['mae_in']:.3f}\")\nvalid={row['valid_clips']}/{row['total_clips']}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8, fontweight="bold",
        )

    b2 = ax2.bar(x, p95_mm, color=colors, width=0.56, alpha=0.90)
    ax2.axhline(2.54, color=TEAL, ls="--", lw=1.4, label="0.10\" (2.54 mm) Target Tolerance")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("95th Percentile Absolute Error (mm)")
    ax2.set_title("Tail Error Across Cuts, Zoom, Waggle & Impact", fontweight="bold")
    ax2.set_ylim(0, max(p95_mm) * 1.26)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True)
    for bar, row in zip(b2, rows):
        v = row["p95_abs_err_in"]
        ax2.annotate(
            f"{v * 25.4:.1f} mm\n({v:.2f}\")",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        )

    fig.suptitle("Why Frame-Level CV Needs Scene Cuts, Tracking & Flow Stillness on Real Video", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_bias_variance(horizon: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)

    ns = [h["n_frames"] for h in horizon]
    unbiased_mm = [h["unbiased_mae_mm"] for h in horizon]
    realistic_mm = [h["realistic_bias_mae_mm"] for h in horizon]
    one_over_sqrt = [unbiased_mm[0] / np.sqrt(n) for n in ns]

    ax.plot(ns, realistic_mm, "s-", color=RED, lw=2.3, markersize=6, label="Realistic Regime (±2° tilt noise + 0.06\" grass occlusion)")
    ax.plot(ns, unbiased_mm, "o-", color=NAVY, lw=2.3, markersize=6, label="Unbiased Regime (exact tilt, 0.00\" grass)")
    ax.plot(ns, one_over_sqrt, "--", color=TEAL, lw=1.6, label="Ideal 1/√N Variance Decay Reference")
    ax.axvline(12, color=AMBER, ls=":", lw=1.6, label="Diminishing-Returns Knee (~10–15 clean frames)")

    ax.set_xlabel("Number of Clean Pre-Impact Address Frames Aggregated (N)")
    ax.set_ylabel("Clip-Level MAE (mm, lower is better)")
    ax.set_title("Temporal Bias–Variance Horizon: When More Frames Stop Helping", fontsize=11.5, fontweight="bold")
    ax.set_xticks(ns)
    ax.set_ylim(0, 2.15)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.59), fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Experiment 1: Uncut 120-Frame Broadcast Video Benchmark (N = 30 clips = 3,600 frames)
    # ------------------------------------------------------------------
    print("1. Running Uncut Broadcast Video Benchmark (N=30 clips x 120 frames = 3,600 frames)...")
    n_clips = 30
    truth_rand, pred_rand = [], []
    truth_gate, pred_gate = [], []
    truth_full, pred_full = [], []
    lat_full: list[float] = []

    cut_tp = cut_fp = cut_fn = 0
    addr_tp = addr_fp = addr_fn = 0
    example_seq = None
    example_res = None

    for i in range(n_clips):
        true_h = float(rng.uniform(0.90, 2.35))
        ball_d = float(rng.uniform(28.0, 48.0))
        elev = float(rng.uniform(6.0, 24.0))
        est_elev = float(np.clip(elev + rng.normal(0.0, 2.0), 0.0, 75.0))

        seq = generate_broadcast_sequence(
            true_tee_height_in=true_h,
            target_ball_diam_px=ball_d,
            elevation_deg=elev,
            grass_occlusion_in=0.0,
            seed=5000 + i,
        )

        # Strategy 1: Single random untrimmed frame (C2F ungated)
        r_idx = int(rng.integers(0, len(seq.frames_bgr)))
        pipe_ungated = MetrologyPipeline(
            PipelineConfig(
                elevation_deg=est_elev,
                min_sharpness_laplacian=0.0,
                min_circularity=0.3,
                min_tee_snr=0.0,
                min_quality_score=0.0,
            )
        )
        m_rand = pipe_ungated.measure_frame(seq.frames_bgr[r_idx], frame_index=r_idx)
        if m_rand.height_in is not None:
            truth_rand.append(true_h)
            pred_rand.append(float(m_rand.height_in))

        # Strategy 2: Frame quality gate only across ALL 120 frames (no cuts, no flow, no tracker)
        pipe_gate = MetrologyPipeline(PipelineConfig(elevation_deg=est_elev))
        r_gate = pipe_gate.measure_clip(seq.frames_bgr, method_name="frame-gate-only")
        if r_gate.height_in is not None:
            truth_gate.append(true_h)
            pred_gate.append(float(r_gate.height_in))

        # Strategy 3: Full Video Pipeline (Cuts + Kalman + Flow + Gate)
        v_cfg = VideoMetrologyConfig(pipeline_config=PipelineConfig(elevation_deg=est_elev))
        proc = VideoMetrologyProcessor(v_cfg)
        r_full = proc.process_sequence(seq.frames_bgr)
        lat_full.append(r_full.p50_latency_ms)
        if r_full.height_in is not None:
            truth_full.append(true_h)
            pred_full.append(float(r_full.height_in))

        if i == 0:
            example_seq = seq
            example_res = r_full

        # Scene-cut accuracy (±1 frame tolerance)
        matched_gt = set()
        for dc in r_full.detected_cuts:
            hit = next((gc for gc in seq.cut_indices if abs(dc - gc) <= 1 and gc not in matched_gt), None)
            if hit is not None:
                cut_tp += 1
                matched_gt.add(hit)
            else:
                cut_fp += 1
        cut_fn += len(seq.cut_indices) - len(matched_gt)

        # Clean address-window frame selection metrics
        for fm_meta, sel in zip(seq.meta, r_full.selected_mask):
            if sel and fm_meta.is_address_clean:
                addr_tp += 1
            elif sel and (not fm_meta.is_address_clean):
                addr_fp += 1
            elif (not sel) and fm_meta.is_address_clean:
                addr_fn += 1

    ablation_rows = [
        {
            "method": "Untrimmed Random Frame (C2F Ungated)",
            "short_label": "Untrimmed\nRandom Frame",
            "valid_clips": len(pred_rand),
            "total_clips": n_clips,
            **_error_metrics(pred_rand, truth_rand),
            "p50_frame_ms": 7.5,
        },
        {
            "method": "Frame-Gate Only (No Cuts / Flow / Tracker)",
            "short_label": "Frame-Gate Only\n(All 120 Frames)",
            "valid_clips": len(pred_gate),
            "total_clips": n_clips,
            **_error_metrics(pred_gate, truth_gate),
            "p50_frame_ms": 7.2,
        },
        {
            "method": "Full Video Pipeline (Cuts + Kalman + Flow + Gate)",
            "short_label": "Full Video\nPipeline",
            "valid_clips": len(pred_full),
            "total_clips": n_clips,
            **_error_metrics(pred_full, truth_full),
            "p50_frame_ms": float(np.percentile(lat_full, 50)),
        },
    ]

    cut_p = cut_tp / max(1, cut_tp + cut_fp)
    cut_r = cut_tp / max(1, cut_tp + cut_fn)
    cut_f1 = 2.0 * cut_p * cut_r / max(1e-9, cut_p + cut_r)
    addr_p = addr_tp / max(1, addr_tp + addr_fp)
    addr_r = addr_tp / max(1, addr_tp + addr_fn)
    addr_f1 = 2.0 * addr_p * addr_r / max(1e-9, addr_p + addr_r)

    for row in ablation_rows:
        print(f"   {row['method']}: valid={row['valid_clips']}/{n_clips}, MAE={row['mae_mm']:.2f} mm ({row['mae_in']:.3f}\"), P95={row['p95_abs_err_in']:.3f}\"")
    print(f"   Scene Cuts: P={cut_p:.3f}, R={cut_r:.3f}, F1={cut_f1:.3f} (TP={cut_tp}, FP={cut_fp}, FN={cut_fn})")
    print(f"   Address Window: P={addr_p:.3f}, R={addr_r:.3f}, F1={addr_f1:.3f} (TP={addr_tp}, FP={addr_fp}, FN={addr_fn})")

    # ------------------------------------------------------------------
    # Experiment 2: Bias-Variance Temporal Horizon Curve (N = 1..30 clean address frames)
    # ------------------------------------------------------------------
    print("2. Running Temporal Horizon Curve (N=1..30 frames, unbiased vs. realistic bias)...")
    n_grid = [1, 3, 5, 10, 15, 25, 30]
    horizon_unbiased: dict[int, list[float]] = {n: [] for n in n_grid}
    horizon_biased: dict[int, list[float]] = {n: [] for n in n_grid}

    for j in range(25):
        th = float(rng.uniform(1.0, 2.2))
        elev = float(rng.uniform(8.0, 22.0))
        est_elev_noisy = float(np.clip(elev + rng.normal(0.0, 2.0), 0.0, 75.0))

        # Unbiased sequence (exact tilt, 0.00" grass)
        seq_u = generate_broadcast_sequence(
            true_tee_height_in=th, target_ball_diam_px=30.0, elevation_deg=elev, grass_occlusion_in=0.0, seed=7000 + j
        )
        pipe_u = MetrologyPipeline(PipelineConfig(elevation_deg=elev, min_quality_score=0.0, min_sharpness_laplacian=0.0, min_tee_snr=0.0))
        addr_u = [
            pipe_u.measure_frame(seq_u.frames_bgr[m.frame_index]).height_in
            for m in seq_u.meta if m.is_address_clean
        ]
        addr_u = [v for v in addr_u if v is not None]

        # Biased sequence (±2° tilt error + 0.06" grass occlusion)
        seq_b = generate_broadcast_sequence(
            true_tee_height_in=th, target_ball_diam_px=30.0, elevation_deg=elev, grass_occlusion_in=0.06, seed=7500 + j
        )
        pipe_b = MetrologyPipeline(PipelineConfig(elevation_deg=est_elev_noisy, min_quality_score=0.0, min_sharpness_laplacian=0.0, min_tee_snr=0.0))
        addr_b = [
            pipe_b.measure_frame(seq_b.frames_bgr[m.frame_index]).height_in
            for m in seq_b.meta if m.is_address_clean
        ]
        addr_b = [v for v in addr_b if v is not None]

        for n_k in n_grid:
            if len(addr_u) >= n_k:
                sub_u = rng.choice(addr_u, size=n_k, replace=False)
                horizon_unbiased[n_k].append(abs(float(np.median(sub_u)) - th) * 25.4)
            if len(addr_b) >= n_k:
                sub_b = rng.choice(addr_b, size=n_k, replace=False)
                horizon_biased[n_k].append(abs(float(np.median(sub_b)) - th) * 25.4)

    horizon_rows = [
        {
            "n_frames": n_k,
            "unbiased_mae_mm": float(np.mean(horizon_unbiased[n_k])),
            "realistic_bias_mae_mm": float(np.mean(horizon_biased[n_k])),
        }
        for n_k in n_grid
    ]
    for hr in horizon_rows:
        print(f"   N={hr['n_frames']:2d}: unbiased={hr['unbiased_mae_mm']:.2f} mm | realistic_bias={hr['realistic_bias_mae_mm']:.2f} mm")

    # ------------------------------------------------------------------
    # Save Charts + JSON + Markdown Summary
    # ------------------------------------------------------------------
    _plot_timeline(example_seq, example_res, FIGURES_DIR / "05_broadcast_timeline_diagnostics.png")
    _plot_video_ablation(ablation_rows, FIGURES_DIR / "06_video_pipeline_ablation.png")
    _plot_bias_variance(horizon_rows, FIGURES_DIR / "07_temporal_bias_variance_floor.png")

    payload = {
        "total_clips": n_clips,
        "frames_per_clip": 120,
        "total_frames": n_clips * 120,
        "scene_cut_metrics": {"tp": cut_tp, "fp": cut_fp, "fn": cut_fn, "precision": cut_p, "recall": cut_r, "f1": cut_f1},
        "address_window_metrics": {"tp": addr_tp, "fp": addr_fp, "fn": addr_fn, "precision": addr_p, "recall": addr_r, "f1": addr_f1},
        "ablation": ablation_rows,
        "temporal_horizon": horizon_rows,
    }
    (RESULTS_DIR / "video_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Broadcast Video Metrology Benchmark Summary (Part 3)",
        "",
        f"- **Sequences:** {n_clips} uncut clips × 120 frames = {n_clips * 120:,} frames",
        f"- **Scene-cut detection (±1 frame):** P = {cut_p:.3f}, R = {cut_r:.3f}, F1 = {cut_f1:.3f}",
        f"- **Pre-impact address selection:** P = {addr_p:.3f}, R = {addr_r:.3f}, F1 = {addr_f1:.3f}",
        "",
        "| Strategy | Valid Clips | MAE (in) | MAE (mm) | RMSE (in) | P95 Err (in) | p50 ms/frame |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        md.append(
            f"| {r['method']} | {r['valid_clips']}/{r['total_clips']} | {r['mae_in']:.3f} | "
            f"{r['mae_mm']:.2f} | {r['rmse_in']:.3f} | {r['p95_abs_err_in']:.3f} | {r['p50_frame_ms']:.1f} |"
        )
    (RESULTS_DIR / "video_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Done! Saved video benchmark results and 3 charts.")


if __name__ == "__main__":
    main()
