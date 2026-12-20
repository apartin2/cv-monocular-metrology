"""Run the Part 4 Foundation Vision (CLIP ViT-B/32 ONNX) triage, distillation & noise-resilience benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cv_metrology.foundation import (
    CAMERA_ANGLE_KEYS,
    VERBOSE_CAMERA_ANGLE_PROMPTS,
    ClipZeroShotTriager,
    DistilledFrameTriager,
    compute_ece_10bin,
    fit_temperature,
    measure_direct_from_box,
    measure_refined_from_noisy_box,
)
from cv_metrology.simulator import generate_clip
from cv_metrology.video import generate_broadcast_sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
BLUE = "#2563EB"
RED = "#DC2626"
SLATE = "#64748B"


def _sample_angle_dataset(
    n_sequences: int,
    seed_offset: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    imgs: list[np.ndarray] = []
    labels: list[int] = []
    rng = np.random.default_rng(seed_offset)
    for i in range(n_sequences):
        seq = generate_broadcast_sequence(
            true_tee_height_in=float(rng.uniform(0.95, 2.30)),
            target_ball_diam_px=float(rng.uniform(26.0, 48.0)),
            elevation_deg=float(rng.uniform(6.0, 24.0)),
            seed=seed_offset + i,
        )
        # 2 frames per class per sequence (balanced 3-class frame triage set)
        for idx in rng.choice(np.arange(1, 20), size=2, replace=False):
            imgs.append(seq.frames_bgr[int(idx)])
            labels.append(0)  # wide_pre
        for idx in rng.choice(np.arange(53, 86), size=2, replace=False):
            imgs.append(seq.frames_bgr[int(idx)])
            labels.append(1)  # tee_closeup
        for idx in rng.choice(np.arange(105, 119), size=2, replace=False):
            imgs.append(seq.frames_bgr[int(idx)])
            labels.append(2)  # sky_tracer
    return imgs, np.asarray(labels, dtype=np.int64)


def _plot_clip_and_distillation(models: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.6, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=200)

    labels = [m["short_label"] for m in models]
    f1s = [m["macro_f1"] for m in models]
    eces = [m["ece_10bin"] for m in models]
    lats = [m["p50_latency_ms"] for m in models]
    colors = [AMBER, TEAL, BLUE, NAVY]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, f1s, width=w, color=colors, label="Macro-F1 (higher is better)")
    b2 = ax1.bar(x + w / 2, eces, width=w, color="#CBD5E1", edgecolor="#475569", lw=0.8, label="10-Bin ECE (lower is better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_ylabel("Score")
    ax1.set_title("Broadcast Frame Triage Quality (N = 150 Test Frames)", fontweight="bold", pad=22)
    ax1.set_ylim(0, 1.18)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.0, frameon=True)
    for bar in b1:
        ax1.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for bar in b2:
        ax1.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.3, color="#334155")

    b3 = ax2.bar(x, lats, width=0.52, color=colors)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylabel("p50 Single-Frame CPU Latency (ms, log scale)")
    ax2.set_title("Inference Cost: Foundation Teacher vs. Distilled Student", fontweight="bold")
    ax2.set_ylim(0.05, max(lats) * 6.5)
    ax2.grid(axis="y", alpha=0.25, which="both")
    for bar, v in zip(b3, lats):
        ax2.annotate(f"{v:.2f} ms", xy=(bar.get_x() + bar.get_width() / 2, v),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    speedup = models[0]["p50_latency_ms"] / max(1e-6, models[2]["p50_latency_ms"])
    ax2.text(
        0.74, 0.56,
        f"Zero-Label Distilled\nStudent: {speedup:.0f}× faster\non CPU",
        transform=ax2.transAxes, ha="center", va="center",
        fontsize=8.6, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EFF6FF", edgecolor=NAVY, lw=1.0),
    )

    fig.suptitle("Foundation Vision as Offline Teacher: Real CLIP ViT-B/32 ONNX vs. Distilled Student", fontsize=11.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_noise_vs_refinement(noise_rows: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.5, 4.9), dpi=200)

    sigmas = [r["box_noise_sigma_px"] for r in noise_rows]
    direct_mae = [r["direct_mae_mm"] for r in noise_rows]
    refined_mae = [r["refined_mae_mm"] for r in noise_rows]
    direct_p95 = [r["direct_p95_mm"] for r in noise_rows]
    refined_p95 = [r["refined_p95_mm"] for r in noise_rows]

    ax.plot(sigmas, direct_p95, "--", color="#FCA5A5", lw=1.7, label="Direct Coarse Box — P95 Error")
    ax.plot(sigmas, direct_mae, "s-", color=RED, lw=2.3, markersize=6.2, label="Direct Coarse Box — MAE (VLM / Patch-Grid Analog)")
    ax.plot(sigmas, refined_p95, "-.", color=TEAL, lw=1.7, label="Box → Stage 3 Sub-Pixel Localizer — P95 Error")
    ax.plot(sigmas, refined_mae, "o-", color=NAVY, lw=2.4, markersize=6.5, label="Box → Stage 3 Sub-Pixel Localizer — MAE")
    ax.axhline(2.54, color=AMBER, ls=":", lw=1.5, label="0.10\" (2.54 mm) Accuracy Budget")

    ax.set_xlabel("Coarse Bounding-Box Coordinate Noise σ (pixels, both ball & tee)")
    ax.set_ylabel("Tee-Height Measurement Error (mm, lower is better)")
    ax.set_title("Why Foundation Models Propose ROIs — and Specialists Do the Measuring", fontsize=11.4, fontweight="bold")
    ax.set_xticks(sigmas)
    ax.set_ylim(0, max(direct_p95) * 1.12)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Experiment 1: Real CLIP ViT-B/32 Zero-Shot vs. Zero-Label Distilled Student
    # ------------------------------------------------------------------
    print("1. Generating broadcast triage sets (train_pool=120, val=90, test=150)...")
    tr_imgs, tr_y = _sample_angle_dataset(20, seed_offset=8000)   # 120 unlabeled frames
    val_imgs, val_y = _sample_angle_dataset(15, seed_offset=8500) # 90 val frames
    te_imgs, te_y = _sample_angle_dataset(25, seed_offset=9000)   # 150 test frames

    print("2. Loading Qdrant/clip-ViT-B-32 ONNX models via FastEmbed (CPU)...")
    clip_triager = ClipZeroShotTriager()
    # Also measure verbose prompt phrasing sensitivity on the exact same test split!
    clip_verbose = ClipZeroShotTriager(prompts=VERBOSE_CAMERA_ANGLE_PROMPTS)
    te_probs_verbose, _, _ = clip_verbose.predict_proba(te_imgs, temperature=1.0, measure_single=False)
    verbose_f1 = float(f1_score(te_y, np.argmax(te_probs_verbose, axis=1), average="macro"))
    verbose_acc = float(accuracy_score(te_y, np.argmax(te_probs_verbose, axis=1)))
    print(f"   CLIP verbose prompts: acc={verbose_acc:.3f}, F1={verbose_f1:.3f}")

    # Run CLIP zero-shot (concise prompts) on unlabeled train pool, val, and test (single-frame latency on test!)
    tr_probs_raw, _, _ = clip_triager.predict_proba(tr_imgs, temperature=1.0, measure_single=False)
    val_probs_raw, val_logits, _ = clip_triager.predict_proba(val_imgs, temperature=1.0, measure_single=False)
    clip_temp = fit_temperature(val_logits, val_y)
    te_probs_raw, te_logits, te_lat_clip = clip_triager.predict_proba(te_imgs, temperature=1.0, measure_single=True)
    te_probs_cal = np.exp((te_logits / clip_temp) - np.logaddexp.reduce(te_logits / clip_temp, axis=1, keepdims=True))

    # Pseudo-label train pool using CLIP (ZERO human labels!)
    tr_preds = np.argmax(tr_probs_raw, axis=1)
    tr_confs = np.max(tr_probs_raw, axis=1)
    conf_thresh = 0.42
    keep_mask = tr_confs >= conf_thresh
    if int(np.sum(keep_mask)) < 18 or len(np.unique(tr_preds[keep_mask])) < 3:
        keep_mask = np.ones(len(tr_preds), dtype=bool)
        conf_thresh = 0.0
    pseudo_purity = float(np.mean(tr_preds[keep_mask] == tr_y[keep_mask]))
    pseudo_accept_rate = float(np.mean(keep_mask))
    print(f"   CLIP pseudo-labels (conf>={conf_thresh:.2f}): kept={int(keep_mask.sum())}/{len(tr_y)} ({pseudo_accept_rate*100:.1f}%), purity={pseudo_purity:.3f}")

    # Distilled student trained ONLY on CLIP pseudo-labels (zero human labels!)
    pseudo_imgs = [im for im, ok in zip(tr_imgs, keep_mask) if ok]
    student_distilled = DistilledFrameTriager().fit_images(pseudo_imgs, tr_preds[keep_mask])
    dist_probs, dist_lat = student_distilled.predict_proba_and_latency(te_imgs)

    # Supervised student ceiling trained on true train labels
    student_sup = DistilledFrameTriager().fit_images(tr_imgs, tr_y)
    sup_probs, sup_lat = student_sup.predict_proba_and_latency(te_imgs)

    def _summarize(name: str, short_label: str, probs: np.ndarray, lats: np.ndarray) -> dict[str, Any]:
        preds = np.argmax(probs, axis=1)
        return {
            "model": name,
            "short_label": short_label,
            "accuracy": float(accuracy_score(te_y, preds)),
            "macro_f1": float(f1_score(te_y, preds, average="macro")),
            "ece_10bin": compute_ece_10bin(te_y, probs, n_bins=10),
            "p50_latency_ms": float(np.percentile(lats, 50)),
            "p95_latency_ms": float(np.percentile(lats, 95)),
        }

    triage_models = [
        _summarize("CLIP ViT-B/32 Zero-Shot (Raw τ=0.05)", "CLIP Zero-Shot\n(Raw)", te_probs_raw, te_lat_clip),
        _summarize("CLIP ViT-B/32 Zero-Shot (Temp-Scaled)", "CLIP Zero-Shot\n(Temp-Scaled)", te_probs_cal, te_lat_clip),
        _summarize("Distilled Student (CLIP Pseudo-Labels)", "Distilled Student\n(0 Human Labels)", dist_probs, dist_lat),
        _summarize("Supervised Student (True Labels)", "Supervised Student\n(120 Labels)", sup_probs, sup_lat),
    ]
    for tm in triage_models:
        print(f"   {tm['model']}: F1={tm['macro_f1']:.3f}, ECE={tm['ece_10bin']:.3f}, p50={tm['p50_latency_ms']:.2f} ms")

    # ------------------------------------------------------------------
    # Experiment 2: Coarse Box Noise Sweep (Direct Box vs Stage 3 Refinement)
    # ------------------------------------------------------------------
    print("3. Running Coarse-Box Noise Sweep (sigma = 0..8 px across 30 frames)...")
    rng = np.random.default_rng(42)
    base_frames = []
    for i in range(30):
        th = float(rng.uniform(1.0, 2.2))
        d_px = float(rng.uniform(28.0, 46.0))
        elev = float(rng.uniform(8.0, 20.0))
        clip = generate_clip(
            true_tee_height_in=th,
            ball_diam_px=d_px,
            elevation_deg=elev,
            n_frames=1,
            n_blur=0,
            n_occluded=0,
            realistic_mode=True,
            seed=9500 + i,
        )
        base_frames.append((th, elev, clip.frames[0]))

    noise_grid = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
    noise_rows: list[dict[str, Any]] = []
    for sigma in noise_grid:
        d_errs_mm, r_errs_mm = [], []
        for th, elev, f in base_frames:
            rad = f.ball_diam_px / 2.0
            dx1, dy1, dx2, dy2, dy_tee = rng.normal(0.0, sigma, size=5)
            bx0 = f.ball_cx_px - rad + dx1
            by0 = f.ball_cy_px - rad + dy1
            bw = max(8.0, f.ball_diam_px + (dx2 - dx1))
            bh = max(8.0, f.ball_diam_px + (dy2 - dy1))
            tee_y2 = f.true_turf_y_px + dy_tee

            h_direct = measure_direct_from_box((bx0, by0, bw, bh), tee_y2, elevation_deg=elev)
            noisy_int = (int(round(bx0)), int(round(by0)), int(round(bw)), int(round(bh)))
            h_refined = measure_refined_from_noisy_box(f.image_bgr, noisy_int, elevation_deg=elev)
            d_errs_mm.append(abs(h_direct - th) * 25.4)
            r_errs_mm.append(abs(h_refined - th) * 25.4)

        noise_rows.append(
            {
                "box_noise_sigma_px": float(sigma),
                "direct_mae_mm": float(np.mean(d_errs_mm)),
                "direct_p95_mm": float(np.percentile(d_errs_mm, 95)),
                "refined_mae_mm": float(np.mean(r_errs_mm)),
                "refined_p95_mm": float(np.percentile(r_errs_mm, 95)),
            }
        )
        print(f"   sigma={sigma:3.1f} px: Direct MAE={np.mean(d_errs_mm):5.2f} mm | Stage-3 Refined MAE={np.mean(r_errs_mm):4.2f} mm")

    # ------------------------------------------------------------------
    # Experiment 3: 100,000-Frame Broadcast Economics (~1 hour @ 30 fps)
    # ------------------------------------------------------------------
    clip_ms = triage_models[0]["p50_latency_ms"]
    dist_ms = triage_models[2]["p50_latency_ms"]
    economics = {
        "n_frames": 100000,
        "clip_cpu_hours": float((clip_ms * 100000.0) / 3_600_000.0),
        "distilled_cpu_hours": float((dist_ms * 100000.0) / 3_600_000.0),
        "speedup_factor": float(clip_ms / max(1e-6, dist_ms)),
        "vlm_api_est_usd_at_0003_per_frame": 300.0,  # Transparent assumption: $0.003/image low-res API tier
        "note": "CLIP & Distilled CPU-hours computed from measured single-frame p50 CPU latency; VLM API cost is an illustrative $0.003/frame reference estimate.",
    }

    _plot_clip_and_distillation(triage_models, FIGURES_DIR / "08_clip_triage_and_distillation.png")
    _plot_noise_vs_refinement(noise_rows, FIGURES_DIR / "09_foundation_noise_vs_subpixel_refinement.png")

    payload = {
        "clip_models": {
            "vision": "Qdrant/clip-ViT-B-32-vision",
            "text": "Qdrant/clip-ViT-B-32-text",
            "fitted_temperature": float(clip_temp),
            "verbose_prompt_accuracy": verbose_acc,
            "verbose_prompt_macro_f1": verbose_f1,
        },
        "pseudo_label_stats": {
            "conf_threshold": float(conf_thresh),
            "kept_frames": int(keep_mask.sum()),
            "total_pool_frames": len(tr_y),
            "acceptance_rate": pseudo_accept_rate,
            "purity": pseudo_purity,
        },
        "triage_models": triage_models,
        "noise_vs_refinement": noise_rows,
        "economics_100k_frames": economics,
    }
    (RESULTS_DIR / "foundation_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Foundation Vision & Distillation Benchmark Summary (Part 4)",
        "",
        f"- **CLIP pseudo-label pool:** {int(keep_mask.sum())}/{len(tr_y)} frames kept ({pseudo_accept_rate*100:.1f}%), purity = {pseudo_purity:.3f}",
        f"- **Distillation speedup (CLIP p50 / Student p50):** {economics['speedup_factor']:.0f}× faster on CPU",
        "",
        "| Model | Accuracy | Macro-F1 | 10-Bin ECE | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in triage_models:
        md.append(
            f"| {m['model']} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
            f"{m['ece_10bin']:.3f} | {m['p50_latency_ms']:.2f} | {m['p95_latency_ms']:.2f} |"
        )
    (RESULTS_DIR / "foundation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Done! Saved foundation benchmark results and 2 charts.")


if __name__ == "__main__":
    main()
