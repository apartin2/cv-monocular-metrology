# Monocular Broadcast Metrology (`cv-monocular-metrology`)

Companion code and hardened synthetic ground-truth benchmark for the **Computer Vision & Monocular Metrology** series.

How accurately can you measure a small physical vertical height (for example, a golf tee holding a USGA-conforming `1.680 in / 42.672 mm` ball above turf) from a single **uncalibrated-zoom camera feed**—and which engineering stages actually move the needle once realistic compression, shadows, blur, occlusion, and noisy tilt estimates enter the picture?

---

## Pipeline Architecture

1. **Stage 1 — Frame Quality Gate (`MetrologyPipeline` + Composite Score):** Evaluates ROI Laplacian variance (sharpness), contour circularity (ball occlusion), and vertical tee-shaft chromatic continuity / dark-achromatic clubhead band detection (`tee_snr`). Combines normalized components via geometric mean into a continuous `[0, 1]` `quality_score` so precision–recall tradeoffs can be inspected and tuned instead of relying on brittle binary cutoffs.
2. **Stage 2 — Coarse Ball/Tee Detector:** Fast full-frame HSV detector with a soft center-framing prior to resist white background distractors (tee markers, specular spots).
3. **Stage 3 — Sub-Pixel Localizer (`4×` upsampled ROI):**
   * Traces 72 radial intensity profiles outward across the bright-sphere-to-turf edge (**excluding the bottom `55°–125°` arc** where the tee attaches) with parabolic sub-step interpolation and MAD-trimmed Kasa least-squares circle fitting.
   * Locates the sub-pixel tee-to-turf transition directly beneath the ball bottom via smoothed warm-wood-vs-green-turf contrast crossing.
4. **Stage 4 — Known-Reference Pinhole Math & Temporal Aggregation:**
   * `height_in = (exposed_px / ref_diam_px) * 1.680 / cos(θ)` cancels camera distance and focal length to first order.
   * Aggregates accepted clean frames via median + MAD outlier rejection and a 1,000-resample bootstrap 95% confidence interval.

---

## Hardened Benchmark Results (v2 — Realistic Degradations)

The v1 simulator created an artificial 13× sharpness gap between clean and blurred frames, producing a trivial `1.000 / 1.000` gate score. **v2 hardens every frame** with:
* Variable optical softening (`GaussianBlur` `σ ∈ [0.35, 0.95]` on clean frames) and **JPEG compression round-trips** (`quality ∈ [58, 89]`).
* Variable sun/shadow limb darkening, natural wood hue variation, and **white background distractors** on 40% of frames.
* Overlapping degradation subtypes: **mild blur** (`3–5 px` defocus/shake), **heavy blur** (`7–11 px`), **grazing rim occlusion**, **heavy ball occlusion**, and **tee-shaft-only occlusion** (leaving the ball completely round!).
* **Imperfect camera-tilt metadata** (`±2.0°` Gaussian noise on `elevation_deg`) inside the ablation.

### 1. Pipeline Ablation (`N = 60` clips × `25` frames = `1,500` frames)

| Method | MAE (in) | MAE (mm) | RMSE (in) | P95 Abs Err (in) | Signed Bias (in) | p50 ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Naive Single-Frame Integer BBox | 0.109 | 2.76 | 0.141 | 0.269 | -0.104 | 1.2 |
| 1-Frame C2F Sub-Pixel (Ungated, ±2° Tilt) | 0.153 | 3.88 | 0.344 | 0.841 | +0.025 | 8.0 |
| Multi-Frame Gated C2F (No Angle Fix) | 0.056 | 1.43 | 0.073 | 0.147 | -0.045 | 7.1 |
| **Multi-Frame Gated C2F (+ ±2° Angle Fix)** | **0.026** | **0.67** | **0.036** | **0.072** | **+0.024** | **7.1** |

*Notable takeaway:* An **ungated** sub-pixel localizer (`3.88 mm` MAE, `0.841"` P95) is actually *worse* than a crude integer bounding box (`2.76 mm` MAE, `0.269"` P95) when Frame 0 hits blur or occlusion. Sub-pixel sensitivity amplifies garbage inputs until you put a quality gate in front of it.

![Hardened Pipeline Ablation MAE and Tail Error](figures/01_pipeline_ablation_mae.png)

### 2. Frame Quality Gate: Precision–Recall Curve & 2×2 Confusion Matrix

Across all **`1,500` hardened frames** (`960` clean, `540` degraded):
* **Ranking quality:** **`PR-AUC = 0.922`**, **`ROC-AUC = 0.896`**
* **Operating point:** **`Precision = 0.841`**, **`Recall = 0.865`**, **`F1 = 0.853`**
* **2×2 Confusion Matrix:** `TP = 830` (clean kept), `FN = 130` (clean falsely dropped, **13.5%**), `FP = 157` (degraded slipped through), `TN = 383` (degraded caught)
* **Rejection rate by subtype:** `tee_occ` **89.5%**, `heavy_blur` **86.9%**, `heavy_occ` **85.7%**, `mild_blur` **50.7%**, `grazing_occ` **44.9%**, `clean` **13.5%**.

![Frame Quality Gate PR Curve and 2x2 Confusion Matrix](figures/04_frame_gate_pr_and_confusion.png)

### 3. Zoom Quantization Floor vs. Pinhole Theory

Under realistic JPEG compression and optical softening, multi-frame P95 error crosses the `0.10"` (`2.54 mm`) accuracy budget right around **`24 px` reference ball diameter** (`14 px`: `0.262"` P95; `18 px`: `0.144"` P95; `24 px`: `0.101"` P95; `32 px`: `0.046"` P95; `44 px`: `0.015"` P95).

![Camera Zoom Quantization Floor](figures/02_zoom_resolution_uncertainty.png)

### 4. Two Systematic Biases More Training Frames Cannot Fix

* **Camera elevation foreshortening (`0° → 30°`, true `h = 1.75"`):** Uncorrected estimates drop alongside theory `h · (cos(θ) − 1)` down to **`−0.212"` at `30°`**. Applying `1 / cos(θ)` flattens the curve across all tilt angles (revealing a small constant **`~+0.023"` positive optical bias** from JPEG/Gaussian edge softening slightly shrinking the apparent white ball diameter relative to the tee).
* **Foreground grass-blade occlusion (`0.00" → 0.35"`):** Signed underestimation tracks `−grass_occ` nearly **1:1** (`−0.354"` at `0.35"` occlusion).

![Elevation Foreshortening and Grass Occlusion Bias](figures/03_elevation_and_occlusion_bias.png)

---

## Reproducing Locally

```bash
# 1. Create environment and install package + dev tools
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run unit tests (pinhole math, PR/ROC gate separation, realistic noise MAE)
pytest -v

# 3. Run full hardened benchmark and regenerate results/ + figures/
python scripts/run_metrology_benchmark.py
```
