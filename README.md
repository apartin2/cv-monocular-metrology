# Monocular Broadcast Metrology (`cv-monocular-metrology`)

Companion code and synthetic ground-truth benchmark for the **Computer Vision & Monocular Metrology** series.

How accurately can you measure a small physical vertical height (for example, a golf tee holding a USGA-conforming `1.680 in / 42.672 mm` ball above turf) from a single **uncalibrated-zoom camera feed**—and which engineering stages actually move the needle?

This repository implements a clean, CPU-runnable **4-stage coarse-to-fine metrology pipeline** alongside a sub-pixel **signed-distance-field (SDF) broadcast clip simulator** so every error source—quantization, blur, occlusion, elevation foreshortening, and grass-blade bias—can be measured against exact ground truth.

---

## Pipeline Architecture

1. **Stage 1 — Frame Quality Gate (`FrameQualityGate`):** Rejects motion-blurred frames (ROI Laplacian variance), clubhead/waggle occlusions (contour circularity), and shots that are zoomed out past `min_ball_diam_px`.
2. **Stage 2 — Coarse Ball/Tee Detector:** Fast full-frame HSV detector returning a tight padded Region of Interest around the reference sphere and tee shaft.
3. **Stage 3 — Sub-Pixel Localizer (`4×` upsampled ROI):**
   * Traces 72 radial intensity profiles outward across the bright-sphere-to-turf edge (**excluding the bottom `55°–125°` arc** where the tee attaches to the ball) with parabolic sub-step interpolation and MAD-trimmed Kasa least-squares circle fitting.
   * Locates the sub-pixel tee-to-turf transition directly beneath the ball bottom via smoothed warm-wood-vs-green-turf contrast crossing.
4. **Stage 4 — Known-Reference Pinhole Math & Temporal Aggregation:**
   * Because a sphere projects isotropically to first order while a vertical peg foreshortens by `cos(θ)`, dividing exposed tee pixels by ball diameter pixels cancels camera distance and focal length:
     `height_in = (exposed_px / ref_diam_px) * 1.680 / cos(θ)`
   * Aggregates accepted clean frames via median + MAD outlier rejection and a 1,000-resample bootstrap 95% confidence interval.

---

## Benchmark Results (Simulated Broadcast Clips)

* **Ablation set:** `60` varied clips × `25` frames = `1,500` frames (`5` motion-blurred + `3` clubhead-occluded per clip; heights `0.85"–2.45"`, ball diameters `22–54 px`, elevation angles `6°–26°`).
  * `58 / 60` clips yielded valid detections across all four estimators (the 2 dropped clips occurred when Frame 0 had heavy occlusion preventing naive single-frame detection, or failed strict gates).
  * **Frame Quality Gate:** `precision = 1.000`, `recall = 1.000` (`TP=1,020`, `FP=0`, `FN=0`, `TN=480`).

| Method | MAE (in) | MAE (mm) | RMSE (in) | P95 Abs Err (in) | Signed Bias (in) | p50 ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Naive Single-Frame Integer BBox | 0.209 | 5.30 | 0.461 | 1.275 | -0.192 | 1.1 |
| Single-Frame C2F Sub-Pixel (+ Angle) | 0.053 | 1.34 | 0.161 | 0.196 | +0.050 | 7.5 |
| Multi-Frame Gated C2F (No Angle Fix) | 0.069 | 1.75 | 0.085 | 0.162 | -0.069 | 5.8 |
| **Multi-Frame Gated C2F (+ Angle Fix)** | **0.005** | **0.12** | **0.006** | **0.015** | **+0.004** | **5.8** |

> **Reality-check caveat:** `0.12 mm` (`0.005"`) is the **synthetic simulator ceiling** with clean Lambertian lighting, known elevation angle `θ`, and zero lens distortion. On real broadcast video—where grass blades, compression artifacts, imperfect tilt estimates, and shadows dominate—expect real-world error to land closer to `~1–3 mm` (`0.04–0.12"`), and **use the elevation/occlusion bias curves below to budget those systematic errors explicitly.**

![Pipeline Ablation MAE and Tail Error](figures/01_pipeline_ablation_mae.png)

### Zoom Quantization Floor vs. Pinhole Theory

Sweeping reference ball diameter from `14 px` to `60 px` shows why integer bounding boxes miss a `0.10"` budget below `~24 px`, while multi-frame sub-pixel fitting stays cleanly beneath the single-frame analytical `1σ` curve:

![Camera Zoom Quantization Floor](figures/02_zoom_resolution_uncertainty.png)

### Two Systematic Biases More Training Data Cannot Fix

* **Camera elevation foreshortening (`0° → 30°`, true `h = 1.75"`):** Uncorrected estimates track theory `h · (cos(θ) − 1)` down to **`−0.233"` at `30°`** (`theory: −0.234"`). Applying `1 / cos(θ)` restores signed bias to **`+0.001"` to `+0.004"`**.
* **Foreground grass-blade occlusion (`0.00" → 0.35"`):** Because the camera cannot see below the blade tips, signed underestimation tracks `−grass_occ` nearly **1:1** (`−0.354"` at `0.35"` occlusion). That is a *physical observability limit*—in production, you flag high-grass frames or apply an empirically calibrated turf offset rather than blaming the detector.

![Elevation Foreshortening and Grass Occlusion Bias](figures/03_elevation_and_occlusion_bias.png)

---

## Reproducing Locally

```bash
# 1. Create environment and install package + dev tools
uv venv .venv --python 3.12
uv pip install -e ".[dev]"

# 2. Run unit tests (pinhole math, sub-pixel accuracy, quality gate)
pytest -v

# 3. Run full synthetic broadcast benchmark and regenerate results/ + figures/
python scripts/run_metrology_benchmark.py
```

## Adapting to Real Broadcast Footage (Parts 3–4 Roadmap)

This repo isolates the **geometry, gating, and sub-pixel measurement core** with zero external weights so it runs in seconds anywhere. When migrating to real broadcast video:
1. Swap Stage 2 (`_find_ball_candidate`) for a fine-tuned **YOLO / RT-DETR** detector bootstrapped offline via **Grounding DINO + SAM 2**.
2. Swap Stage 3 (`_measure_subpixel_in_roi`) for a **keypoint heatmap model** (`HRNet` / `ViTPose`) or segmentation mask trained on tight native-resolution crops, keeping the exact same `estimate_height_from_reference()` contract.
3. Estimate `elevation_deg` from venue camera specs, tee-marker geometry, or a horizon/vanishing-point prior—and propagate angle uncertainty `σ_θ` directly alongside `σ_px`.
