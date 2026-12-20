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

## Part 3 — Uncut Broadcast Video Tracking & Temporal Horizon (`v3`)

`src/cv_metrology/video.py` extends the frame-level pipeline to **uncut 120-frame (4.0 s @ 30 fps) broadcast sequences** containing a wide pre-shot (`0–21`), hard cut (`22`), camera zoom/pan (`22–36`), golfer waggle with clubhead & white-glove distractors (`37–51`), pre-impact address window (`52–87`), impact launch (`88–103`), hard cut (`104`), and post-shot sky tracer (`104–119`):

1. **HSV Bhattacharyya shot-boundary detection** splits the video into contiguous camera segments and selects the tee-box segment.
2. **5-state constant-velocity Kalman filter** (`[cx, cy, vx, vy, diam]`) gates sudden white-glove distractor jumps (`max_jump_px = 18`) and triggers an impact stop when launch velocity spikes.
3. **Farneback ROI optical flow** enforces stillness (`p75 flow ≤ 0.55 px/frame`) before accepting frames into the final MAD-filtered median.

### Uncut Video Benchmark (`N = 30` clips × `120` frames = `3,600` frames)

| Strategy | Valid Clips | MAE (in) | MAE (mm) | P95 Err (in) | p50 ms/frame |
|---|---:|---:|---:|---:|---:|
| Untrimmed Random Frame (C2F Ungated) | 23/30 | 0.726 | 18.45 | 2.227 | 7.5 |
| Frame-Gate Only (All 120 Frames) | 30/30 | 0.021 | 0.53 | 0.049 | 7.2 |
| **Full Video Pipeline (Cuts + Kalman + Flow + Gate)** | **30/30** | **0.019** | **0.49** | **0.047** | **8.7** |

* **Clean Address Window Selection:** `Precision = 0.888`, `Recall = 0.973`, `F1 = 0.929` (`TP = 963`, `FP = 121`, `FN = 27`).
* **Temporal Bias–Variance Horizon:** Even on clean stationary frames (`N = 1 → 30`), clip MAE flattens at **`~0.86 mm`** (exact tilt, `0.00"` grass) and **`~1.70 mm`** (`±2°` tilt noise, `0.06"` grass) instead of collapsing as `1/√N`—because frames from the *same* camera mount, lighting, and codec share correlated clip-level bias!

![Broadcast Timeline Diagnostics](figures/05_broadcast_timeline_diagnostics.png)

![Uncut Video Pipeline Ablation](figures/06_video_pipeline_ablation.png)

![Temporal Bias-Variance Horizon](figures/07_temporal_bias_variance_floor.png)

---

## Part 4 — Foundation Vision (`CLIP ViT-B/32`), Distillation & ROI Noise Resilience (`v4`)

`src/cv_metrology/foundation.py` runs real **ONNX `CLIP ViT-B/32`** (`Qdrant/clip-ViT-B-32-vision` + `Qdrant/clip-ViT-B-32-text` via `fastembed`) on CPU to benchmark foundation models as **offline zero-shot teachers and coarse ROI proposers** rather than direct pixel measurers:

| Model | Macro-F1 | 10-Bin ECE | p50 ms | p95 ms |
|---|---:|---:|---:|---:|
| CLIP ViT-B/32 Zero-Shot (Raw `τ=0.05`) | 1.000 | 0.440 | 44.42 | 54.62 |
| CLIP ViT-B/32 Zero-Shot (Temp-Scaled) | 1.000 | 0.022 | 44.42 | 54.62 |
| **Distilled Student (CLIP Pseudo-Labels, 0 Human Labels)** | **1.000** | **0.002** | **1.46** | **2.16** |
| Supervised Student (120 Human Labels) | 1.000 | 0.001 | 1.38 | 2.01 |

* **Prompt phrasing swing:** Verbose descriptive prompts collapsed `wide_pre` into `sky_tracer` (**`0.667` accuracy / `0.556` F1**), while concise natural prompts hit `1.000` on these 3 visually distinct camera classes (`1.000` is the synthetic separability ceiling—real broadcast crowds/overlays will score lower).
* **Calibration trap:** Even at 100% accuracy, raw `CLIP` softmax confidence carried **`ECE = 0.440`**; single-parameter temperature scaling cut it `20×` to **`0.022`**.
* **Distillation speedup:** Using high-confidence `CLIP` pseudo-labels (`78/120` frames kept at `conf >= 0.42`, purity `1.000`), the 44-dim compact CPU student matched accuracy at **`30×` lower latency (`1.46 ms` vs `44.42 ms` — `0.04` vs `1.23` CPU-hours per 100k frames)**.
* **Coarse-box noise resilience:** At `σ = 2–3 px` box jitter, direct coarse-box height error jumps to **`4.12–6.37 mm`** (`P95 = 10.1–14.0 mm`), while handing the *exact same noisy box* to Stage 3 sub-pixel localization holds MAE at **`0.58–0.83 mm`** (**`7×` lower error**).

![CLIP Zero-Shot vs Distilled Student](figures/08_clip_triage_and_distillation.png)

![Coarse Box Noise vs Stage 3 Sub-Pixel Refinement](figures/09_foundation_noise_vs_subpixel_refinement.png)

---

## Reproducing Locally

```bash
# 1. Create environment and install package + dev tools (+ optional foundation extra)
uv venv .venv --python 3.12
uv pip install -e ".[dev,foundation]"

# 2. Run offline unit tests (pinhole math, PR/ROC gate, video cuts/Kalman/flow, distillation)
pytest -v

# 3. Run benchmarks and regenerate results/ + figures/
python scripts/run_metrology_benchmark.py
python scripts/run_video_benchmark.py
python scripts/run_foundation_benchmark.py
```
