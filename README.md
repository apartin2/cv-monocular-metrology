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

## Part 5 — Real Full-Body Golfer Stills, Swing-Phase Gating & Metrology-Safe Distortion Multiplier (`v5`)

Close-up macro shots of a golf ball never happen on real tournament broadcasts. `src/cv_metrology/broadcast_stills.py` upgrades the pipeline to **8 real `3.2K–4K` full-body public-license golfer tee-shot stills** from Wikimedia Commons (including PGA TOUR winners **Mike Weir** at the 2008 U.S. Open and **Ernie Els**, plus 6 `3840×2555` full-body address/takeaway stills), where a `1.680"` golf ball spans **`~40–42 px` at `4K`**, **`~20–21 px` at `1080p`**, and **`~13–14 px` at `720p`** (`< 0.03%` of the frame).

### 1. Three Real-World Broadcast Findings That Synthetic Close-Ups Miss

1. **Full-frame color detectors collapse (`0/2` valid ball locks on `1080p`):** Across full-body stills, naive full-frame HSV locks onto white hats, white shirts, Ernie Els's white golf shoes, or `USGA` tee markers (`539–1,235 px` away from the tee). Anchoring a native `112×112` ROI off the golfer's kinematic stance eliminates 99% of distractors without downsampling the ball.
2. **The Heel-Side 460cc Driver Occlusion Law (`8/8` exact phase triage, `160`-frame perturbed `F1 = 0.919`):** On all 5 heel-side static-address photos (`still_01..05`), the `460cc` driver head sits directly between the camera and the tee peg, occluding `100%` of the tee shaft and `55–70%` of the ball. On heel-side angles, static address is physically unmeasurable—the clean measurement window opens **`~200–450 ms` into the takeaway/backswing** (`still_06`, `still_07` Mike Weir) right after the clubhead clears the ball! Using Euclidean distance-transform inscribed-sphere ratios (`cv2.distanceTransform`) avoids the "white-tee lollipop" contour trap while separating unobstructed teed balls from clubhead crescents and post-impact empty turf (`still_08` Ernie Els).
3. **Why Naive Classification Augmentation Breaks Physical Metrology (`40×` multiplier on `GTX 1660 Ti`):**
   * Standard classification-style non-isotropic `RandomResizedCrop` aspect stretching (`48 → 1,920` patches) **degraded `1080p` accuracy by `2.3×`** (`5.39 mm → 12.41 mm`) because unequal X/Y scaling turns a spherical reference ball into an ellipse and corrupts vertical-to-horizontal height supervision.
   * **Metrology-Safe Broadcast Distortion (`48 → 1,920` patches)**—propagating 5 sub-pixel landmarks analytically through homography tilt/roll warps, atmospheric heat-shimmer `cv2.remap` fields, `4K → 1080p → 720p` PSF pyramids, and `YUV 4:2:0` chroma subsampling—cut out-of-scene `1080p` error **`4.9×` vs. unaugmented seed (`5.39 → 1.11 mm`)**, **`11.2×` vs. naive aspect-stretch aug (`12.41 → 1.11 mm`)**, and **`18.7×` on painted/white/step tees vs. classical `R-G` OpenCV (`22.11 → 1.18 mm`)**!

![Real Full-Body Stills Triage and Kinematic Phase Gate](figures/10_real_stills_kinematic_triage.png)

### 2. Out-of-Scene Resolution & Augmentation Ablation (`N = 360` Unseen Course / U.S. Open Patches)

Trained strictly on 6 real scenes (`still_01..05, 08`) on `NVIDIA GeForce GTX 1660 Ti` (`BroadcastKeypointUNet`, `125,109` params, `SpatialSoftArgmax2d`, `0.55 ms/patch` GPU / `11.6 ms/patch` CPU) and tested strictly out-of-scene on `still_06` and `still_07` (Torrey Pines) turf across 5 tee styles (`white_painted`, `natural_wood`, `two_tone_step`, `dark_matte`, `yellow_plastic`):

| Pipeline / Training Regime | Train Crops | `4K` MAE (mm) | `1080p` MAE (mm) | `720p` MAE (mm) | `1080p` Wood (mm) | `1080p` Painted / White (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Classical OpenCV C2F (`R - G` Wood) | 0 | 14.73 | 19.60 | 22.73 | 9.52 | 22.11 |
| `BroadcastKeypointUNet` — Seed Only (`1×`) | 48 | 2.58 | 5.39 | 9.30 | 3.78 | 5.80 |
| `BroadcastKeypointUNet` — Naive Aspect Aug (`40×`) | 1,920 | 8.13 | 12.41 | 19.18 | 11.75 | 12.57 |
| **`BroadcastKeypointUNet` — Metrology-Safe (`40×`)** | **1,920** | **0.98** | **1.11** | **1.86** | **0.82** | **1.18** |

![Out-of-Scene Broadcast Distortion Multiplier and Tee-Color Generalization](figures/11_distortion_multiplier_and_resolution_ablation.png)

### 3. Zero-Synthetic-Pixel Holdout on Untouched Real Golfer Photographs

Evaluated directly on the **completely unaltered real photographs** (never seen during training) across native `4K`, `1080p YUV 4:2:0`, and `720p YUV 4:2:0`:

* **`still_07` — PGA TOUR Pro Mike Weir (2008 U.S. Open, white wooden TOUR tee, `true = 1.050" / 26.67 mm`):**
  * `BroadcastKeypointUNet`: **`0.973"` (`1.96 mm` err)** at `4K` (`40 px` ball), **`0.944"` (`2.69 mm` err)** at `1080p` (`20 px` ball), **`0.998"` (`1.33 mm` err)** at `720p` (`13.3 px` ball) — vs. Classical `R-G` OpenCV `0.000"` (`26.67 mm` miss across all tiers).
* **`still_06` — Full-Body Takeaway Still (blue/orange two-tone castle step tee, `true = 1.660" / 42.16 mm`):**
  * `BroadcastKeypointUNet`: **`1.641"` (`0.47 mm` err)** at `4K` (`42 px` ball), **`1.467"` (`4.90 mm` err)** at `1080p` (`21 px` ball), **`1.544"` (`2.95 mm` err)** at `720p` (`14 px` ball) — vs. Classical `R-G` OpenCV `0.421"` (`31.46 mm` err at `4K`, `42.16 mm` miss at `1080p/720p`).

![Zero-Synthetic-Pixel Holdout Test on Untouched Real Golfer Photos](figures/12_real_tour_holdout_overlays.png)

---

## Reproducing Locally

```bash
# 1. Create environment and install package + dev tools (+ optional foundation / broadcast PyTorch extras)
uv venv .venv --python 3.12
uv pip install -e ".[dev,foundation,broadcast]"

# 2. Run offline unit tests (pinhole math, PR/ROC gate, video cuts/Kalman/flow, distillation, broadcast stills)
pytest -v

# 3. Run benchmarks and regenerate results/ + figures/
python scripts/run_metrology_benchmark.py
python scripts/run_video_benchmark.py
python scripts/run_foundation_benchmark.py
python scripts/run_broadcast_stills_benchmark.py
```
