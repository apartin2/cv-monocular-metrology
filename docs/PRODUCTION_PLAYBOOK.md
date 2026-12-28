# Production Playbook: Broadcast Monocular Tee-Height Metrology

A practical engineering and evaluation guide for standing up a monocular tee-height measurement pipeline on **licensed tournament broadcast footage** and fairly benchmarking it against external vendors (for example, a vendor reporting measurements on `~35%` of captured shots).

---

## 1. Start With the Downstream Decision (Before Labeling a Single Frame)

Required physical accuracy dictates your entire camera, labeling, and abstention budget:

| Downstream Use Case | Typical Error Budget | Minimum Ball Diam | Tilt Calibration Needed? | Recommended Output |
|---|---:|---:|---|---|
| **Coarse Coaching / Broadcast Graphic Buckets** (`low < 1.0"`, `mid 1.0–1.5"`, `high > 1.5"`) | `±0.15"` (`3.8 mm`) | `~14 px` (`720p`+) | Only on steep towers (`>18°`) | Class probability + abstain on boundary |
| **Launch-Condition / Stroke-Gained Analytics** | `±0.10"` (`2.54 mm`) | `~18–20 px` (`1080p`+) | Required for towers (`>=10°`) to `±3°` | Point estimate + 90% conformal interval |
| **Equipment R&D / Driver-Loft Optimization** | `±0.05"` (`1.27 mm`) | `~30–40 px` (`4K` or tight zoom) | Required (`±1–2°`) + grass-height audit | Multi-frame shot median + strict abstention |

> **Hard physics reminder:** Even a perfect neural network cannot beat foreground grass occlusion (`1:1` negative bias) or uncalibrated tower foreshortening (`1 - cos(θ)`). If your use case requires `< 2.5 mm` accuracy, budget first for **camera-angle metadata** and **physical gauge ground truth**, not a bigger backbone.

---

## 2. Recommended Licensed Data Layout & Leakage-Free Splits

Keep licensed video and extracted frames strictly **outside** the Git repository (mounted object store or local scratch directory referenced via env var `METROLOGY_DATA_ROOT`):

```text
$METROLOGY_DATA_ROOT/
├── manifests/
│   ├── shots.jsonl              # shot_id, tournament_id, hole, camera_id, fps, elevation_deg, vendor_pred_in
│   ├── annotations_v1.jsonl     # 5 keypoints + swing_phase + occlusion flags + annotator_id
│   └── calibration_gauge.jsonl  # physical caliper/gauge ground-truth shoot (100-200 swings)
├── frames_native/               # lossless PNG or high-bitrate JPEG extracted at native resolution
├── rois_112/                    # pose-anchored native crops (never downsampled full-frame!)
└── models/
    └── keypoint_unet_v1.pt
```

**Mandatory split rule:** Split train / validation (conformal calibration) / test strictly by **tournament + hole + camera_id** (or at minimum by **shot/scene**). Splitting by frame leaks identical turf texture, lighting, and camera elevation across train and test, inflating accuracy by `2–4×`.

---

## 3. Minimal High-Leverage Annotation Spec

Every labeled frame needs only **5 sub-pixel landmarks** on a native-resolution crop around the ball + tee, plus lightweight frame metadata:

1. **5 Keypoints (pixel coordinates in native frame or crop):**
   - `0: ball_top` — top outer edge of the white sphere
   - `1: ball_bottom` — bottom outer rim of the sphere (where the ball meets the tee cup; ignore cup shadow)
   - `2: ball_left` — leftmost outer edge of the sphere (horizontal chord is unaffected by the tee cup)
   - `3: ball_right` — rightmost outer edge of the sphere
   - `4: tee_base` — where the tee peg enters the turf surface
2. **Swing-Phase Label (1 of 5):**
   - `static_address_occluded` (heel-side 460cc driver blocks tee shaft)
   - `takeaway_unobstructed` (clubhead cleared ball, typically `200–550 ms` after wrist motion onset)
   - `backswing_unobstructed`
   - `post_impact_empty`
   - `unusable_angle` (crowd/player/graphics occlude ball or ball `< 12 px`)
3. **Camera & Quality Flags:**
   - `camera_id`, `azimuth_class` (`heel_dtl`, `toe_dtl`, `face_on`, `tower_oblique`)
   - `tee_style` (`white_painted`, `natural_wood`, `dark_matte`, `step_castle`, `colored_plastic`)
   - `grass_ambiguity_flag` (`true` if tall grass blades hide the peg insertion point)

**Blind double-annotation audit:** Have two annotators blindly label the same **50–100 broadcast frames** (zero model predictions visible!). In our real-photo audit (`still_06`, `still_07`), pixel reading alone on real grass carries `±0.11–0.13 in` (`±2.8–3.3 mm`) 95% localization uncertainty. Measuring inter-annotator disagreement upfront establishes your *pixel-label noise floor* before you chase phantom millimeter gains.

---

## 4. The 1-Day Physical Ground-Truth Calibration Shoot

Broadcast pixel labels cannot independently prove `< 2.5 mm` physical accuracy because grass blades and shaded ball rims create `2–4 px` human reading ambiguity. Schedule one **half-day practice-facility shoot** before committing to production metrics:

* **Ground truth:** Use a physical tee-height gauge or digital calipers to set exact exposed heights across `7` levels: `0.50", 0.75", 1.00", 1.25", 1.50", 1.75", 2.00"`.
* **Tee variety:** Rotate across **white-painted TOUR wood**, **natural wood**, **black matte**, and **colored/step tees** (never evaluate only on warm-wood tees).
* **Camera rigs:** Record `100–200` swings across `3–4` realistic broadcast angles simultaneously (or sequentially):
  1. Ground-level heel-side (`~3–6°` elevation, `1080p` / `4K`, telephoto zoom matching `16–28 px` ball diameter)
  2. Low broadcast tower (`~12°` elevation)
  3. High broadcast tower (`~20–24°` elevation)
  4. Face-on tee box (`~5–10°` elevation)
* **Survey camera geometry:** Measure each tripod/tower height `h` and horizontal distance `d` to the tee box with a rangefinder (`elevation_deg = atan2(h, d)`).

This single 100–200 swing dataset validates **true millimeter accuracy**, calibrates your **split-conformal intervals**, and detects **systematic bias** (grass occlusion, tilt residual, white-tee bias) that pixel-only labels hide.

---

## 5. Per-Camera Tilt Calibration Workflow

Use `cv_metrology.camera_tilt` with the following hierarchy:

1. **Tier 1 (Recommended — Production Standard):** Surveyed tower height `h` and horizontal distance `d` per hole/camera ID → `elevation_from_geometry(h, d)`. Typical accuracy: `±1–2°`.
2. **Tier 2 (Pre-Tournament Setup Fallback):** Place a flat high-contrast circular calibration disk/ring (`0.50 m` diameter) on the tee box for 5 seconds during camera check → fit ellipse → `elevation_from_ground_ellipse(major_px, minor_px)`.
3. **Tier 3 (Last Resort):** Horizon row + focal length from lens encoder/HFOV/EXIF → `elevation_from_horizon(y_target, y_horizon, f_px, principal_y_px)`. **Caveat:** Golf courses are ringed by trees and hills that sit *above* the true geometric horizon; only use Tier 3 when a flat horizon or distant waterline is visible.

**Calibration rule of thumb (on a `1.50"` tee):**
* **Ground-level cameras (`2–8°`):** Uncorrected bias is `< 0.4 mm` (`0.4%` at `5°`). Zero-tilt assumption is safe.
* **Tower cameras (`10–25°`):** Uncorrected bias grows from `0.6 mm` (`10°`) to `2.3 mm` (`20°`) and `3.6 mm` (`25°`). Calibrating each tower to `±3°` cuts residual tilt error below `0.7 mm` even at `20°`.

---

## 6. Paired Evaluation Protocol: Auditing a "~35% Coverage" Vendor

A vendor claiming `"sub-2.5 mm accuracy on ~35% of shots"` cannot be compared directly to a `100%`-coverage frame MAE. Always decompose end-to-end coverage into its four multiplicative funnel stages (`BroadcastCoverageFunnel`):

$$\text{End-to-End Coverage} = P(\text{shot shown}) \times P(\text{usable angle \& takeaway phase}) \times P(\text{ball} \ge 16\text{ px}) \times P(\text{model accepts})$$

### How to Run a Fair Paired Bake-Off (200–500 Identical Licensed Shots)

Run both the vendor output and your internal pipeline on the **exact same 200–500 tee shots** and require four tables:

1. **Funnel Attrition Table:** For every dropped shot, log *why* it was dropped (`not_shown`, `angle_occluded`, `ball_too_small`, `high_uncertainty_abstain`).
2. **Matched-Intersection Accuracy (`Vendor ∩ Internal`):** Compare MAE, P95, and signed bias strictly on shots **both** systems chose to measure. This eliminates cherry-picking bias.
3. **Disjoint-Coverage Audit (`Vendor \ Internal` vs. `Internal \ Vendor`):** Measure error on shots *only one* system accepted. This reveals whether higher coverage adds useful data or hides high-error guesses.
4. **Risk–Coverage Curve (`AURC`, `MAE @ 35%`, `Coverage @ 2.54 mm`):** Sweep your internal model's TTA uncertainty threshold (`compute_risk_coverage_curve`) to compare accuracy at the vendor's exact coverage rate.

### Six Questions to Ask Any Tee-Measurement Vendor

1. **Denominator definition:** Is your `~35%` coverage calculated over *all tournament tee shots played* or only *broadcast-shown tee shots*?
2. **Ground-truth methodology:** Was your stated accuracy validated against **physical gauge/caliper tee heights** or against human pixel clicks?
3. **Slice breakdown:** What is your MAE, P95, and signed bias split by **camera elevation** (ground vs. tower) and **tee color** (white-painted TOUR vs. wood vs. dark)?
4. **Abstention & uncertainty:** Do you return a per-shot calibrated uncertainty interval and explicit abstention reason codes?
5. **Heel-side driver occlusion:** On heel-side down-the-line angles, do you measure during the **takeaway/backswing window** after the 460cc driver head clears the ball?
6. **Blind paired audit:** Can we run a blind paired evaluation on 200–500 shots from our licensed feed (including a gauge-truth subset)?

---

## 7. Commercial Licensing, Runtime & 4-Week Rollout Plan

### Licensing Hygiene
* **Pose anchoring (`Step 3`):** This repo uses `torchvision.models.detection.keypointrcnn_resnet50_fpn` (**BSD-3-Clause**) so commercial projects avoid copyleft obligations. If you swap in a faster pose detector in production, choose permissively licensed weights/runtimes (e.g., Apache-2.0 / MIT ONNX exports such as MediaPipe or permissively licensed RTMPose builds) and avoid **AGPL-3.0** packages (such as default Ultralytics YOLO releases) unless your organization holds a commercial license.
* **Keypoint U-Net (`Stage B`):** Custom `125k`-parameter PyTorch model trained from scratch on your own licensed data + metrology-safe distortions (**MIT** in this repo).

### Runtime Architecture (Broadcast Video)
* **Shot boundary + takeaway detection:** Run lightweight shot-cut detection and pose wrist tracking (`estimate_takeaway_window`) on strided frames (e.g., every 3rd–5th frame) to find the `~200–600 ms` unobstructed takeaway window (`8–25` frames at `30–60 fps`).
* **Native ROI anchoring:** Run `find_ball_roi_from_pose` once per shot window (the ball is stationary on the tee until impact!) to crop native `112×112` patches without downsampling.
* **Sub-pixel keypoint inference + TTA uncertainty:** Run 8-member batched TTA (`~3–5 ms/frame` on mid-range GPU) across the takeaway window frames, filter by `max_sigma_in`, apply MAD outlier trimming (`aggregate_shot_predictions`), and apply per-camera `1 / cos(θ)` de-foreshortening.

### Suggested 4-Week January Ramp-Up
* **Week 1:** Ingest `200–500` licensed broadcast tee shots; run blind 50-frame double-annotation audit; run the 1-day practice-facility physical-gauge shoot (`100–200` swings).
* **Week 2:** Fine-tune `BroadcastKeypointUNet` with `apply_metrology_safe_broadcast_distortion` on strictly tournament/camera-disjoint splits; calibrate split-conformal 90% intervals on validation shots.
* **Week 3:** Wire up per-camera tilt metadata (`camera_tilt.py`) + takeaway-window multi-frame aggregation (`pose_anchor.py` + `uncertainty.py`); run full risk-coverage curve audit.
* **Week 4:** Run the paired `Vendor vs. Internal` evaluation on the shared 200–500 shot test set; lock operating abstention threshold (`max_sigma_in`, `min_accepted_frames`) to hit your product error budget.

---

## 8. Addendum: Time of Day, Weather, Fog/Smog & Occlusion Hardening

Outdoor tournament golf spans early-morning fog (`~6:45 AM`), harsh midday overhead sun, rain squalls with tower wind sway, and late-afternoon golden-hour backlight (`~3200K`). This addendum explains **what modern CV (2025–2026) actually solves**, **what physics still makes unsolvable**, and **how our codebase handles each condition** (verified in `scripts/run_environmental_stress_benchmark.py` and `results/environmental_stress_benchmark.json`).

### 8.1 What Modern CV Solved vs. Hard Physical Limits

* **Solved / Dramatically Improved:**
  * *Macro localization in poor weather:* Modern pretrained pose/foundation models reliably locate the golfer, ankles, and wrist takeaway tracks even in fog, twilight, rain, or backlit silhouettes.
  * *Photometric invariance inside the local ROI:* A learned spatial keypoint U-Net trained with physically grounded weather/lighting augmentations (`env_aug=True`) generalizes across `3200K` golden hour, cast shadows, backlight, and telephoto haze—where classical color rules (`HSV`, `R - G`) and daylight-only models completely collapse.
* **NOT Solved (Physics & Information-Theoretic Limits):**
  * *Persistent tee-base occlusion (tall grass blades, divot lip, puddle, foreground tee marker):* No model can see blocked photons without hallucinating the dataset mean. Persistent occlusion **must be detected and abstained** via a dedicated visibility head (`vis_tee_base`), never inpainted.
  * *Sub-pixel SNR collapse under dense fog + H.264 compression:* Long telephoto lenses (`20–60 m` path length) lose edge contrast exponentially via Koschmieder's law (`I = J · t + A · (1 - t)`), and broadcast `YUV 4:2:0` encoders quantize low-contrast `2 px` tees first. Once SNR collapses, abstain via `composite_uncertainty_score` (`heatmap_entropy` + TTA `sigma`).

### 8.2 Condition-by-Condition Engineering Guide & Measured Impact

All numbers below come from `results/environmental_stress_benchmark.json` (strictly out-of-scene unseen Torrey Pines / course turf at `1080p`):

| Environmental Condition | Why Naive / Daylight CV Fails | Production Fix in This Repo | Measured Benchmark Impact (`1080p`) |
|---|---|---|---|
| **Golden Hour (`3200K`) & Cast Shadows** | Blue channel collapses (`B < 100`), breaking daylight white-ball heuristics; sharp cast shadows create fake "double-tee" edges | `find_ball_roi_lighting_invariant` (CLAHE + circular disk-vs-annulus + 4-quadrant isotropy filter) + `apply_environmental_effects(color_temp_k, cast_shadow=True)` | ROI locks: **`1/2 (72.8 px) → 2/2 (3.3 px)`**; UNet MAE: **`17.85 mm → 1.75 mm`** (`10.2×` cut) |
| **Backlit Silhouette** | Ball interior turns dark gray against bright sunlit grass, inverting normal white-on-green polarity | Signed-magnitude circular matched filter (fires on dark *or* bright balls) + `backlit=True` training aug + horizontal chord (`0.75 * horiz`) | ROI locks: **`1/2 (72.8 px) → 2/2 (6.7 px)`**; UNet MAE: **`28.77 mm → 1.33 mm`** (`21.6×` cut) |
| **Morning Fog / Smog / Telephoto Haze** | Koschmieder airlight veil flattens contrast *before* H.264 block quantization smears thin tees | Pre-codec `fog_transmission` augmentation (do **not** run upstream dehazing!) + `heatmap_entropy` abstention when contrast collapses | ROI locks: **`1/2 (65.5 px) → 2/2 (2.8 px)`**; UNet MAE: **`3.79 mm → 1.44 mm`** (`2.6×` cut) |
| **Rain Streaks & Wind Tower Sway** | Rain streaks occlude `1–2` frames; `400 mm` tower sway shifts static crops `±2–5 px/frame` | `stabilize_roi_centers_phase_corr` (sub-pixel Fourier phase correlation) + 12-frame MAD-trimmed median (`aggregate_shot_predictions`); skip single-frame deraining | Wind track residual: **`0.41 px`**; Rain+wind MAE: **`1.83 mm → 1.40 mm`** |
| **Persistent Tall Grass on `tee_base`** | Grass hides peg-soil contact (`1:1` negative bias: **`−6.43 mm` signed bias**, `7.53 mm` MAE on daylight UNet!) | Auxiliary **`vis_tee_base` visibility head** (`BroadcastKeypointUNet.forward_with_visibility`) supervised by `grass_ambiguity_flag` + `min_tee_base_visibility=0.50` gate | Visibility **`ROC-AUC = 0.974`** (`85.0%` occluded rejected, `93.8%` clean kept; mixed MAE `1.82 → 1.33 mm`) |

> **Critical anti-pattern — Do NOT run upstream AI restoration (dehazing, deraining, or super-resolution) before metrology:** Dehazing amplifies H.264 block boundaries, deraining networks frequently erase thin vertical tees (which look geometrically identical to vertical rain streaks), and generative super-resolution hallucinates sharp edges at the wrong sub-pixel location. Always train the keypoint head directly on physically degraded pre-codec frames and aggregate temporally across the `12–25` frame takeaway window.

### 8.3 Stratified Weather & Time-of-Day Vendor Audit Protocol

A vendor's headline `"35% coverage at <2.5 mm"` often conceals **`55%+` coverage at bright noon** and **`<10%` coverage (or silent `10+ mm` drift) during morning fog and late-afternoon shadows**. During your paired `200–500` shot bake-off (Section 6), add one mandatory stratification tag (`lighting_weather_slice`) to `shots.jsonl`:

1. `midday_clear` (`10:00–15:00`, direct sun, clear air)
2. `low_sun_shadow_or_backlit` (early morning / late afternoon low sun, long cast shadows across tee box)
3. `overcast_or_haze` (flat clouds, morning fog, telephoto smog/humidity)
4. `rain_or_high_wind` (precipitation streaks, wet glossy turf, visible tower sway)

Require **coverage, intersection MAE, P95, and signed bias** separately for each slice. In your 1-day practice-facility physical-gauge shoot (Section 4), split your `100–200` swings across at least **two time-of-day blocks** (e.g., `7:30 AM` low sun/dew + `12:30 PM` overhead sun) so both calibration and conformal intervals cover real illumination shift.

