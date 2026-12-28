# Production Readiness Benchmark (Steps 3-5) Summary

- Total runtime: `122.59s` (`BroadcastKeypointUNet` on `NVIDIA GeForce GTX 1660 Ti`, Keypoint R-CNN BSD-3 pose detector)
- **Step 3 (Pose-Guided ROI Anchoring):** `8/8` exact at 4K and `8/8` exact at 1080p with **zero hand-placed boxes or ROI centers**; mean ROI error on measurable stills = `6.09 px` (4K) / `3.31 px` (1080p).
- **Step 4 (TTA Uncertainty & Conformal):** Split-conformal target `90%` -> empirical test coverage `82.5%` (mean half-width `2.18 mm`). On `1080p`, MAE drops from `1.097 mm` (100% cov) to `1.156 mm` at matched `35%` coverage (`AURC = 1.091 mm`).
- **Step 4 (Shot-Level 12-Frame Aggregation):** On 60 mixed shots (48 standard + 12 degraded), abstaining at `composite_unc <= 0.0472` keeps `80.0%` of shots with shot MAE `1.18 mm` (vs. `1.468 mm` single-frame; degraded accepted = `0/12`).
- **Step 5 (Camera Tilt):** Ground-level (`2-8 deg`) bias is `<0.4 mm` (`0.4%` at 5 deg); tower cameras (`10-25 deg`) suffer `0.6-3.6 mm` systematic underestimation (`1.5-9.4%`) unless calibrated to `+/-3 deg`.
