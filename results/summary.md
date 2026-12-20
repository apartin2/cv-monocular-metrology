# Monocular Metrology Benchmark Summary

- **Ablation clips:** 58 / 60 clips (1,500 frames; 5 blurred + 3 occluded per clip)
- **Frame quality gate:** precision = 1.000, recall = 1.000

| Method | MAE (in) | MAE (mm) | RMSE (in) | P95 Abs Err (in) | Signed Bias (in) | p50 ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Naive Single-Frame Integer BBox | 0.209 | 5.30 | 0.461 | 1.275 | -0.192 | 1.1 |
| Single-Frame Coarse-to-Fine Sub-Pixel (+ Angle) | 0.053 | 1.34 | 0.161 | 0.196 | +0.050 | 7.5 |
| Multi-Frame Gated C2F (Uncorrected Angle) | 0.069 | 1.75 | 0.085 | 0.162 | -0.069 | 5.8 |
| Multi-Frame Gated C2F (+ Elevation Fix) | 0.005 | 0.12 | 0.006 | 0.015 | +0.004 | 5.8 |
