# Hardened Monocular Metrology Benchmark Summary (v2)

- **Ablation clips:** 60 / 60 clips (1,500 frames; JPEG + optical softening + mild/heavy blur + heavy/grazing/tee-only occlusion + ±2° tilt noise)
- **Frame quality gate:** PR-AUC = 0.922, ROC-AUC = 0.896 | Operating point P = 0.841, R = 0.865, F1 = 0.853
- **2×2 Confusion Matrix:** TP = 830, FP = 157, FN = 130, TN = 383

| Method | MAE (in) | MAE (mm) | RMSE (in) | P95 Abs Err (in) | Signed Bias (in) | p50 ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Naive Single-Frame Integer BBox | 0.109 | 2.76 | 0.141 | 0.269 | -0.104 | 1.2 |
| Single-Frame C2F Sub-Pixel (Ungated, ±2° Tilt) | 0.153 | 3.88 | 0.344 | 0.841 | +0.025 | 8.0 |
| Multi-Frame Gated C2F (No Angle Fix) | 0.056 | 1.43 | 0.073 | 0.147 | -0.045 | 7.1 |
| Multi-Frame Gated C2F (+ Noisy ±2° Angle Fix) | 0.026 | 0.67 | 0.036 | 0.072 | +0.024 | 7.1 |
