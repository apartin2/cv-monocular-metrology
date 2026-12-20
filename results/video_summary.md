# Broadcast Video Metrology Benchmark Summary (Part 3)

- **Sequences:** 30 uncut clips × 120 frames = 3,600 frames
- **Scene-cut detection (±1 frame):** P = 1.000, R = 1.000, F1 = 1.000
- **Pre-impact address selection:** P = 0.888, R = 0.973, F1 = 0.929

| Strategy | Valid Clips | MAE (in) | MAE (mm) | RMSE (in) | P95 Err (in) | p50 ms/frame |
|---|---:|---:|---:|---:|---:|---:|
| Untrimmed Random Frame (C2F Ungated) | 23/30 | 0.726 | 18.45 | 1.125 | 2.227 | 7.5 |
| Frame-Gate Only (No Cuts / Flow / Tracker) | 30/30 | 0.021 | 0.53 | 0.026 | 0.049 | 7.2 |
| Full Video Pipeline (Cuts + Kalman + Flow + Gate) | 30/30 | 0.019 | 0.49 | 0.024 | 0.047 | 8.7 |
