# Part 5 — Real Full-Body Golfer Stills & Broadcast Distortion Multiplier Summary

- Runtime: `165.52s` on `NVIDIA GeForce GTX 1660 Ti` (`BroadcastKeypointUNet`: `125,109` params)
- Full-frame 1080p Naive HSV valid ball locks: `0/2` vs. Kinematic ROI + Phase Gate: `8/8` (`160`-frame F1 = `0.9189`)

## Out-of-Scene Resolution & Augmentation Ablation (`N = 360` unseen Torrey Pines / Course patches)

| Method | 4K MAE (mm) | 1080p MAE (mm) | 720p MAE (mm) | 1080p Wood (mm) | 1080p Painted/White (mm) |
|---|---:|---:|---:|---:|---:|
| Classical OpenCV C2F (R-G) | 14.73 | 19.6 | 22.73 | 9.52 | 22.11 |
| UNet Small Seed Only (1x, N=48) | 2.58 | 5.39 | 9.3 | 3.78 | 5.8 |
| UNet Naive Aspect-Stretch Aug (40x) | 8.13 | 12.41 | 19.18 | 11.75 | 12.57 |
| **UNet Metrology-Safe Broadcast Aug (40x)** | **0.98** | **1.11** | **1.86** | **0.82** | **1.18** |
