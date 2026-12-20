# Foundation Vision & Distillation Benchmark Summary (Part 4)

- **CLIP pseudo-label pool:** 78/120 frames kept (65.0%), purity = 1.000
- **Distillation speedup (CLIP p50 / Student p50):** 30× faster on CPU

| Model | Accuracy | Macro-F1 | 10-Bin ECE | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 Zero-Shot (Raw τ=0.05) | 1.000 | 1.000 | 0.440 | 44.42 | 54.62 |
| CLIP ViT-B/32 Zero-Shot (Temp-Scaled) | 1.000 | 1.000 | 0.022 | 44.42 | 54.62 |
| Distilled Student (CLIP Pseudo-Labels) | 1.000 | 1.000 | 0.002 | 1.46 | 2.16 |
| Supervised Student (True Labels) | 1.000 | 1.000 | 0.001 | 1.38 | 2.01 |
