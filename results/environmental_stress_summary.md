# Environmental Stress Test Summary (Time of Day, Fog/Smog, Rain/Wind & Grass Occlusion)

- Runtime: `180.69s` on `NVIDIA GeForce GTX 1660 Ti` (`weather_unet_params = 125,654`)

## 1080p Out-of-Scene MAE by Environmental Slice (`N = 80` unseen turf patches each)

| Slice | Daylight-Trained UNet MAE (mm) | Weather-Hardened UNet MAE (mm) |
|---|---:|---:|
| Daylight Clean | 0.67 | 1.03 |
| Golden Hour (`3200K`) + Cast Shadows | 17.85 | 1.75 |
| Backlit Silhouette | 28.77 | 1.33 |
| Morning Fog (Koschmieder `t=0.38-0.55` + H.264) | 3.79 | 1.44 |

- **Persistent Grass Occlusion Gate (`vis_tee_base`):** ROC-AUC = `0.9741` (`85.0%` occluded rejected, `93.8%` clean kept; mixed MAE `1.82 -> 1.33 mm`).
- **Rain Streaks (35% frames) + Wind Sway (`+/-4 px`):** Phase-correlation ROI stabilization (`0.41 px` residual) + 12-frame MAD median cuts MAE from `1.83 mm` -> `1.4 mm`.
