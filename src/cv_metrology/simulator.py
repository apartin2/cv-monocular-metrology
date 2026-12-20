"""Physically grounded synthetic broadcast tee-box clip simulator with sub-pixel ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN, PinholeCamera


@dataclass
class SimulatedFrame:
    image_bgr: np.ndarray
    ball_cx_px: float
    ball_cy_px: float
    ball_diam_px: float
    ball_bottom_y_px: float
    true_turf_y_px: float
    visible_turf_y_px: float
    is_blurred: bool
    is_occluded: bool

    @property
    def is_clean(self) -> bool:
        return (not self.is_blurred) and (not self.is_occluded)


@dataclass
class SimulatedClip:
    frames: list[SimulatedFrame]
    true_tee_height_in: float
    ball_diam_px: float
    elevation_deg: float
    grass_occlusion_in: float
    width: int
    height: int


def _make_turf_background(
    width: int,
    height: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create natural low-contrast green turf background (out-of-focus tee-box look)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Soft vertical lighting gradient (darker near top, brighter near turf plane)
    grad = 0.72 + 0.34 * (yy / float(height))
    base_b = 44.0 * grad
    base_g = 112.0 * grad
    base_r = 56.0 * grad

    # Low-frequency turf patches + fine blurred blade grain
    coarse = rng.normal(0.0, 12.0, size=(height // 8 + 1, width // 8 + 1)).astype(np.float32)
    coarse_up = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0.0, 7.5, size=(height, width)).astype(np.float32)
    fine_v = cv2.GaussianBlur(fine, (3, 7), 0.9)

    img = np.stack(
        [
            base_b + 0.55 * coarse_up + 0.5 * fine_v,
            base_g + 1.00 * coarse_up + 1.0 * fine_v,
            base_r + 0.65 * coarse_up + 0.6 * fine_v,
        ],
        axis=-1,
    )
    return np.clip(img, 0, 255).astype(np.float32)


def _render_single_frame(
    bg_base: np.ndarray,
    ball_cx: float,
    ball_cy: float,
    ball_radius: float,
    exposed_px: float,
    grass_occ_px: float,
    noise_std: float,
    blur_kernel: int,
    add_occluder: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    height, width = bg_base.shape[:2]
    canvas = bg_base.copy()

    ball_bottom_y = ball_cy + ball_radius
    true_turf_y = ball_bottom_y + exposed_px
    visible_turf_y = true_turf_y - grass_occ_px

    # Slightly richer foreground turf below true turf contact line
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    fg_alpha = np.clip((yy - (visible_turf_y - 2.0)) / 5.0, 0.0, 1.0)[..., None]
    fg_tint = np.array([38.0, 102.0, 48.0], dtype=np.float32)
    canvas = canvas * (1.0 - 0.35 * fg_alpha) + fg_tint * (0.35 * fg_alpha)

    # 1. Soft contact shadow just below tee base (subtle, not black)
    sh_dx = (xx - ball_cx) / max(1.0, ball_radius * 1.15)
    sh_dy = (yy - (visible_turf_y + 2.0)) / max(1.0, ball_radius * 0.25)
    sh_mask = np.exp(-1.8 * (sh_dx**2 + sh_dy**2))
    canvas *= 1.0 - 0.16 * sh_mask[..., None]

    # 2. Wooden tee peg (sub-pixel SDF horizontal edges + vertical shading)
    tee_half_w = max(1.25, ball_radius * 0.17)
    tee_top = ball_bottom_y - 1.0
    tee_bot = true_turf_y
    x_alpha = np.clip(0.5 - (np.abs(xx - ball_cx) - tee_half_w), 0.0, 1.0)
    y_top_alpha = np.clip(yy - (tee_top - 0.5), 0.0, 1.0)
    y_bot_alpha = np.clip((tee_bot + 0.5) - yy, 0.0, 1.0)
    tee_alpha = x_alpha * y_top_alpha * y_bot_alpha

    # Cylinder shading across peg width (warm natural wood / amber BGR)
    u_tee = np.clip((xx - ball_cx) / max(1e-3, tee_half_w), -1.0, 1.0)
    cyl_shade = 0.78 + 0.28 * np.sqrt(np.clip(1.0 - u_tee**2, 0.0, 1.0))
    # Subtle flare right under ball cup
    cup_dist = np.clip((yy - (ball_bottom_y - 1.0)) / max(1.5, ball_radius * 0.25), 0.0, 1.0)
    cyl_shade *= 0.88 + 0.12 * cup_dist

    tee_bgr = np.stack(
        [
            92.0 * cyl_shade,
            162.0 * cyl_shade,
            218.0 * cyl_shade,
        ],
        axis=-1,
    )
    canvas = canvas * (1.0 - tee_alpha[..., None]) + tee_bgr * tee_alpha[..., None]

    # 3. Foreground grass blades occluding bottom of tee if grass_occ_px > 0
    if grass_occ_px > 0.2:
        occ_y_start = visible_turf_y
        # Wavy organic blade tips centered around visible_turf_y
        blade_wave = (
            0.85 * np.sin(xx * 0.85 + float(rng.uniform(0, 6.28)))
            + 0.45 * np.sin(xx * 1.9 + 1.1)
        )
        blade_top = occ_y_start + blade_wave
        blade_mask = np.clip((yy - (blade_top - 0.5)), 0.0, 1.0)
        # Only paint blades over tee corridor neighborhood so it reads naturally
        corridor = np.clip(1.0 - np.abs(xx - ball_cx) / max(4.0, ball_radius * 1.8), 0.0, 1.0)
        blade_alpha = blade_mask * (corridor > 0.0).astype(np.float32) * (yy <= true_turf_y + 2.0)
        blade_bgr = np.array([34.0, 108.0, 44.0], dtype=np.float32)
        canvas = canvas * (1.0 - blade_alpha[..., None]) + blade_bgr * blade_alpha[..., None]

    # 4. Golf ball (exact sub-pixel SDF sphere with realistic Lambertian shading)
    dist = np.sqrt((xx - ball_cx) ** 2 + (yy - ball_cy) ** 2)
    ball_alpha = np.clip(0.5 - (dist - ball_radius), 0.0, 1.0)

    nx = np.clip((xx - ball_cx) / max(1e-3, ball_radius), -1.0, 1.0)
    ny = np.clip((yy - ball_cy) / max(1e-3, ball_radius), -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))
    # Key light from upper-left front
    lx, ly, lz = -0.35, -0.45, 0.82
    lambert = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    # Keep limb bright enough (>178) so edges remain realistic white ball against green turf
    intensity = 186.0 + 66.0 * lambert
    # Subtle dimple modulation
    dimple = 3.0 * np.sin(xx * 1.45) * np.sin(yy * 1.45)
    ball_gray = np.clip(intensity + dimple, 175.0, 253.0)
    ball_bgr = np.stack([ball_gray * 0.99, ball_gray, ball_gray], axis=-1)
    canvas = canvas * (1.0 - ball_alpha[..., None]) + ball_bgr * ball_alpha[..., None]

    # 5. Optional clubhead/waggle dark occluder crossing the ball and tee
    if add_occluder:
        oc_x0 = ball_cx + float(rng.uniform(-ball_radius * 0.55, ball_radius * 0.25))
        oc_mask = (np.abs(xx - oc_x0) < ball_radius * 0.65) & (yy > ball_cy - ball_radius * 0.6) & (yy < true_turf_y + ball_radius * 0.8)
        canvas[oc_mask] = canvas[oc_mask] * 0.22 + np.array([28.0, 30.0, 34.0], dtype=np.float32) * 0.78

    # 6. Sensor noise
    if noise_std > 0:
        canvas += rng.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)

    img = np.clip(canvas, 0, 255).astype(np.uint8)

    # 7. Optional horizontal motion blur (swing / pan frames)
    if blur_kernel >= 3:
        k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)

    return img


def generate_clip(
    true_tee_height_in: float = 1.75,
    ball_diam_px: float = 34.0,
    elevation_deg: float = 12.0,
    grass_occlusion_in: float = 0.0,
    n_frames: int = 25,
    n_blur: int = 5,
    n_occluded: int = 3,
    jitter_px: float = 0.6,
    noise_std: float = 2.0,
    width: int = 640,
    height: int = 360,
    seed: int = 42,
) -> SimulatedClip:
    """Generate a synthetic broadcast tee-box clip with exact sub-pixel ground truth."""
    rng = np.random.default_rng(seed)
    # Build matching PinholeCamera at fixed nominal distance 10m
    distance_m = 10.0
    distance_in = (distance_m * 1000.0) / 25.4
    px_per_in = ball_diam_px / GOLF_BALL_DIAMETER_IN
    focal_px = px_per_in * distance_in
    cam = PinholeCamera(focal_px=focal_px, distance_m=distance_m, elevation_deg=elevation_deg)

    exposed_px = cam.vertical_length_px(true_tee_height_in)
    grass_occ_px = cam.vertical_length_px(max(0.0, grass_occlusion_in))
    ball_radius = ball_diam_px / 2.0

    # Ensure clean framing even for tall tees and large balls
    base_cx = width * 0.5 + float(rng.uniform(-28.0, 28.0))
    base_cy = height * 0.44 + float(rng.uniform(-12.0, 12.0))
    bg_base = _make_turf_background(width, height, rng)

    # Place bad frames inside the clip (leaving index 0 clean or mixed depending on shuffle;
    # keep bad frames distributed randomly so Naive frame-0 reflects real un-gated risk!)
    flags = (["blur"] * min(n_blur, n_frames)) + (["occ"] * min(n_occluded, max(0, n_frames - n_blur)))
    flags += ["clean"] * max(0, n_frames - len(flags))
    rng.shuffle(flags)

    frames: list[SimulatedFrame] = []
    for f_kind in flags:
        dx = float(rng.normal(0.0, jitter_px))
        dy = float(rng.normal(0.0, jitter_px))
        cx = base_cx + dx
        cy = base_cy + dy
        is_blur = f_kind == "blur"
        is_occ = f_kind == "occ"
        blur_k = int(rng.choice([9, 11, 13])) if is_blur else 0
        img = _render_single_frame(
            bg_base=bg_base,
            ball_cx=cx,
            ball_cy=cy,
            ball_radius=ball_radius,
            exposed_px=exposed_px,
            grass_occ_px=grass_occ_px,
            noise_std=noise_std,
            blur_kernel=blur_k,
            add_occluder=is_occ,
            rng=rng,
        )
        frames.append(
            SimulatedFrame(
                image_bgr=img,
                ball_cx_px=cx,
                ball_cy_px=cy,
                ball_diam_px=ball_diam_px,
                ball_bottom_y_px=cy + ball_radius,
                true_turf_y_px=cy + ball_radius + exposed_px,
                visible_turf_y_px=cy + ball_radius + exposed_px - grass_occ_px,
                is_blurred=is_blur,
                is_occluded=is_occ,
            )
        )

    return SimulatedClip(
        frames=frames,
        true_tee_height_in=true_tee_height_in,
        ball_diam_px=ball_diam_px,
        elevation_deg=elevation_deg,
        grass_occlusion_in=grass_occlusion_in,
        width=width,
        height=height,
    )
