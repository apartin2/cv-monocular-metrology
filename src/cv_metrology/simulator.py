"""Physically grounded synthetic broadcast tee-box clip simulator with realistic degradations."""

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
    degradation_kind: str = "clean"

    @property
    def is_clean(self) -> bool:
        return self.degradation_kind == "clean"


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
    """Create natural textured green turf background (out-of-focus tee-box look)."""
    yy, _ = np.mgrid[0:height, 0:width].astype(np.float32)
    grad = 0.70 + 0.36 * (yy / float(height))
    base_b = 44.0 * grad
    base_g = 112.0 * grad
    base_r = 56.0 * grad

    coarse = rng.normal(0.0, 14.0, size=(height // 8 + 1, width // 8 + 1)).astype(np.float32)
    coarse_up = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0.0, 9.0, size=(height, width)).astype(np.float32)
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


def _apply_jpeg_roundtrip(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return img_bgr
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else img_bgr


def _render_single_frame(
    bg_base: np.ndarray,
    ball_cx: float,
    ball_cy: float,
    ball_radius: float,
    exposed_px: float,
    grass_occ_px: float,
    noise_std: float,
    degradation_kind: str,
    realistic_mode: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    height, width = bg_base.shape[:2]
    canvas = bg_base.copy()

    ball_bottom_y = ball_cy + ball_radius
    true_turf_y = ball_bottom_y + exposed_px
    visible_turf_y = true_turf_y - grass_occ_px

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Slight foreground turf tint below contact line
    fg_alpha = np.clip((yy - (visible_turf_y - 2.0)) / 5.0, 0.0, 1.0)[..., None]
    fg_tint = np.array([38.0, 102.0, 48.0], dtype=np.float32)
    canvas = canvas * (1.0 - 0.35 * fg_alpha) + fg_tint * (0.35 * fg_alpha)

    # Optional white background distractors (tee markers / specular spots away from target)
    if realistic_mode and float(rng.random()) < 0.40:
        n_dist = int(rng.integers(1, 3))
        for _ in range(n_dist):
            side = -1.0 if float(rng.random()) < 0.5 else 1.0
            dx_d = float(rng.uniform(ball_radius * 3.8, width * 0.38)) * side
            dy_d = float(rng.uniform(-height * 0.25, height * 0.25))
            dcx = float(np.clip(ball_cx + dx_d, 18.0, width - 18.0))
            dcy = float(np.clip(ball_cy + dy_d, 18.0, height - 18.0))
            dr = float(rng.uniform(max(3.0, ball_radius * 0.22), ball_radius * 0.52))
            d_mask = np.clip(0.5 - (np.sqrt((xx - dcx) ** 2 + (yy - dcy) ** 2) - dr), 0.0, 1.0)
            canvas = canvas * (1.0 - d_mask[..., None]) + np.array([225.0, 228.0, 230.0], dtype=np.float32) * d_mask[..., None]

    # 1. Soft contact shadow just below tee base
    sh_dx = (xx - ball_cx) / max(1.0, ball_radius * 1.15)
    sh_dy = (yy - (visible_turf_y + 2.0)) / max(1.0, ball_radius * 0.25)
    sh_mask = np.exp(-1.8 * (sh_dx**2 + sh_dy**2))
    canvas *= 1.0 - (0.22 if realistic_mode else 0.16) * sh_mask[..., None]

    # 2. Wooden tee peg (sub-pixel SDF horizontal edges + cylinder shading)
    tee_half_w = max(1.25, ball_radius * 0.17)
    tee_top = ball_bottom_y - 1.0
    tee_bot = true_turf_y
    x_alpha = np.clip(0.5 - (np.abs(xx - ball_cx) - tee_half_w), 0.0, 1.0)
    y_top_alpha = np.clip(yy - (tee_top - 0.5), 0.0, 1.0)
    y_bot_alpha = np.clip((tee_bot + 0.5) - yy, 0.0, 1.0)
    tee_alpha = x_alpha * y_top_alpha * y_bot_alpha

    u_tee = np.clip((xx - ball_cx) / max(1e-3, tee_half_w), -1.0, 1.0)
    cyl_shade = 0.78 + 0.28 * np.sqrt(np.clip(1.0 - u_tee**2, 0.0, 1.0))
    cup_dist = np.clip((yy - (ball_bottom_y - 1.0)) / max(1.5, ball_radius * 0.25), 0.0, 1.0)
    cyl_shade *= 0.85 + 0.15 * cup_dist
    if realistic_mode:
        # Realistic variation in natural wood / cream / light-tan tee hue
        hue_shift = float(rng.uniform(-14.0, 14.0))
        tee_bgr = np.stack(
            [
                np.clip((92.0 + hue_shift * 0.5) * cyl_shade, 40.0, 255.0),
                np.clip((162.0 + hue_shift * 0.3) * cyl_shade, 60.0, 255.0),
                np.clip((218.0 + hue_shift * 0.2) * cyl_shade, 80.0, 255.0),
            ],
            axis=-1,
        )
    else:
        tee_bgr = np.stack([92.0 * cyl_shade, 162.0 * cyl_shade, 218.0 * cyl_shade], axis=-1)
    canvas = canvas * (1.0 - tee_alpha[..., None]) + tee_bgr * tee_alpha[..., None]

    # 3. Foreground grass blades occluding bottom of tee if grass_occ_px > 0
    if grass_occ_px > 0.2:
        occ_y_start = visible_turf_y
        blade_wave = (
            0.85 * np.sin(xx * 0.85 + float(rng.uniform(0, 6.28)))
            + 0.45 * np.sin(xx * 1.9 + 1.1)
        )
        blade_top = occ_y_start + blade_wave
        blade_mask = np.clip((yy - (blade_top - 0.5)), 0.0, 1.0)
        corridor = np.clip(1.0 - np.abs(xx - ball_cx) / max(4.0, ball_radius * 1.8), 0.0, 1.0)
        blade_alpha = blade_mask * (corridor > 0.0).astype(np.float32) * (yy <= true_turf_y + 2.0)
        blade_bgr = np.array([34.0, 108.0, 44.0], dtype=np.float32)
        canvas = canvas * (1.0 - blade_alpha[..., None]) + blade_bgr * blade_alpha[..., None]

    # 4. Golf ball (exact sub-pixel SDF sphere with realistic variable sun/shadow shading)
    dist = np.sqrt((xx - ball_cx) ** 2 + (yy - ball_cy) ** 2)
    ball_alpha = np.clip(0.5 - (dist - ball_radius), 0.0, 1.0)

    nx = np.clip((xx - ball_cx) / max(1e-3, ball_radius), -1.0, 1.0)
    ny = np.clip((yy - ball_cy) / max(1e-3, ball_radius), -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))

    if realistic_mode:
        lx = float(rng.uniform(-0.55, 0.55))
        ly = float(rng.uniform(-0.65, -0.20))
        lz = float(np.sqrt(max(0.1, 1.0 - lx**2 - ly**2)))
        lambert = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        # Mild-to-strong lower-hemisphere darkening simulating harsh overhead midday shadow
        limb_dark = 160.0 + float(rng.uniform(-12.0, 26.0))
        cast_dark = np.clip(ny * 0.45, 0.0, 1.0) * float(rng.uniform(0.0, 32.0))
        intensity = limb_dark + 82.0 * lambert - cast_dark
    else:
        lambert = np.clip(nx * (-0.35) + ny * (-0.45) + nz * 0.82, 0.0, 1.0)
        intensity = 186.0 + 66.0 * lambert

    dimple = 3.0 * np.sin(xx * 1.45) * np.sin(yy * 1.45)
    ball_gray = np.clip(intensity + dimple, 148.0, 253.0)
    ball_bgr = np.stack([ball_gray * 0.99, ball_gray, ball_gray], axis=-1)
    canvas = canvas * (1.0 - ball_alpha[..., None]) + ball_bgr * ball_alpha[..., None]

    # 5. Occlusion subtypes (heavy ball, grazing ball rim, or tee-shaft-only occlusion)
    if degradation_kind == "heavy_occ":
        oc_x0 = ball_cx + float(rng.uniform(-ball_radius * 0.45, ball_radius * 0.30))
        oc_mask = (
            (np.abs(xx - oc_x0) < ball_radius * 0.60)
            & (yy > ball_cy - ball_radius * 0.55)
            & (yy < true_turf_y + ball_radius * 0.8)
        )
        canvas[oc_mask] = canvas[oc_mask] * 0.20 + np.array([28.0, 30.0, 34.0], dtype=np.float32) * 0.80
    elif degradation_kind == "grazing_occ":
        # Clubhead or shadow edge clipping 15–28% of the side rim of the ball
        side = -1.0 if float(rng.random()) < 0.5 else 1.0
        oc_x0 = ball_cx + side * ball_radius * float(rng.uniform(0.58, 0.84))
        oc_w = ball_radius * float(rng.uniform(0.28, 0.44))
        oc_mask = (
            (np.abs(xx - oc_x0) < oc_w)
            & (yy > ball_cy - ball_radius * 0.85)
            & (yy < true_turf_y + ball_radius * 0.6)
        )
        canvas[oc_mask] = canvas[oc_mask] * 0.25 + np.array([32.0, 36.0, 38.0], dtype=np.float32) * 0.75
    elif degradation_kind == "tee_occ":
        # Ball stays completely round/clean while clubhead/blade blocks the tee shaft beneath it
        oc_y0 = ball_bottom_y + exposed_px * float(rng.uniform(0.28, 0.62))
        oc_h = max(3.5, exposed_px * float(rng.uniform(0.30, 0.58)))
        oc_x_half = max(6.0, ball_radius * 0.95)
        oc_mask = (
            (np.abs(xx - ball_cx) < oc_x_half)
            & (np.abs(yy - oc_y0) < oc_h)
        )
        canvas[oc_mask] = canvas[oc_mask] * 0.24 + np.array([34.0, 38.0, 42.0], dtype=np.float32) * 0.76

    # 6. Sensor noise
    if noise_std > 0:
        canvas += rng.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)

    img = np.clip(canvas, 0, 255).astype(np.uint8)

    # 7. Realistic overlapping blur & optical softening
    if degradation_kind == "mild_blur":
        k = int(rng.choice([3, 5]))
        if float(rng.random()) < 0.5:
            # Mild directional shake
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            img = cv2.filter2D(img, -1, kernel)
        else:
            # Slight defocus / lens breathing
            img = cv2.GaussianBlur(img, (k, k), float(rng.uniform(0.95, 1.55)))
    elif degradation_kind == "heavy_blur":
        k = int(rng.choice([7, 9, 11]))
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    elif realistic_mode:
        # Clean broadcast frames still carry variable optical softening!
        sigma = float(rng.uniform(0.35, 0.95))
        img = cv2.GaussianBlur(img, (3, 3), sigma)

    # 8. Broadcast JPEG compression round-trip
    if realistic_mode:
        q = int(rng.integers(58, 90))
        img = _apply_jpeg_roundtrip(img, quality=q)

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
    noise_std: float = 2.8,
    width: int = 640,
    height: int = 360,
    realistic_mode: bool = True,
    seed: int = 42,
) -> SimulatedClip:
    """Generate a synthetic broadcast tee-box clip with exact sub-pixel ground truth."""
    rng = np.random.default_rng(seed)
    distance_m = 10.0
    distance_in = (distance_m * 1000.0) / 25.4
    px_per_in = ball_diam_px / GOLF_BALL_DIAMETER_IN
    focal_px = px_per_in * distance_in
    cam = PinholeCamera(focal_px=focal_px, distance_m=distance_m, elevation_deg=elevation_deg)

    exposed_px = cam.vertical_length_px(true_tee_height_in)
    grass_occ_px = cam.vertical_length_px(max(0.0, grass_occlusion_in))
    ball_radius = ball_diam_px / 2.0

    base_cx = width * 0.5 + float(rng.uniform(-28.0, 28.0))
    base_cy = height * 0.44 + float(rng.uniform(-12.0, 12.0))
    bg_base = _make_turf_background(width, height, rng)

    # Assign realistic overlapping degradation subtypes
    kinds: list[str] = []
    for _ in range(min(n_blur, n_frames)):
        if realistic_mode and float(rng.random()) < 0.48:
            kinds.append("mild_blur")
        else:
            kinds.append("heavy_blur")
    for _ in range(min(n_occluded, max(0, n_frames - n_blur))):
        if realistic_mode:
            kinds.append(str(rng.choice(["heavy_occ", "grazing_occ", "tee_occ"], p=[0.30, 0.35, 0.35])))
        else:
            kinds.append("heavy_occ")
    kinds.extend(["clean"] * max(0, n_frames - len(kinds)))
    rng.shuffle(kinds)

    frames: list[SimulatedFrame] = []
    for kind in kinds:
        dx = float(rng.normal(0.0, jitter_px))
        dy = float(rng.normal(0.0, jitter_px))
        cx = base_cx + dx
        cy = base_cy + dy
        img = _render_single_frame(
            bg_base=bg_base,
            ball_cx=cx,
            ball_cy=cy,
            ball_radius=ball_radius,
            exposed_px=exposed_px,
            grass_occ_px=grass_occ_px,
            noise_std=noise_std,
            degradation_kind=kind,
            realistic_mode=realistic_mode,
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
                is_blurred=kind in {"mild_blur", "heavy_blur"},
                is_occluded=kind in {"heavy_occ", "grazing_occ", "tee_occ"},
                degradation_kind=kind,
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
