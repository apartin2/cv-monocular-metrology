"""Step 5: Camera elevation / tilt estimation and foreshortening sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN


@dataclass(frozen=True)
class TiltSensitivityRow:
    """Foreshortening bias and calibration-error sensitivity at a given camera elevation angle."""

    elevation_deg: float
    cos_theta: float
    uncorrected_rel_bias_pct: float
    uncorrected_error_in: float
    uncorrected_error_mm: float
    residual_err_per_sigma_in: float
    residual_err_per_sigma_mm: float
    sigma_theta_deg: float


def elevation_from_geometry(camera_height_m: float, horizontal_distance_m: float) -> float:
    """
    Compute camera elevation (depression) angle in degrees from surveyed camera height and distance.

    This is the production gold standard for tournament broadcast towers where tower height `h`
    and tee-box horizontal distance `d` are known from course/broadcast setup surveys:
        theta = atan2(h, d)
    """
    if horizontal_distance_m <= 0.0:
        raise ValueError("horizontal_distance_m must be strictly positive.")
    return math.degrees(math.atan2(camera_height_m, horizontal_distance_m))


def elevation_from_ground_ellipse(major_axis_px: float, minor_axis_px: float) -> float:
    """
    Estimate camera elevation angle in degrees from a circular marker on the horizontal ground plane.

    Under weak perspective, a horizontal circle of diameter D projects to an ellipse with
    major axis `a` and minor axis `b = a * sin(theta)`, giving:
        theta = asin(minor / major)
    """
    if major_axis_px <= 0.0 or minor_axis_px < 0.0:
        raise ValueError("Axis lengths must be positive (minor >= 0, major > 0).")
    if minor_axis_px > major_axis_px * 1.0001:
        raise ValueError("minor_axis_px cannot exceed major_axis_px.")
    ratio = min(1.0, max(0.0, minor_axis_px / major_axis_px))
    return math.degrees(math.asin(ratio))


def focal_length_px_from_exif(focal_length_35mm: float, image_width_px: int) -> float:
    """Convert 35mm-equivalent focal length (standard EXIF tag) into pixel focal length."""
    if focal_length_35mm <= 0.0 or image_width_px <= 0:
        raise ValueError("focal_length_35mm and image_width_px must be strictly positive.")
    return (focal_length_35mm / 36.0) * float(image_width_px)


def focal_length_px_from_hfov(hfov_deg: float, image_width_px: int) -> float:
    """Convert horizontal field of view (degrees) and image width into pixel focal length."""
    if not (0.0 < hfov_deg < 180.0) or image_width_px <= 0:
        raise ValueError("hfov_deg must be in (0, 180) and image_width_px must be positive.")
    return (float(image_width_px) * 0.5) / math.tan(math.radians(hfov_deg * 0.5))


def elevation_from_horizon(
    y_target_px: float,
    y_horizon_px: float,
    focal_length_px: float,
    principal_y_px: Optional[float] = None,
) -> float:
    """
    Estimate camera depression/elevation angle (degrees) to a ground target from the horizon row.

    Image row `y` increases downward. When `principal_y_px` (`cy`, typically `H / 2`) is supplied,
    uses exact pinhole ray angles:
        pitch_alpha = atan((cy - y_horizon) / f)
        ray_beta    = atan((y_target - cy) / f)
        theta       = pitch_alpha + ray_beta
    When `principal_y_px` is omitted, uses the telephoto small-angle approximation:
        theta ~= atan((y_target - y_horizon) / f)

    Note: On golf courses, distant tree lines or hills sit *above* the true geometric horizon,
    which biases `y_horizon_px` upward and overestimates `theta` unless a flat horizon/waterline
    is visible.
    """
    if focal_length_px <= 0.0:
        raise ValueError("focal_length_px must be strictly positive.")
    if principal_y_px is not None:
        alpha = math.atan((principal_y_px - y_horizon_px) / focal_length_px)
        beta = math.atan((y_target_px - principal_y_px) / focal_length_px)
        return math.degrees(alpha + beta)
    return math.degrees(math.atan((y_target_px - y_horizon_px) / focal_length_px))


def correct_height_for_tilt(apparent_height_in: float, elevation_deg: float) -> float:
    """De-foreshorten a vertical tee height measured under an assumed 0-degree camera."""
    cos_t = math.cos(math.radians(elevation_deg))
    if cos_t <= 1e-6:
        raise ValueError("elevation_deg must be strictly less than 90 degrees.")
    return float(max(0.0, apparent_height_in) / cos_t)


def tilt_sensitivity_table(
    angles_deg: Sequence[float] = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0),
    ref_height_in: float = 1.50,
    sigma_theta_deg: float = 3.0,
) -> list[TiltSensitivityRow]:
    """
    Quantify (1) systematic underestimation when assuming 0 deg camera tilt (`1 - cos(theta)`)
    and (2) residual error after correction if the tilt estimate has error `sigma_theta_deg`:
        |dh| ~= h * tan(theta) * radians(sigma_theta_deg)
    """
    rows: list[TiltSensitivityRow] = []
    sigma_rad = math.radians(sigma_theta_deg)
    for deg in angles_deg:
        rad = math.radians(deg)
        cos_t = math.cos(rad)
        rel_bias = 1.0 - cos_t
        uncorr_in = -ref_height_in * rel_bias
        resid_in = ref_height_in * abs(math.tan(rad)) * sigma_rad
        rows.append(
            TiltSensitivityRow(
                elevation_deg=float(deg),
                cos_theta=round(cos_t, 5),
                uncorrected_rel_bias_pct=round(rel_bias * 100.0, 2),
                uncorrected_error_in=round(uncorr_in, 4),
                uncorrected_error_mm=round(uncorr_in * 25.4, 2),
                residual_err_per_sigma_in=round(resid_in, 4),
                residual_err_per_sigma_mm=round(resid_in * 25.4, 2),
                sigma_theta_deg=float(sigma_theta_deg),
            )
        )
    return rows


def simulate_tilted_pinhole_scene(
    true_height_in: float,
    true_elevation_deg: float,
    focal_length_px: float = 4000.0,
    horizontal_distance_m: float = 15.0,
    image_height_px: int = 2160,
    camera_pitch_deg: Optional[float] = None,
    ground_circle_diam_m: float = 0.50,
) -> dict[str, float]:
    """
    Generate exact synthetic pinhole observables for a vertical tee at known camera elevation.

    Used to validate all three elevation estimators (geometry, ground ellipse, horizon row)
    and exact de-foreshortening back to `true_height_in`.
    """
    theta_rad = math.radians(true_elevation_deg)
    cam_height_m = horizontal_distance_m * math.tan(theta_rad)
    slant_dist_m = math.hypot(horizontal_distance_m, cam_height_m)
    slant_dist_in = (slant_dist_m * 1000.0) / 25.4
    px_per_in = focal_length_px / slant_dist_in

    # Camera pitch (optical axis depression below horizontal); defaults to aiming slightly above tee
    pitch_deg = true_elevation_deg - 2.0 if camera_pitch_deg is None else camera_pitch_deg
    pitch_rad = math.radians(pitch_deg)
    cy = float(image_height_px) * 0.5

    # Exact horizon row and target row in image coordinates (y increases downward)
    y_horizon_px = cy - focal_length_px * math.tan(pitch_rad)
    y_target_px = cy + focal_length_px * math.tan(theta_rad - pitch_rad)

    # Sphere projects isotropically to first order; vertical tee foreshortens by cos(theta)
    ball_diam_px = GOLF_BALL_DIAMETER_IN * px_per_in
    exposed_px = true_height_in * px_per_in * math.cos(theta_rad)
    apparent_height_in = (exposed_px / ball_diam_px) * GOLF_BALL_DIAMETER_IN

    # Horizontal ground circle projects to ellipse with minor/major = sin(theta)
    major_px = (ground_circle_diam_m / slant_dist_m) * focal_length_px
    minor_px = major_px * math.sin(theta_rad)

    return {
        "true_height_in": float(true_height_in),
        "true_elevation_deg": float(true_elevation_deg),
        "camera_height_m": float(cam_height_m),
        "horizontal_distance_m": float(horizontal_distance_m),
        "focal_length_px": float(focal_length_px),
        "principal_y_px": float(cy),
        "y_horizon_px": float(y_horizon_px),
        "y_target_px": float(y_target_px),
        "major_axis_px": float(major_px),
        "minor_axis_px": float(minor_px),
        "ball_diam_px": float(ball_diam_px),
        "exposed_px": float(exposed_px),
        "apparent_height_in": float(apparent_height_in),
    }
