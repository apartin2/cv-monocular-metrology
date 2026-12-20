"""Pinhole camera projection, known-reference scale calibration, and uncertainty propagation."""

from __future__ import annotations

from dataclasses import dataclass
import math

GOLF_BALL_DIAMETER_IN: float = 1.680
GOLF_BALL_DIAMETER_MM: float = 42.672


@dataclass(frozen=True)
class PinholeCamera:
    """Simplified uncalibrated-zoom pinhole model viewing a vertical tee at elevation angle theta."""

    focal_px: float
    distance_m: float
    elevation_deg: float = 0.0

    @property
    def pixels_per_inch(self) -> float:
        """Scale factor (px/in) in the fronto-parallel plane at the target depth."""
        distance_in = (self.distance_m * 1000.0) / 25.4
        return self.focal_px / distance_in

    @property
    def cos_elevation(self) -> float:
        return math.cos(math.radians(self.elevation_deg))

    def sphere_diameter_px(self, diameter_in: float = GOLF_BALL_DIAMETER_IN) -> float:
        """To first order, a sphere projects isotropically regardless of elevation tilt."""
        return diameter_in * self.pixels_per_inch

    def vertical_length_px(self, height_in: float) -> float:
        """A vertical peg foreshortens by cos(theta) when viewed from elevation angle theta."""
        return height_in * self.pixels_per_inch * self.cos_elevation


@dataclass(frozen=True)
class HeightEstimate:
    """Physical height estimate with analytical first-order uncertainty interval."""

    height_in: float
    height_mm: float
    scale_in_per_px: float
    sigma_in: float
    ci_95_lo_in: float
    ci_95_hi_in: float


def expected_sigma_in(
    exposed_px: float,
    ref_diam_px: float,
    ref_diam_in: float = GOLF_BALL_DIAMETER_IN,
    elevation_deg: float = 0.0,
    sigma_exposed_px: float = 0.50,
    sigma_ref_px: float = 0.50,
) -> float:
    """
    Propagate pixel localization jitter through h = D * (e / d) / cos(theta).

    Returns 1-sigma uncertainty in inches.
    """
    if ref_diam_px <= 0.0:
        raise ValueError("ref_diam_px must be strictly positive.")
    cos_t = math.cos(math.radians(elevation_deg))
    if cos_t <= 1e-6:
        raise ValueError("elevation_deg must be < 90 degrees.")

    term_e = (sigma_exposed_px / ref_diam_px) ** 2
    term_d = (max(0.0, exposed_px) * sigma_ref_px / (ref_diam_px**2)) ** 2
    return (ref_diam_in / cos_t) * math.sqrt(term_e + term_d)


def estimate_height_from_reference(
    exposed_px: float,
    ref_diam_px: float,
    ref_diam_in: float = GOLF_BALL_DIAMETER_IN,
    elevation_deg: float = 0.0,
    sigma_exposed_px: float = 0.35,
    sigma_ref_px: float = 0.30,
) -> HeightEstimate:
    """Convert pixel measurements to physical height using a co-planar reference sphere."""
    if ref_diam_px <= 0.0:
        raise ValueError("ref_diam_px must be strictly positive.")
    cos_t = math.cos(math.radians(elevation_deg))
    if cos_t <= 1e-6:
        raise ValueError("elevation_deg must be < 90 degrees.")

    scale = ref_diam_in / ref_diam_px
    height_in = max(0.0, exposed_px) * scale / cos_t
    height_mm = height_in * 25.4
    sigma = expected_sigma_in(
        exposed_px=exposed_px,
        ref_diam_px=ref_diam_px,
        ref_diam_in=ref_diam_in,
        elevation_deg=elevation_deg,
        sigma_exposed_px=sigma_exposed_px,
        sigma_ref_px=sigma_ref_px,
    )
    return HeightEstimate(
        height_in=height_in,
        height_mm=height_mm,
        scale_in_per_px=scale,
        sigma_in=sigma,
        ci_95_lo_in=max(0.0, height_in - 1.96 * sigma),
        ci_95_hi_in=height_in + 1.96 * sigma,
    )
