"""Coarse-to-fine monocular metrology using known-reference pinhole calibration."""

from cv_metrology.geometry import (
    GOLF_BALL_DIAMETER_IN,
    GOLF_BALL_DIAMETER_MM,
    HeightEstimate,
    PinholeCamera,
    estimate_height_from_reference,
    expected_sigma_in,
)
from cv_metrology.pipeline import (
    ClipMetrologyResult,
    FrameMeasurement,
    MetrologyPipeline,
    NaiveSingleStageEstimator,
    PipelineConfig,
)

__all__ = [
    "GOLF_BALL_DIAMETER_IN",
    "GOLF_BALL_DIAMETER_MM",
    "HeightEstimate",
    "PinholeCamera",
    "estimate_height_from_reference",
    "expected_sigma_in",
    "FrameMeasurement",
    "ClipMetrologyResult",
    "PipelineConfig",
    "MetrologyPipeline",
    "NaiveSingleStageEstimator",
]
