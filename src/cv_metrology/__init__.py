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
from cv_metrology.broadcast_stills import (
    REAL_GOLFER_STILLS_MANIFEST,
    BroadcastKeypointUNet,
    GolferStillRecord,
    PhaseGateDecision,
    TeedBallPatchSample,
    apply_metrology_safe_broadcast_distortion,
    apply_naive_non_isotropic_augmentation,
    evaluate_address_phase_gate,
    extract_kinematic_address_roi,
    keypoints_to_height_in,
    render_counterfactual_on_real_turf,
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
    "REAL_GOLFER_STILLS_MANIFEST",
    "GolferStillRecord",
    "PhaseGateDecision",
    "TeedBallPatchSample",
    "BroadcastKeypointUNet",
    "extract_kinematic_address_roi",
    "evaluate_address_phase_gate",
    "render_counterfactual_on_real_turf",
    "apply_metrology_safe_broadcast_distortion",
    "apply_naive_non_isotropic_augmentation",
    "keypoints_to_height_in",
]
