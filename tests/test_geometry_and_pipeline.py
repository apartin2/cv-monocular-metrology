"""Unit tests for pinhole camera geometry, error propagation, frame gating PR, and sub-pixel metrology."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from cv_metrology.geometry import (
    GOLF_BALL_DIAMETER_IN,
    PinholeCamera,
    estimate_height_from_reference,
    expected_sigma_in,
)
from cv_metrology.pipeline import (
    MetrologyPipeline,
    NaiveSingleStageEstimator,
    PipelineConfig,
)
from cv_metrology.simulator import generate_clip


def test_pinhole_projection_recovers_exact_height_with_elevation() -> None:
    cam = PinholeCamera(focal_px=2400.0, distance_m=4.0, elevation_deg=22.0)
    true_h = 1.85
    d_px = cam.sphere_diameter_px(GOLF_BALL_DIAMETER_IN)
    e_px = cam.vertical_length_px(true_h)

    est_uncorr = estimate_height_from_reference(e_px, d_px, elevation_deg=0.0)
    est_corr = estimate_height_from_reference(e_px, d_px, elevation_deg=22.0)

    assert abs(est_uncorr.height_in - true_h * math.cos(math.radians(22.0))) < 1e-6
    assert abs(est_corr.height_in - true_h) < 1e-6


def test_uncertainty_decreases_monotonically_with_zoom() -> None:
    sigmas = [
        expected_sigma_in(exposed_px=d * 1.0, ref_diam_px=d, elevation_deg=10.0)
        for d in [12.0, 20.0, 32.0, 48.0, 64.0]
    ]
    assert all(a > b for a, b in zip(sigmas, sigmas[1:]))


def test_coarse_to_fine_subpixel_accuracy_under_realistic_noise() -> None:
    clip = generate_clip(
        true_tee_height_in=1.65,
        ball_diam_px=38.0,
        elevation_deg=14.0,
        grass_occlusion_in=0.0,
        n_frames=20,
        n_blur=0,
        n_occluded=0,
        jitter_px=0.5,
        realistic_mode=True,
        seed=7,
    )
    pipe = MetrologyPipeline(PipelineConfig(elevation_deg=14.0))
    res = pipe.measure_clip([f.image_bgr for f in clip.frames])

    assert res.accepted_frames >= 12
    assert res.height_in is not None
    err_in = abs(res.height_in - clip.true_tee_height_in)
    assert err_in < 0.12, f"Expected MAE < 0.12 in, got {err_in:.4f} in (pred={res.height_in:.4f})"


def test_quality_score_separates_clean_vs_hardened_degradations() -> None:
    clip = generate_clip(
        true_tee_height_in=1.80,
        ball_diam_px=34.0,
        elevation_deg=8.0,
        n_frames=40,
        n_blur=10,
        n_occluded=8,
        realistic_mode=True,
        seed=123,
    )
    pipe = MetrologyPipeline(PipelineConfig(elevation_deg=8.0))
    res = pipe.measure_clip([f.image_bgr for f in clip.frames])

    y_clean = np.asarray([1 if f.is_clean else 0 for f in clip.frames], dtype=np.int64)
    q_scores = np.asarray([m.quality_score for m in res.frame_results], dtype=np.float64)
    assert roc_auc_score(y_clean, q_scores) > 0.85
    assert average_precision_score(y_clean, q_scores) > 0.85
    assert res.height_in is not None
    assert abs(res.height_in - clip.true_tee_height_in) < 0.15


def test_naive_baseline_runs_and_pipeline_beats_it_on_elevated_mixed_clip() -> None:
    clip = generate_clip(
        true_tee_height_in=2.10,
        ball_diam_px=30.0,
        elevation_deg=24.0,
        n_frames=20,
        n_blur=4,
        n_occluded=3,
        realistic_mode=True,
        seed=99,
    )
    naive = NaiveSingleStageEstimator().measure_frame(clip.frames[0].image_bgr)
    pipe = MetrologyPipeline(PipelineConfig(elevation_deg=24.0)).measure_clip([f.image_bgr for f in clip.frames])

    assert naive.height_in is not None
    assert pipe.height_in is not None
    assert abs(pipe.height_in - clip.true_tee_height_in) < abs(naive.height_in - clip.true_tee_height_in)
