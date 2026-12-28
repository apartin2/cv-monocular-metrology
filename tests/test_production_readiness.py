"""Offline unit tests for Steps 3-5: pose-guided ROI anchoring, TTA uncertainty/conformal/AURC, and camera tilt."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cv_metrology.broadcast_stills import (
    BroadcastKeypointUNet,
    make_offline_fullframe_fixture,
    render_counterfactual_on_real_turf,
    train_keypoint_unet,
)
from cv_metrology.camera_tilt import (
    correct_height_for_tilt,
    elevation_from_geometry,
    elevation_from_ground_ellipse,
    elevation_from_horizon,
    focal_length_px_from_exif,
    focal_length_px_from_hfov,
    simulate_tilted_pinhole_scene,
    tilt_sensitivity_table,
)
from cv_metrology.pose_anchor import (
    COCO_L_ANKLE,
    COCO_L_HIP,
    COCO_L_WRIST,
    COCO_NOSE,
    COCO_R_ANKLE,
    COCO_R_HIP,
    COCO_R_WRIST,
    GolferPose,
    estimate_takeaway_window,
    expected_ball_diam_from_golfer,
    find_ball_roi_from_pose,
    select_primary_golfer,
)
from cv_metrology.uncertainty import (
    BroadcastCoverageFunnel,
    UncertaintyPrediction,
    aggregate_shot_predictions,
    composite_uncertainty_score,
    compute_risk_coverage_curve,
    conformal_interval,
    coverage_at_risk_budget,
    evaluate_conformal_intervals,
    fit_split_conformal,
    predict_with_tta_uncertainty,
    risk_at_coverage,
)


def _make_synthetic_golfer_pose(
    ank_x: float = 155.0,
    ank_y: float = 315.0,
    height_px: float = 280.0,
    facing_right: bool = True,
) -> GolferPose:
    """Create synthetic COCO-17 keypoints for a golfer aligned with `make_offline_fullframe_fixture`."""
    kps = np.zeros((17, 2), dtype=np.float32)
    scores = np.ones(17, dtype=np.float32) * 0.95
    sign = 1.0 if facing_right else -1.0
    kps[COCO_L_ANKLE] = [ank_x - 14.0, ank_y]
    kps[COCO_R_ANKLE] = [ank_x + 14.0, ank_y]
    kps[COCO_L_HIP] = [ank_x - 10.0, ank_y - 0.48 * height_px]
    kps[COCO_R_HIP] = [ank_x + 10.0, ank_y - 0.48 * height_px]
    kps[COCO_L_WRIST] = [ank_x + sign * 35.0, ank_y - 0.38 * height_px]
    kps[COCO_R_WRIST] = [ank_x + sign * 42.0, ank_y - 0.38 * height_px]
    kps[COCO_NOSE] = [ank_x + sign * 18.0, ank_y - 0.88 * height_px]
    bbox = (ank_x - 50.0, ank_y - height_px, ank_x + 50.0, ank_y + 15.0)
    return GolferPose(bbox_xyxy=bbox, score=0.98, keypoints_xy=kps, keypoint_scores=scores)


def test_select_primary_golfer_filters_officials_and_low_scores() -> None:
    boxes = np.array(
        [
            [50, 50, 140, 260],    # distant official
            [400, 100, 620, 720],  # primary golfer (largest area * score)
            [10, 10, 400, 800],    # low-confidence false positive
        ],
        dtype=np.float32,
    )
    scores = np.array([0.96, 0.99, 0.30], dtype=np.float32)
    kps = np.zeros((3, 17, 2), dtype=np.float32)
    kp_scores = np.ones((3, 17), dtype=np.float32)
    selected = select_primary_golfer(boxes, scores, kps, kp_scores, min_score=0.65)
    assert selected is not None
    assert selected.bbox_xyxy == (400.0, 100.0, 620.0, 720.0)


def test_pose_guided_roi_anchoring_on_offline_fixture() -> None:
    scenes = make_offline_fullframe_fixture(seed=7)
    # In the 640x420 offline fixture, white shoe is at (150, 325), hat at (155, 85), ball at (410, 303)
    # Height ~ 370 px so expected ball diam ~ 9.25 px (fixture ball diam = 24 px -> H ~ 380 gives bounds [5, 16.6];
    # let's pick H=900? No, fixture is 420px tall with a 24px ball -> H=480 matches ~12px expected, max 21px).
    # Actually let's test scale prior directly and place a fixture-matched golfer pose:
    exp_d, min_d, max_d = expected_ball_diam_from_golfer(1600.0)
    assert 35.0 <= exp_d <= 45.0
    assert min_d < exp_d < max_d

    # Fixture ball is at (410, 303), diam=24px. Place ankles at (150, 305) with H=380 -> dx/H = 0.68!
    # Note: 24px ball on 420px canvas is slightly zoomed-in (0.063*H), so scale canvas or pass H=600
    # Wait: let's build a clean scaled scene where golfer height is realistic relative to ball (H=480, r=6px -> d=12px)
    rng = np.random.default_rng(11)
    img = np.zeros((600, 900, 3), dtype=np.uint8)
    img[:220] = (220, 165, 95)
    img[220:] = (48, 130, 64)
    img[220:] = np.clip(img[220:].astype(np.float32) + rng.normal(0, 6.0, img[220:].shape), 0, 255).astype(np.uint8)
    # White golf shoe distractor right at ankles (220, 515)
    import cv2

    cv2.ellipse(img, (220, 515), (36, 16), 0, 0, 360, (245, 245, 245), -1)
    # Unobstructed teed ball at (540, 505), diam=14px (matches 0.025 * 480 = 12px)
    unobs = img.copy()
    cv2.rectangle(unobs, (538, 512), (542, 526), (230, 232, 234), -1)
    cv2.circle(unobs, (540, 505), 7, (244, 246, 248), -1)

    # Clubhead-occluded copy
    occ = unobs.copy()
    cv2.ellipse(occ, (538, 518), (22, 13), -5, 0, 360, (30, 32, 35), -1)

    pose = _make_synthetic_golfer_pose(ank_x=220.0, ank_y=500.0, height_px=480.0, facing_right=True)

    r_open = find_ball_roi_from_pose(unobs, pose, roi_size=112)
    assert r_open.found_candidate is True
    assert math.hypot(r_open.roi_center_xy[0] - 540.0, r_open.roi_center_xy[1] - 510.0) < 20.0
    assert r_open.gate_decision.accepted is True

    r_occ = find_ball_roi_from_pose(occ, pose, roi_size=112)
    assert r_occ.gate_decision.accepted is False

    r_empty = find_ball_roi_from_pose(img, pose, roi_size=112)
    assert r_empty.gate_decision.accepted is False


def test_estimate_takeaway_window_detects_motion_onset() -> None:
    # 15 frames static address at (300, 400), then takeaway starts moving right/up at frame 15
    track = np.zeros((45, 2), dtype=np.float64)
    track[:15] = [300.0, 400.0]
    for t in range(15, 45):
        dt = t - 15
        track[t] = [300.0 - 4.0 * dt, 400.0 - 3.5 * dt]
    win = estimate_takeaway_window(track, fps=30.0, takeaway_disp_px=15.0, clear_delay_sec=0.20, window_duration_sec=0.30)
    assert win["address_frame"] == 0
    assert win["takeaway_onset_frame"] is not None and 17 <= win["takeaway_onset_frame"] <= 20
    assert win["window_start_frame"] == win["takeaway_onset_frame"] + 6
    assert win["window_len_frames"] >= 9


def test_tta_uncertainty_conformal_and_risk_coverage() -> None:
    # 1. TTA smoke test on tiny CPU UNet
    rng = np.random.default_rng(77)
    turf = np.full((120, 120, 3), (50, 128, 62), dtype=np.uint8)
    samples = [
        render_counterfactual_on_real_turf(turf, float(rng.uniform(0.6, 1.8)), 18.0, "white_painted", rng)
        for _ in range(10)
    ]
    model, _ = train_keypoint_unet(samples[:8], samples[8:], epochs=2, batch_size=4, base_ch=8, device="cpu", seed=77)
    pred = predict_with_tta_uncertainty(model, samples[8].patch_bgr)
    assert pred.sigma_in >= 0.0
    assert pred.heatmap_entropy > 0.0
    assert len(pred.tta_heights_in) == 8
    assert pred.mean_keypoints_xy.shape == (5, 2)

    # 2. Split conformal empirical coverage on exchangeable synthetic residuals
    n_cal, n_test = 200, 400
    sig_cal = rng.uniform(0.02, 0.10, size=n_cal)
    y_cal = rng.uniform(0.8, 1.8, size=n_cal)
    p_cal = y_cal + rng.normal(0.0, sig_cal)
    cal = fit_split_conformal(p_cal, y_cal, sig_cal, alpha=0.10)

    sig_te = rng.uniform(0.02, 0.10, size=n_test)
    y_te = rng.uniform(0.8, 1.8, size=n_test)
    p_te = y_te + rng.normal(0.0, sig_te)
    ev = evaluate_conformal_intervals(p_te, y_te, sig_te, cal)
    assert 0.84 <= ev["empirical_coverage"] <= 0.96
    lo, hi = conformal_interval(1.25, 0.04, cal)
    assert lo < 1.25 < hi

    # 3. Risk-coverage curve & AURC (correlated uncertainty must beat full-coverage risk)
    uncs = np.linspace(0.01, 0.20, 100)
    errs = uncs * 20.0 + rng.uniform(0.0, 0.2, size=100)  # mm
    rc = compute_risk_coverage_curve(errs, uncs)
    assert rc.aurc < rc.full_coverage_risk
    assert rc.oracle_aurc <= rc.aurc + 1e-9
    assert risk_at_coverage(rc, 0.35) < rc.full_coverage_risk
    cov_budget = coverage_at_risk_budget(rc, max_risk=2.54)
    assert 0.50 < cov_budget <= 1.0

    # 4. Shot-level aggregation + abstention + funnel
    good_frames = [
        UncertaintyPrediction(1.40 + 0.01 * i, 0.02, 0.4, 2.0, np.zeros((5, 2), dtype=np.float32), (1.40,))
        for i in range(6)
    ]
    # Add 2 noisy outlier frames that exceed max_sigma_in
    noisy_frames = [
        UncertaintyPrediction(2.50, 0.18, 3.0, 5.0, np.zeros((5, 2), dtype=np.float32), (2.50,)),
        UncertaintyPrediction(0.20, 0.22, 3.5, 5.2, np.zeros((5, 2), dtype=np.float32), (0.20,)),
    ]
    shot_ok = aggregate_shot_predictions(good_frames + noisy_frames, max_sigma_in=0.05, min_accepted_frames=3)
    assert shot_ok.accepted is True
    assert shot_ok.n_accepted_frames == 6
    assert abs(shot_ok.height_in - 1.425) < 0.03

    shot_abstain = aggregate_shot_predictions(noisy_frames, max_sigma_in=0.05, min_accepted_frames=3)
    assert shot_abstain.accepted is False
    assert shot_abstain.height_in is None

    # Composite uncertainty catches confident-zero collapse (tiny sigma_in but diffuse high-entropy heatmap)
    collapsed = UncertaintyPrediction(0.0, 0.002, 1.8, 6.2, np.zeros((5, 2), dtype=np.float32), (0.0,))
    clean_pred = UncertaintyPrediction(1.42, 0.015, 0.3, 2.3, np.zeros((5, 2), dtype=np.float32), (1.42,))
    assert composite_uncertainty_score(collapsed, entropy_ref=2.5) > composite_uncertainty_score(clean_pred, entropy_ref=2.5)
    shot_collapsed = aggregate_shot_predictions([collapsed] * 5, max_sigma_in=1.0, max_composite_score=0.06, entropy_ref=2.5)
    assert shot_collapsed.accepted is False

    funnel = BroadcastCoverageFunnel(0.70, 0.65, 0.70, 0.90)
    assert abs(funnel.end_to_end_coverage - (0.70 * 0.65 * 0.70 * 0.90)) < 1e-9


def test_camera_tilt_estimators_and_sensitivity() -> None:
    for true_theta in (5.0, 12.5, 20.0, 28.0):
        scene = simulate_tilted_pinhole_scene(
            true_height_in=1.50,
            true_elevation_deg=true_theta,
            focal_length_px=4200.0,
            horizontal_distance_m=18.0,
        )
        t_geom = elevation_from_geometry(scene["camera_height_m"], scene["horizontal_distance_m"])
        t_ell = elevation_from_ground_ellipse(scene["major_axis_px"], scene["minor_axis_px"])
        t_hor = elevation_from_horizon(
            scene["y_target_px"],
            scene["y_horizon_px"],
            scene["focal_length_px"],
            principal_y_px=scene["principal_y_px"],
        )
        assert abs(t_geom - true_theta) < 1e-6
        assert abs(t_ell - true_theta) < 1e-6
        assert abs(t_hor - true_theta) < 1e-6

        recovered_h = correct_height_for_tilt(scene["apparent_height_in"], t_hor)
        assert abs(recovered_h - 1.50) < 1e-6

    # EXIF and HFOV focal length sanity
    assert abs(focal_length_px_from_exif(72.0, 3840) - 7680.0) < 1e-6
    assert abs(focal_length_px_from_hfov(90.0, 1920) - 960.0) < 1e-6

    # Sensitivity table exactness at 5, 10, 15, 20, 30 deg
    rows = {r.elevation_deg: r for r in tilt_sensitivity_table((5.0, 10.0, 15.0, 20.0, 30.0), ref_height_in=1.5, sigma_theta_deg=3.0)}
    assert pytest.approx(rows[5.0].uncorrected_rel_bias_pct, abs=0.05) == 0.38
    assert pytest.approx(rows[10.0].uncorrected_rel_bias_pct, abs=0.05) == 1.52
    assert pytest.approx(rows[15.0].uncorrected_rel_bias_pct, abs=0.05) == 3.41
    assert pytest.approx(rows[20.0].uncorrected_rel_bias_pct, abs=0.05) == 6.03
    assert pytest.approx(rows[30.0].uncorrected_rel_bias_pct, abs=0.05) == 13.40
