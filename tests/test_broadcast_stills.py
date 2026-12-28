"""Offline unit tests for Part 5 broadcast golfer stills, phase gate, Jacobian distortions, and keypoint U-Net."""

from __future__ import annotations

import numpy as np
import torch

from cv_metrology.broadcast_stills import (
    REAL_GOLFER_STILLS_MANIFEST,
    BroadcastKeypointUNet,
    apply_metrology_safe_broadcast_distortion,
    apply_naive_non_isotropic_augmentation,
    evaluate_address_phase_gate,
    keypoints_to_height_in,
    make_offline_fullframe_fixture,
    predict_patch_height_unet,
    render_counterfactual_on_real_turf,
    train_keypoint_unet,
)
from cv_metrology.pipeline import _find_ball_candidate


def test_real_stills_manifest_integrity() -> None:
    assert len(REAL_GOLFER_STILLS_MANIFEST) == 8
    measurable = [r for r in REAL_GOLFER_STILLS_MANIFEST if r.tee_measurable]
    assert len(measurable) == 2
    heights = [r.true_height_in for r in measurable]
    assert heights[0] is not None and 1.50 < heights[0] < 1.80  # still_06 ~1.660 in castle step tee
    assert heights[1] is not None and 0.95 < heights[1] < 1.15  # Mike Weir ~1.050 in white TOUR tee


def test_kinematic_phase_gate_vs_fullframe_distractors() -> None:
    scenes = make_offline_fullframe_fixture(seed=7)
    roi_xy = (410, 315)

    # Full-frame naive HSV gets distracted by bright white golf shoe / hat away from address zone
    bbox, _ = _find_ball_candidate(scenes["unobstructed"], min_diam_px=8.0)
    assert bbox is not None
    det_cx = bbox[0] + bbox[2] * 0.5
    assert abs(det_cx - roi_xy[0]) > 120.0  # locked onto white shoe/hat distractor

    # Kinematic address ROI + phase gate distinguishes all 3 swing states cleanly
    d_open = evaluate_address_phase_gate(scenes["unobstructed"], roi_xy, roi_size=120, min_ball_diam_px=10.0)
    assert d_open.accepted is True
    assert d_open.predicted_phase == "unobstructed_teed_ball"

    d_occ = evaluate_address_phase_gate(scenes["occluded"], roi_xy, roi_size=120, min_ball_diam_px=10.0)
    assert d_occ.accepted is False
    assert d_occ.predicted_phase == "clubhead_occluded"

    d_emp = evaluate_address_phase_gate(scenes["empty"], roi_xy, roi_size=120, min_ball_diam_px=10.0)
    assert d_emp.accepted is False
    assert d_emp.predicted_phase == "empty_or_post_impact"


def test_metrology_safe_vs_naive_non_isotropic_label_fidelity() -> None:
    rng = np.random.default_rng(123)
    turf = np.full((160, 160, 3), (48, 128, 62), dtype=np.uint8)
    base = render_counterfactual_on_real_turf(
        turf, true_height_in=1.45, ball_radius_px=18.0, tee_style="white_painted", rng=rng
    )
    assert abs(keypoints_to_height_in(base.keypoints_xy) - 1.45) < 0.02

    # Metrology-safe warp updates true_height_in to match exact post-warp geometry
    safe_errs = []
    naive_errs = []
    for _ in range(25):
        s = apply_metrology_safe_broadcast_distortion(base, target_tier="1080p", rng=rng)
        safe_errs.append(abs(keypoints_to_height_in(s.keypoints_xy) - s.true_height_in))
        n = apply_naive_non_isotropic_augmentation(base, rng=rng)
        # In naive non-isotropic stretch, true stretched pixels diverge from isotropic-assumed keypoints
        naive_errs.append(abs(n.keypoints_xy[4, 1] - base.keypoints_xy[4, 1]))
    assert max(safe_errs) < 1e-4
    assert float(np.mean(naive_errs)) > 0.5


def test_broadcast_keypoint_unet_smoke_cpu() -> None:
    rng = np.random.default_rng(99)
    turf = np.full((120, 120, 3), (50, 126, 60), dtype=np.uint8)
    samples = [
        render_counterfactual_on_real_turf(
            turf,
            true_height_in=float(rng.uniform(0.7, 1.7)),
            ball_radius_px=16.0,
            tee_style="two_tone_step",
            rng=rng,
        )
        for _ in range(16)
    ]
    model, info = train_keypoint_unet(
        samples[:12], samples[12:], epochs=2, batch_size=6, base_ch=8, device="cpu", seed=99
    )
    assert info["params"] > 1000
    h_pred, kps = predict_patch_height_unet(model, samples[0].patch_bgr)
    assert kps.shape == (5, 2)
    assert 0.0 <= h_pred < 5.0
    # Verify spatial probabilities sum to 1 per keypoint
    with torch.no_grad():
        _, probs = model(torch.zeros((2, 3, 112, 112)))
    sums = probs.sum(dim=(-2, -1))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)
