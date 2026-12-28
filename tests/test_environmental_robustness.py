"""Offline unit tests for environmental robustness: weather/lighting distortions, vis_tee_base head, lighting-invariant ROI, and wind stabilization."""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch

from cv_metrology.broadcast_stills import (
    BroadcastKeypointUNet,
    apply_environmental_effects,
    apply_metrology_safe_broadcast_distortion,
    render_counterfactual_on_real_turf,
    train_keypoint_unet,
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
    find_ball_roi_from_pose,
    find_ball_roi_lighting_invariant,
)
from cv_metrology.uncertainty import (
    UncertaintyPrediction,
    aggregate_shot_predictions,
    predict_with_tta_uncertainty,
    stabilize_roi_centers_phase_corr,
)


def _make_pose(ank_x: float = 220.0, ank_y: float = 500.0, height_px: float = 480.0) -> GolferPose:
    kps = np.zeros((17, 2), dtype=np.float32)
    sc = np.ones(17, dtype=np.float32) * 0.95
    kps[COCO_L_ANKLE] = [ank_x - 14.0, ank_y]
    kps[COCO_R_ANKLE] = [ank_x + 14.0, ank_y]
    kps[COCO_L_HIP] = [ank_x - 10.0, ank_y - 0.48 * height_px]
    kps[COCO_R_HIP] = [ank_x + 10.0, ank_y - 0.48 * height_px]
    kps[COCO_L_WRIST] = [ank_x + 35.0, ank_y - 0.38 * height_px]
    kps[COCO_R_WRIST] = [ank_x + 42.0, ank_y - 0.38 * height_px]
    kps[COCO_NOSE] = [ank_x + 18.0, ank_y - 0.88 * height_px]
    return GolferPose(
        bbox_xyxy=(ank_x - 50.0, ank_y - height_px, ank_x + 50.0, ank_y + 15.0),
        score=0.98,
        keypoints_xy=kps,
        keypoint_scores=sc,
    )


def test_environmental_effects_preserve_shape_and_flag_grass_occlusion() -> None:
    rng = np.random.default_rng(19)
    turf = np.full((140, 140, 3), (48, 128, 62), dtype=np.uint8)
    base = render_counterfactual_on_real_turf(turf, 1.35, 18.0, "white_painted", rng)

    # Golden hour reduces blue relative to red
    warm, vis_w = apply_environmental_effects(base.patch_bgr, base.keypoints_xy, rng, color_temp_k=3200.0)
    assert warm.shape == base.patch_bgr.shape and vis_w is True
    assert float(warm[:, :, 2].mean()) > float(warm[:, :, 0].mean())

    # Fog veil lowers image contrast (std) while moving mean toward gray-white airlight
    fog, vis_f = apply_environmental_effects(base.patch_bgr, base.keypoints_xy, rng, fog_transmission=0.40)
    assert vis_f is True
    assert float(fog.std()) < float(base.patch_bgr.std())

    # Grass occlusion sets tee_base_visible=False
    occ, vis_o = apply_environmental_effects(base.patch_bgr, base.keypoints_xy, rng, occlude_tee_base=True)
    assert occ.shape == base.patch_bgr.shape
    assert vis_o is False

    # Metrology-safe env_aug propagates visibility cleanly
    dist = apply_metrology_safe_broadcast_distortion(base, target_tier="1080p", rng=rng, env_aug=True, grass_occlude_prob=1.0)
    assert dist.tee_base_visible is False


def test_visibility_head_and_occluded_shot_abstention() -> None:
    rng = np.random.default_rng(55)
    turf = np.full((120, 120, 3), (50, 126, 60), dtype=np.uint8)
    samples = []
    for i in range(16):
        b = render_counterfactual_on_real_turf(turf, float(rng.uniform(0.7, 1.7)), 17.0, "white_painted", rng)
        samples.append(
            apply_metrology_safe_broadcast_distortion(
                b, target_tier="1080p", rng=rng, env_aug=True, grass_occlude_prob=(1.0 if i % 2 == 1 else 0.0)
            )
        )
    model, info = train_keypoint_unet(
        samples[:12], samples[12:], epochs=2, batch_size=6, base_ch=8, device="cpu", seed=55, supervise_visibility=True
    )
    assert info["visibility_supervised"] is True
    coords, probs, vis_logit = model.forward_with_visibility(torch.zeros((2, 3, 112, 112)))
    assert coords.shape == (2, 5, 2)
    assert vis_logit.shape == (2,)

    u = predict_with_tta_uncertainty(model, samples[0].patch_bgr)
    assert 0.0 <= u.tee_base_visibility <= 1.0

    # Shot aggregator abstains when tee_base_visibility falls below threshold
    occ_preds = [
        UncertaintyPrediction(1.10, 0.01, 0.3, 2.2, np.zeros((5, 2), dtype=np.float32), (1.10,), tee_base_visibility=0.15)
        for _ in range(6)
    ]
    res = aggregate_shot_predictions(occ_preds, max_sigma_in=0.10, min_accepted_frames=3, min_tee_base_visibility=0.50)
    assert res.accepted is False
    assert res.abstain_reason is not None and "tee_base_occluded" in res.abstain_reason


def test_lighting_invariant_roi_handles_backlit_and_golden_hour() -> None:
    rng = np.random.default_rng(21)
    img = np.zeros((600, 900, 3), dtype=np.uint8)
    img[:220] = (210, 160, 100)
    img[220:] = (52, 138, 70)
    img[220:] = np.clip(img[220:].astype(np.float32) + rng.normal(0, 5.0, img[220:].shape), 0, 255).astype(np.uint8)
    # White golf shoe distractor at ankles (220, 515)
    cv2.ellipse(img, (220, 515), (36, 16), 0, 0, 360, (240, 240, 240), -1)

    # Dark backlit silhouette ball at (540, 505), diam=14 px (daylight BGR B>=100 rule misses dark backlit ball!)
    backlit_scene = img.copy()
    cv2.circle(backlit_scene, (540, 505), 7, (38, 42, 46), -1)
    pose = _make_pose(ank_x=220.0, ank_y=500.0, height_px=480.0)

    r_heur = find_ball_roi_from_pose(backlit_scene, pose, roi_size=112, lighting_invariant=False)
    r_inv = find_ball_roi_lighting_invariant(backlit_scene, pose, roi_size=112)
    assert r_heur.found_candidate is False
    assert r_inv.found_candidate is True
    assert math.hypot(r_inv.roi_center_xy[0] - 540.0, r_inv.roi_center_xy[1] - 510.0) < 18.0


def test_phase_corr_wind_sway_stabilization_recovers_subpixel_drift() -> None:
    rng = np.random.default_rng(101)
    # Textured turf canvas with a bright ball at center (120, 120)
    base = rng.integers(40, 140, size=(240, 240, 3), dtype=np.uint8)
    cv2.circle(base, (120, 120), 10, (245, 245, 245), -1)

    shifts = [(0.0, 0.0), (3.5, -2.0), (-4.0, 2.5), (2.0, 3.0)]
    frames = []
    for dx, dy in shifts:
        mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        frames.append(cv2.warpAffine(base, mat, (240, 240), borderMode=cv2.BORDER_REFLECT_101))

    est = stabilize_roi_centers_phase_corr(frames, (120.0, 120.0), search_window_px=128)
    assert len(est) == len(shifts)
    for (dx, dy), (ex, ey) in zip(shifts, est):
        assert math.hypot(ex - (120.0 + dx), ey - (120.0 + dy)) < 1.0
