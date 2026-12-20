"""Offline unit tests for compact frame features, student distillation, and coarse-box refinement."""

from __future__ import annotations

import numpy as np

from cv_metrology.foundation import (
    DistilledFrameTriager,
    extract_compact_frame_features,
    measure_direct_from_box,
    measure_refined_from_noisy_box,
)
from cv_metrology.simulator import generate_clip
from cv_metrology.video import generate_broadcast_sequence


def test_compact_features_shape_and_finiteness() -> None:
    seq = generate_broadcast_sequence(seed=7)
    feat = extract_compact_frame_features(seq.frames_bgr[60])
    assert feat.shape == (44,)
    assert np.all(np.isfinite(feat))


def test_distilled_student_separates_three_broadcast_angles() -> None:
    train_imgs, train_y = [], []
    test_imgs, test_y = [], []

    for i in range(6):
        seq = generate_broadcast_sequence(seed=100 + i)
        target_imgs, target_y = (train_imgs, train_y) if i < 4 else (test_imgs, test_y)
        for idx in [4, 10, 16]:
            target_imgs.append(seq.frames_bgr[idx])
            target_y.append(0)  # wide_pre
        for idx in [60, 68, 76]:
            target_imgs.append(seq.frames_bgr[idx])
            target_y.append(1)  # tee_closeup
        for idx in [108, 112, 116]:
            target_imgs.append(seq.frames_bgr[idx])
            target_y.append(2)  # sky_tracer

    student = DistilledFrameTriager().fit_images(train_imgs, np.asarray(train_y))
    probs, lat_ms = student.predict_proba_and_latency(test_imgs)
    acc = float(np.mean(np.argmax(probs, axis=1) == np.asarray(test_y)))
    assert acc >= 0.90
    assert float(np.median(lat_ms)) < 10.0


def test_stage3_refinement_beats_noisy_direct_box_measurement() -> None:
    clip = generate_clip(
        true_tee_height_in=1.75,
        ball_diam_px=38.0,
        elevation_deg=12.0,
        n_frames=1,
        n_blur=0,
        n_occluded=0,
        realistic_mode=True,
        seed=55,
    )
    f = clip.frames[0]
    r = f.ball_diam_px / 2.0
    true_bbox = (f.ball_cx_px - r, f.ball_cy_px - r, f.ball_diam_px, f.ball_diam_px)
    # Perturb box by +6 px height / -4 px width (coarse VLM / patch-grid jitter)
    noisy_box = (
        int(round(true_bbox[0] + 2.0)),
        int(round(true_bbox[1] - 3.0)),
        int(round(true_bbox[2] - 4.0)),
        int(round(true_bbox[3] + 6.0)),
    )
    noisy_tee_y2 = f.true_turf_y_px - 3.0

    direct_h = measure_direct_from_box(noisy_box, noisy_tee_y2, elevation_deg=12.0)
    refined_h = measure_refined_from_noisy_box(f.image_bgr, noisy_box, elevation_deg=12.0)

    assert abs(refined_h - 1.75) < 0.08
    assert abs(refined_h - 1.75) < abs(direct_h - 1.75)
