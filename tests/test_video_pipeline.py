"""Unit tests for broadcast scene-cut detection, Kalman tracking, optical flow, and end-to-end video metrology."""

from __future__ import annotations

from cv_metrology.pipeline import PipelineConfig
from cv_metrology.video import (
    KalmanBallTracker,
    VideoMetrologyConfig,
    VideoMetrologyProcessor,
    detect_scene_cuts,
    generate_broadcast_sequence,
)


def test_detect_scene_cuts_recovers_both_hard_cuts() -> None:
    seq = generate_broadcast_sequence(true_tee_height_in=1.70, target_ball_diam_px=34.0, seed=11)
    cuts, _ = detect_scene_cuts(seq.frames_bgr, threshold=0.42)
    assert len(cuts) == 2, f"Expected 2 cuts, got {cuts}"
    assert abs(cuts[0] - 22) <= 1
    assert abs(cuts[1] - 104) <= 1


def test_kalman_tracker_rejects_distractor_jump() -> None:
    tracker = KalmanBallTracker(max_jump_px=18.0)
    for step in range(5):
        ok, _, _ = tracker.step((240.0 + step * 0.2, 120.0, 34.0))
        assert ok

    # Sudden 45-px white-glove distractor jump must be rejected
    ok_jump, _, state = tracker.step((285.0, 95.0, 26.0))
    assert ok_jump is False
    assert state is not None
    assert abs(state[0] - 241.0) < 5.0


def test_video_processor_isolates_address_window_and_measures_accurately() -> None:
    seq = generate_broadcast_sequence(
        true_tee_height_in=1.80,
        target_ball_diam_px=36.0,
        elevation_deg=12.0,
        seed=23,
    )
    cfg = VideoMetrologyConfig(pipeline_config=PipelineConfig(elevation_deg=12.0))
    proc = VideoMetrologyProcessor(cfg)
    res = proc.process_sequence(seq.frames_bgr)

    assert res.height_in is not None
    assert res.selected_frames >= 12
    assert abs(res.height_in - seq.true_tee_height_in) < 0.10

    # Precision over selected frames vs. true clean address frames
    tp = sum(1 for m, sel in zip(seq.meta, res.selected_mask) if sel and m.is_address_clean)
    n_sel = sum(res.selected_mask)
    precision = tp / max(1, n_sel)
    assert precision >= 0.80, f"Expected address-window precision >= 0.80, got {precision:.3f}"
