"""Step 3: Automated pose-guided golfer ROI anchoring and video takeaway-window estimation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional

import cv2
import numpy as np

from cv_metrology.broadcast_stills import PhaseGateDecision, evaluate_address_phase_gate

# Standard COCO-17 keypoint indices used by torchvision Keypoint R-CNN
COCO_NOSE = 0
COCO_L_SHOULDER = 5
COCO_R_SHOULDER = 6
COCO_L_WRIST = 9
COCO_R_WRIST = 10
COCO_L_HIP = 11
COCO_R_HIP = 12
COCO_L_ANKLE = 15
COCO_R_ANKLE = 16

_CACHED_POSE_MODEL = None
_CACHED_POSE_DEVICE = None


@dataclass(frozen=True)
class GolferPose:
    """Detected primary golfer bounding box and COCO-17 2D keypoints in full-image coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    keypoints_xy: np.ndarray  # (17, 2) float32
    keypoint_scores: np.ndarray  # (17,) float32

    @property
    def bbox_height(self) -> float:
        return max(1.0, float(self.bbox_xyxy[3] - self.bbox_xyxy[1]))

    @property
    def bbox_width(self) -> float:
        return max(1.0, float(self.bbox_xyxy[2] - self.bbox_xyxy[0]))


@dataclass(frozen=True)
class PoseROIResult:
    """Output of pose-guided ball/address ROI anchoring and subsequent phase gating."""

    found_candidate: bool
    roi_center_xy: tuple[float, float]
    search_band_xyxy: tuple[int, int, int, int]
    expected_ball_diam_px: float
    candidate_diam_px: float
    candidate_inscribed_ratio: float
    gate_decision: PhaseGateDecision
    golfer_pose: GolferPose


def select_primary_golfer(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    min_score: float = 0.65,
) -> Optional[GolferPose]:
    """
    Choose the primary golfer from multi-person detections (e.g., filtering out tournament
    officials, caddies, or gallery spectators) by maximizing `bbox_area * detection_score`.
    """
    if len(scores) == 0:
        return None
    best_idx = -1
    best_metric = -1.0
    for i in range(len(scores)):
        sc = float(scores[i])
        if sc < min_score:
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        metric = area * sc
        if metric > best_metric:
            best_metric = metric
            best_idx = i
    if best_idx < 0:
        return None
    b = boxes_xyxy[best_idx]
    return GolferPose(
        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
        score=float(scores[best_idx]),
        keypoints_xy=np.asarray(keypoints_xy[best_idx], dtype=np.float32),
        keypoint_scores=np.asarray(keypoint_scores[best_idx], dtype=np.float32),
    )


def expected_ball_diam_from_golfer(bbox_height_px: float) -> tuple[float, float, float]:
    """
    Estimate expected golf ball pixel diameter from the golfer's standing/address box height.

    A 1.680-in (4.27 cm) ball next to a ~170 cm golfer spans ~0.025 * H pixels at the same depth.
    Returns `(expected_diam_px, min_diam_px, max_diam_px)` with conservative bounds for posture crouch.
    """
    h = max(10.0, float(bbox_height_px))
    exp_d = 0.025 * h
    return (exp_d, max(6.0, 0.50 * exp_d), max(12.0, 1.75 * exp_d))


def _estimate_facing_sign(pose: GolferPose) -> float:
    """Return +1.0 if golfer faces image-right, -1.0 if facing image-left."""
    kps = pose.keypoints_xy
    hips_x = 0.5 * (float(kps[COCO_L_HIP, 0]) + float(kps[COCO_R_HIP, 0]))
    wrists_x = 0.5 * (float(kps[COCO_L_WRIST, 0]) + float(kps[COCO_R_WRIST, 0]))
    nose_x = float(kps[COCO_NOSE, 0])
    # Combine wrist reach and head orientation relative to hips
    delta = 0.65 * (wrists_x - hips_x) + 0.35 * (nose_x - hips_x)
    return 1.0 if delta >= 0.0 else -1.0


def pose_to_ground_search_region(
    pose: GolferPose,
    image_shape: tuple[int, int],
) -> tuple[tuple[int, int, int, int], list[tuple[int, int, int, int]], tuple[float, float]]:
    """
    Derive the ground-plane turf search band, shoe/foot exclusion zones, and fallback kinematic
    address target directly from the golfer's ankle keypoints and bounding box height `H`.

    Returns:
        - `search_band_xyxy`: `(x0, y0, x1, y1)` pixel box spanning the ground plane beside the stance
        - `shoe_exclusions_xyxy`: list of `(x0, y0, x1, y1)` boxes around detected feet/shoes
        - `fallback_center_xy`: `(cx, cy)` kinematic prior if no white ball blob is visible (e.g. post-impact)
    """
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    H = pose.bbox_height
    kps = pose.keypoints_xy
    kp_sc = pose.keypoint_scores

    l_ank = kps[COCO_L_ANKLE]
    r_ank = kps[COCO_R_ANKLE]
    # Fall back to bbox bottom if ankle keypoints are missing
    if float(kp_sc[COCO_L_ANKLE]) < 0.1 and float(kp_sc[COCO_R_ANKLE]) < 0.1:
        ank_mid_x = 0.5 * (pose.bbox_xyxy[0] + pose.bbox_xyxy[2])
        ground_y = pose.bbox_xyxy[3] - 0.04 * H
        ankle_pts = [(ank_mid_x, ground_y)]
    else:
        ank_mid_x = 0.5 * (float(l_ank[0]) + float(r_ank[0]))
        ground_y = max(float(l_ank[1]), float(r_ank[1]))
        ankle_pts = [(float(l_ank[0]), float(l_ank[1])), (float(r_ank[0]), float(r_ank[1]))]

    x0 = max(0, int(round(ank_mid_x - 1.15 * H)))
    x1 = min(img_w, int(round(ank_mid_x + 1.15 * H)))
    y0 = max(0, int(round(ground_y - 0.10 * H)))
    y1 = min(img_h, int(round(ground_y + 0.18 * H)))

    # Exclude bright white golf shoes around both ankles and the golfer's lower torso/legs
    shoe_exclusions: list[tuple[int, int, int, int]] = []
    for ax, ay in ankle_pts:
        sx0 = max(0, int(round(ax - 0.16 * H)))
        sx1 = min(img_w, int(round(ax + 0.16 * H)))
        sy0 = max(0, int(round(ay - 0.08 * H)))
        sy1 = min(img_h, int(round(ay + 0.14 * H)))
        shoe_exclusions.append((sx0, sy0, sx1, sy1))
    # Also exclude the golfer's standing stance span between the ankles (legs/shoes/socks)
    bx0 = max(0, int(round(min(p[0] for p in ankle_pts) - 0.12 * H)))
    bx1 = min(img_w, int(round(max(p[0] for p in ankle_pts) + 0.12 * H)))
    shoe_exclusions.append((bx0, y0, bx1, y1))

    facing = _estimate_facing_sign(pose)
    fallback_cx = float(np.clip(ank_mid_x + facing * 0.68 * H, 0.0, img_w - 1.0))
    fallback_cy = float(np.clip(ground_y + 0.04 * H, 0.0, img_h - 1.0))
    return (x0, y0, x1, y1), shoe_exclusions, (fallback_cx, fallback_cy)


def find_ball_roi_from_pose(
    full_bgr: np.ndarray,
    pose: GolferPose,
    roi_size: Optional[int] = None,
    lighting_invariant: bool = False,
    patch_scorer: Optional[Callable[[np.ndarray], float]] = None,
) -> PoseROIResult:
    """
    Locate the teed-ball address ROI automatically inside the pose-derived ground search band
    (no hand-placed ROI coordinates) and run the clubhead/post-impact phase gate on it.

    When `lighting_invariant=True`, replaces fixed daylight BGR thresholds (`lum >= 112`, `B >= 100`)
    with CLAHE local-contrast normalization + scale-matched signed Difference-of-Gaussians (`|DoG|`)
    so the candidate proposer works under golden hour (3200K), dark backlit silhouettes, wet turf,
    and telephoto morning fog. An optional learned `patch_scorer(crop_bgr) -> score` can further
    rank the top candidate proposals.
    """
    if lighting_invariant:
        return find_ball_roi_lighting_invariant(
            full_bgr=full_bgr,
            pose=pose,
            roi_size=roi_size,
            patch_scorer=patch_scorer,
        )
    img_h, img_w = full_bgr.shape[:2]
    H = pose.bbox_height
    exp_d, min_d, max_d = expected_ball_diam_from_golfer(H)
    if roi_size is None:
        roi_size = max(96, int(round(exp_d * 4.0)))

    band_xyxy, shoe_exclusions, fallback_xy = pose_to_ground_search_region(pose, (img_h, img_w))
    x0, y0, x1, y1 = band_xyxy
    band = full_bgr[y0:y1, x0:x1]
    bh, bw = band.shape[:2]

    best_center_full: Optional[tuple[float, float]] = None
    best_score = -1.0
    best_diam = 0.0
    best_inscribed_ratio = 0.0

    if bh >= 16 and bw >= 16:
        b_ch = band[:, :, 0].astype(np.float32)
        g_ch = band[:, :, 1].astype(np.float32)
        r_ch = band[:, :, 2].astype(np.float32)
        lum = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch
        excess_g = g_ch - 0.5 * (r_ch + b_ch)

        white_mask = ((lum >= 118.0) & (excess_g <= 9.5) & (b_ch >= 105.0)).astype(np.uint8) * 255
        # Mask out shoe/leg exclusion zones in band-local coordinates
        for ex0, ey0, ex1, ey1 in shoe_exclusions:
            lx0 = max(0, ex0 - x0)
            ly0 = max(0, ey0 - y0)
            lx1 = min(bw, ex1 - x0)
            ly1 = min(bh, ey1 - y0)
            if lx1 > lx0 and ly1 > ly0:
                white_mask[ly0:ly1, lx0:lx1] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

        ank_mid_x = 0.5 * (float(pose.keypoints_xy[COCO_L_ANKLE, 0]) + float(pose.keypoints_xy[COCO_R_ANKLE, 0]))
        ground_y = max(float(pose.keypoints_xy[COCO_L_ANKLE, 1]), float(pose.keypoints_xy[COCO_R_ANKLE, 1]))

        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < math.pi * (min_d * 0.25) ** 2:
                continue
            cx_box, cy_box, cw, ch = cv2.boundingRect(cnt)
            # Reject massive objects (tee markers, signs, cart paths) and thin vertical poles
            if cw > max_d * 1.45 or ch > max_d * 2.8 or cw < min_d * 0.55:
                continue
            # Reject band-border-touching blobs
            if cx_box <= 1 or cy_box <= 1 or (cx_box + cw) >= bw - 1 or (cy_box + ch) >= bh - 1:
                continue

            sub_mask = np.zeros((ch + 4, cw + 4), dtype=np.uint8)
            shifted = cnt - np.array([[[cx_box - 2, cy_box - 2]]], dtype=cnt.dtype)
            cv2.drawContours(sub_mask, [shifted], -1, 255, -1)
            dist_map = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
            _, max_r, _, max_loc = cv2.minMaxLoc(dist_map)
            inscribed_diam = 2.0 * float(max_r)
            if inscribed_diam < min_d * 0.45 or inscribed_diam > max_d * 1.15:
                continue

            inscribed_ratio = float(np.clip(inscribed_diam / max(1.0, float(cw)), 0.0, 1.15))
            if inscribed_ratio < 0.38:
                continue

            # Candidate coordinates in full image
            cand_x = float(x0 + cx_box - 2 + max_loc[0])
            cand_y = float(y0 + cy_box - 2 + max_loc[1])

            # Score by scale match to expected ball diameter + kinematic stance distance prior
            scale_err = abs(math.log(max(1.0, inscribed_diam) / max(1.0, exp_d)))
            scale_w = math.exp(-0.5 * (scale_err / 0.45) ** 2)

            dx_h = abs(cand_x - ank_mid_x) / H
            dy_h = (cand_y - ground_y) / H
            # Golfers address the ball ~0.45H-0.90H laterally from ankles and ~+0.04H below ankle joint
            dx_w = math.exp(-0.5 * ((dx_h - 0.68) / 0.30) ** 2)
            dy_w = math.exp(-0.5 * ((dy_h - 0.04) / 0.07) ** 2)

            # Brightness check on the top crown of the candidate (real white balls have high peak luminance)
            peak_lum = float(
                np.percentile(
                    lum[max(0, cy_box) : min(bh, cy_box + ch), max(0, cx_box) : min(bw, cx_box + cw)],
                    90,
                )
            )
            lum_w = float(np.clip((peak_lum - 140.0) / 100.0, 0.15, 1.15))

            score = scale_w * dx_w * dy_w * max(0.3, inscribed_ratio) * lum_w
            if score > best_score:
                best_score = score
                best_center_full = (cand_x, cand_y)
                best_diam = inscribed_diam
                best_inscribed_ratio = inscribed_ratio

    found = best_center_full is not None
    roi_center = best_center_full if found else fallback_xy
    # Shift ROI center slightly downward (~0.55 * ball_diam) so both ball and exposed tee shaft sit inside
    gate_center = (roi_center[0], min(float(img_h - 1), roi_center[1] + 0.45 * exp_d))

    gate = evaluate_address_phase_gate(
        full_bgr,
        gate_center,
        roi_size=roi_size,
        min_ball_diam_px=max(8.0, min_d),
        max_ball_diam_px=max(32.0, max_d),
    )
    return PoseROIResult(
        found_candidate=found,
        roi_center_xy=(round(float(gate_center[0]), 1), round(float(gate_center[1]), 1)),
        search_band_xyxy=band_xyxy,
        expected_ball_diam_px=round(exp_d, 2),
        candidate_diam_px=round(best_diam, 2),
        candidate_inscribed_ratio=round(best_inscribed_ratio, 4),
        gate_decision=gate,
        golfer_pose=pose,
    )


def find_ball_roi_lighting_invariant(
    full_bgr: np.ndarray,
    pose: GolferPose,
    roi_size: Optional[int] = None,
    patch_scorer: Optional[Callable[[np.ndarray], float]] = None,
    top_k_proposals: int = 8,
) -> PoseROIResult:
    """
    Lighting- and weather-invariant ball ROI proposer inside the pose-derived ground band.

    Uses CLAHE luminance normalization + multi-scale `|DoG|` matched to `expected_ball_diam_from_golfer(H)`:
    - Positive DoG fires on bright balls under daylight, warm 3200K golden hour, or hazy fog.
    - Negative DoG fires on dark backlit silhouette balls against sunlit grass.
    An optional learned `patch_scorer(crop_bgr) -> float` (probability in `[0, 1]`) reranks the
    top proposals without relying on hardcoded white-balance thresholds.
    """
    img_h, img_w = full_bgr.shape[:2]
    H = pose.bbox_height
    exp_d, min_d, max_d = expected_ball_diam_from_golfer(H)
    if roi_size is None:
        roi_size = max(96, int(round(exp_d * 4.0)))

    band_xyxy, shoe_exclusions, fallback_xy = pose_to_ground_search_region(pose, (img_h, img_w))
    x0, y0, x1, y1 = band_xyxy
    band = full_bgr[y0:y1, x0:x1]
    bh, bw = band.shape[:2]

    best_center_full: Optional[tuple[float, float]] = None
    best_score = -1.0
    best_diam = exp_d

    if bh >= 16 and bw >= 16:
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        norm = clahe.apply(gray).astype(np.float32)

        # Circular disk-vs-annulus matched filter tuned to `exp_d` (rejects linear shadows & large USGA markers,
        # fires strongly on BOTH bright sunlit/golden-hour/foggy spheres and dark backlit silhouette spheres)
        rad = max(3.0, 0.5 * exp_d)
        k_half = max(4, int(math.ceil(rad * 1.45)))
        ky, kx = np.mgrid[-k_half : k_half + 1, -k_half : k_half + 1].astype(np.float32)
        kr = np.sqrt(kx * kx + ky * ky)
        disk = (kr <= rad * 0.92).astype(np.float32)
        ring = ((kr >= rad * 1.15) & (kr <= rad * 1.45)).astype(np.float32)
        kernel = disk / max(1.0, float(disk.sum())) - ring / max(1.0, float(ring.sum()))
        # Signed contrast: positive for bright ball on turf, negative for dark backlit silhouette on bright turf
        ball_resp = np.abs(cv2.filter2D(norm, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE))

        # Suppress directional straight edges (club-shaft shadow stripes) using local gradient isotropy:
        # at a true circle center, opposing 4-quadrant ring values agree with each other
        q_rad = max(2, int(round(rad * 1.25)))
        padded = cv2.copyMakeBorder(norm, q_rad, q_rad, q_rad, q_rad, cv2.BORDER_REPLICATE)
        r_up = padded[:bh, q_rad : q_rad + bw]
        r_dn = padded[2 * q_rad : 2 * q_rad + bh, q_rad : q_rad + bw]
        r_lt = padded[q_rad : q_rad + bh, :bw]
        r_rt = padded[q_rad : q_rad + bh, 2 * q_rad : 2 * q_rad + bw]
        # Contrast of center against ALL 4 surrounding directions (minimum across opposite pairs kills straight stripes!)
        c_signed = norm - 0.25 * (r_up + r_dn + r_lt + r_rt)
        sign_map = np.where(c_signed >= 0.0, 1.0, -1.0)
        d_up = np.maximum(0.0, sign_map * (norm - r_up))
        d_dn = np.maximum(0.0, sign_map * (norm - r_dn))
        d_lt = np.maximum(0.0, sign_map * (norm - r_lt))
        d_rt = np.maximum(0.0, sign_map * (norm - r_rt))
        iso_contrast = np.minimum(np.minimum(d_up, d_dn), np.minimum(d_lt, d_rt))
        dog_abs = 0.55 * ball_resp + 0.45 * iso_contrast

        # Mask out shoe/leg exclusions and band edges
        mask = np.ones((bh, bw), dtype=np.float32)
        pad = max(4, int(round(exp_d * 0.6)))
        mask[:pad, :] = 0.0
        mask[max(0, bh - pad) :, :] = 0.0
        mask[:, :pad] = 0.0
        mask[:, max(0, bw - pad) :] = 0.0
        for ex0, ey0, ex1, ey1 in shoe_exclusions:
            lx0 = max(0, ex0 - x0)
            ly0 = max(0, ey0 - y0)
            lx1 = min(bw, ex1 - x0)
            ly1 = min(bh, ey1 - y0)
            if lx1 > lx0 and ly1 > ly0:
                mask[ly0:ly1, lx0:lx1] = 0.0

        # Kinematic stance spatial prior map + facing-side preference (avoids tee markers behind the golfer)
        ank_mid_x = 0.5 * (float(pose.keypoints_xy[COCO_L_ANKLE, 0]) + float(pose.keypoints_xy[COCO_R_ANKLE, 0]))
        ground_y = max(float(pose.keypoints_xy[COCO_L_ANKLE, 1]), float(pose.keypoints_xy[COCO_R_ANKLE, 1]))
        facing = _estimate_facing_sign(pose)
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        signed_dx_h = ((xx + x0) - ank_mid_x) / H
        dx_h = np.abs(signed_dx_h)
        dy_h = ((yy + y0) - ground_y) / H
        facing_w = np.where(signed_dx_h * facing >= 0.0, 1.0, 0.25)
        kin_prior = (
            facing_w
            * np.exp(-0.5 * ((dx_h - 0.68) / 0.30) ** 2)
            * np.exp(-0.5 * ((dy_h - 0.04) / 0.075) ** 2)
        )

        resp = dog_abs * mask * kin_prior
        # Non-maximum suppression via morphological dilation to gather top-K distinct spatial proposals
        nms_k = max(5, int(round(exp_d * 1.4)) | 1)
        dil = cv2.dilate(resp, np.ones((nms_k, nms_k), np.uint8))
        peaks = np.argwhere((resp == dil) & (resp > 4.0))

        proposals: list[tuple[float, float, float]] = []
        if len(peaks) > 0:
            peak_vals = resp[peaks[:, 0], peaks[:, 1]]
            order = np.argsort(peak_vals)[::-1][:top_k_proposals]
            for idx in order:
                py, px = int(peaks[idx, 0]), int(peaks[idx, 1])
                cand_x = float(x0 + px)
                cand_y = float(y0 + py)
                raw_score = float(peak_vals[idx])
                if patch_scorer is not None:
                    half = roi_size // 2
                    cx_i = int(round(cand_x))
                    cy_i = int(round(cand_y + 0.45 * exp_d))
                    rx0 = max(0, min(img_w - roi_size, cx_i - half))
                    ry0 = max(0, min(img_h - roi_size, cy_i - half))
                    crop = full_bgr[ry0 : ry0 + roi_size, rx0 : rx0 + roi_size]
                    learned_p = float(patch_scorer(crop))
                    combined = learned_p * (0.25 + 0.75 * min(1.0, raw_score / 25.0))
                else:
                    combined = raw_score
                proposals.append((combined, cand_x, cand_y))

        if proposals:
            proposals.sort(key=lambda t: t[0], reverse=True)
            best_score, bx, by = proposals[0]
            if best_score > 0.0:
                best_center_full = (bx, by)

    found = best_center_full is not None
    roi_center = best_center_full if found else fallback_xy
    gate_center = (roi_center[0], min(float(img_h - 1), roi_center[1] + 0.45 * exp_d))

    gate = evaluate_address_phase_gate(
        full_bgr,
        gate_center,
        roi_size=roi_size,
        min_ball_diam_px=max(8.0, min_d),
        max_ball_diam_px=max(32.0, max_d),
    )
    return PoseROIResult(
        found_candidate=found,
        roi_center_xy=(round(float(gate_center[0]), 1), round(float(gate_center[1]), 1)),
        search_band_xyxy=band_xyxy,
        expected_ball_diam_px=round(exp_d, 2),
        candidate_diam_px=round(best_diam if found else 0.0, 2),
        candidate_inscribed_ratio=round(gate.ball_circularity, 4),
        gate_decision=gate,
        golfer_pose=pose,
    )


def estimate_takeaway_window(
    wrist_xy_track: np.ndarray,
    fps: float = 30.0,
    still_speed_px_per_frame: float = 2.0,
    takeaway_disp_px: float = 15.0,
    clear_delay_sec: float = 0.20,
    window_duration_sec: float = 0.40,
) -> dict[str, Optional[int]]:
    """
    Automatically locate the unobstructed takeaway/backswing measurement window in a shot video
    from a `(T, 2)` golfer wrist-midpoint trajectory.

    Why this matters on heel-side broadcast cameras: at static address, the 460cc driver head sits
    directly in front of the tee shaft. Once the wrists move `>= takeaway_disp_px` from the static
    address anchor, the clubhead clears the ball ~200 ms later, opening a ~400 ms unobstructed window
    (12 frames at 30 fps; 24 frames at 60 fps) before downswing/impact.
    """
    track = np.asarray(wrist_xy_track, dtype=np.float64)
    if track.ndim != 2 or track.shape[1] != 2 or len(track) < 5:
        raise ValueError("wrist_xy_track must have shape (T, 2) with T >= 5.")

    speeds = np.linalg.norm(np.diff(track, axis=0), axis=-1)
    # Identify static address baseline as the earliest contiguous low-motion frames
    still_idx = np.where(speeds <= still_speed_px_per_frame)[0]
    if len(still_idx) == 0:
        address_frame = 0
        address_xy = track[0]
    else:
        address_frame = int(still_idx[0])
        base_slice = still_idx[: max(1, min(8, len(still_idx)))]
        address_xy = np.median(track[base_slice], axis=0)

    disp = np.linalg.norm(track - address_xy[None, :], axis=-1)
    after_addr = np.where((np.arange(len(track)) > address_frame) & (disp >= takeaway_disp_px))[0]
    if len(after_addr) == 0:
        return {
            "address_frame": address_frame,
            "takeaway_onset_frame": None,
            "window_start_frame": None,
            "window_end_frame": None,
            "window_len_frames": 0,
        }

    onset = int(after_addr[0])
    start = min(len(track) - 1, onset + int(round(clear_delay_sec * fps)))
    end = min(len(track) - 1, start + max(1, int(round(window_duration_sec * fps))))
    return {
        "address_frame": address_frame,
        "takeaway_onset_frame": onset,
        "window_start_frame": start,
        "window_end_frame": end,
        "window_len_frames": max(0, end - start + 1),
    }


def _load_pose_model(device: Optional[str] = None):
    """Lazily load BSD-licensed torchvision Keypoint R-CNN ResNet-50 FPN."""
    global _CACHED_POSE_MODEL, _CACHED_POSE_DEVICE
    import torch
    import torchvision
    from torchvision.models.detection import (
        KeypointRCNN_ResNet50_FPN_Weights,
        keypointrcnn_resnet50_fpn,
    )

    if device is None:
        # Use CUDA only if both torch and torchvision were built with CUDA support
        tv_ver = getattr(torchvision, "__version__", "")
        use_cuda = torch.cuda.is_available() and ("+cpu" not in tv_ver)
        dev = torch.device("cuda" if use_cuda else "cpu")
    else:
        dev = torch.device(device)

    if _CACHED_POSE_MODEL is None or _CACHED_POSE_DEVICE != str(dev):
        weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        model = keypointrcnn_resnet50_fpn(weights=weights).to(dev)
        model.eval()
        _CACHED_POSE_MODEL = model
        _CACHED_POSE_DEVICE = str(dev)
    return _CACHED_POSE_MODEL, torch.device(_CACHED_POSE_DEVICE)


def detect_golfer_pose(
    full_bgr: np.ndarray,
    max_dim: int = 1280,
    min_score: float = 0.65,
    device: Optional[str] = None,
) -> Optional[GolferPose]:
    """
    Run torchvision `keypointrcnn_resnet50_fpn` (BSD-3-Clause) on a full-body broadcast frame
    and return the primary golfer's bounding box and COCO-17 keypoints in original pixel coordinates.
    """
    import torch

    model, dev = _load_pose_model(device=device)
    h, w = full_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale < 0.999:
        resized = cv2.resize(
            full_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = full_bgr

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(dev)
    with torch.no_grad():
        out = model([tensor])[0]

    boxes = out["boxes"].detach().cpu().numpy() / scale
    scores = out["scores"].detach().cpu().numpy()
    kps = out["keypoints"].detach().cpu().numpy()
    if len(kps) > 0:
        kps[:, :, :2] /= scale
    kp_scores = out["keypoints_scores"].detach().cpu().numpy()

    return select_primary_golfer(
        boxes_xyxy=boxes,
        scores=scores,
        keypoints_xy=kps[:, :, :2] if len(kps) > 0 else np.zeros((0, 17, 2), dtype=np.float32),
        keypoint_scores=kp_scores,
        min_score=min_score,
    )
