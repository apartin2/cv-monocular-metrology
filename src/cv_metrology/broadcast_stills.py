"""Part 5: Real full-body golfer tee-shot stills, metrology-safe broadcast distortions, and soft-argmax keypoint UNet."""

from __future__ import annotations

import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN, GOLF_BALL_DIAMETER_MM
from cv_metrology.pipeline import _find_ball_candidate, _measure_subpixel_in_roi

TeeStyle = Literal[
    "white_painted",
    "natural_wood",
    "two_tone_step",
    "dark_matte",
    "yellow_plastic",
]
AugMode = Literal["seed_only", "naive_non_isotropic", "metrology_safe"]

PATCH_SIZE: int = 112
USER_AGENT = {"User-Agent": "cv-monocular-metrology-research/1.0 (https://github.com/apartin2)"}


@dataclass(frozen=True)
class GolferStillRecord:
    """Metadata and 4K ground-truth annotations for a real full-body golfer tee-shot photograph."""

    still_id: str
    filename: str
    wikimedia_title: str
    license_name: str
    photographer: str
    width_4k: int
    height_4k: int
    swing_phase: Literal[
        "heel_address_occluded",
        "takeaway_unobstructed",
        "backswing_unobstructed",
        "post_impact_empty",
    ]
    tee_measurable: bool
    golfer_bbox_4k: tuple[int, int, int, int]
    address_roi_center_4k: tuple[int, int]
    clean_turf_center_4k: tuple[int, int]
    # Populated on unobstructed real teed-ball frames
    ball_cx_4k: Optional[float] = None
    ball_cy_4k: Optional[float] = None
    ball_radius_4k: Optional[float] = None
    tee_base_y_4k: Optional[float] = None
    tee_style_note: str = ""

    @property
    def true_height_in(self) -> Optional[float]:
        if (
            self.ball_cy_4k is None
            or self.ball_radius_4k is None
            or self.tee_base_y_4k is None
        ):
            return None
        exposed = self.tee_base_y_4k - (self.ball_cy_4k + self.ball_radius_4k)
        return float((exposed / (2.0 * self.ball_radius_4k)) * GOLF_BALL_DIAMETER_IN)


REAL_GOLFER_STILLS_MANIFEST: tuple[GolferStillRecord, ...] = (
    GolferStillRecord(
        still_id="still_01_address_white_shirt",
        filename="still_01_address_white_shirt.jpg",
        wikimedia_title="File:DSC 6977 A golfer lines up a tee shot on a sunny day poised to drive down the fairway.jpg",
        license_name="CC BY-SA 4.0",
        photographer="PattayaPatrol (Wikimedia Commons)",
        width_4k=3840,
        height_4k=2555,
        swing_phase="heel_address_occluded",
        tee_measurable=False,
        golfer_bbox_4k=(760, 120, 620, 1940),
        address_roi_center_4k=(2575, 2005),
        clean_turf_center_4k=(2830, 2030),
        tee_style_note="460cc driver head sits between heel-side camera and tee shaft at static address.",
    ),
    GolferStillRecord(
        still_id="still_02_address_bucket_hat",
        filename="still_02_address_bucket_hat.jpg",
        wikimedia_title="File:DSC 6959 A golfer in a bucket hat lines up a drive on a sunny tree-lined fairway.jpg",
        license_name="CC BY-SA 4.0",
        photographer="PattayaPatrol (Wikimedia Commons)",
        width_4k=3840,
        height_4k=2555,
        swing_phase="heel_address_occluded",
        tee_measurable=False,
        golfer_bbox_4k=(1020, 220, 580, 1840),
        address_roi_center_4k=(2290, 2005),
        clean_turf_center_4k=(2530, 2030),
        tee_style_note="460cc driver crown occludes lower 65% of ball and 100% of tee shaft.",
    ),
    GolferStillRecord(
        still_id="still_03_address_pink_outfit",
        filename="still_03_address_pink_outfit.jpg",
        wikimedia_title="File:DSC 6974 Woman in pink outfit preparing to drive off the tee on a sunny golf course.jpg",
        license_name="CC BY-SA 4.0",
        photographer="PattayaPatrol (Wikimedia Commons)",
        width_4k=3840,
        height_4k=2555,
        swing_phase="heel_address_occluded",
        tee_measurable=False,
        golfer_bbox_4k=(920, 140, 600, 2100),
        address_roi_center_4k=(2235, 2255),
        clean_turf_center_4k=(2540, 2275),
        tee_style_note="Silver driver head occludes tee shaft; white shoes and wooden tee marker in frame.",
    ),
    GolferStillRecord(
        still_id="still_04_address_lefty_white_shoes",
        filename="still_04_address_lefty_white_shoes.jpg",
        wikimedia_title="File:DSC 6999 A golfer in a tropical shirt lines up a tee shot on a sunny course with palm trees and distant hills in the background.jpg",
        license_name="CC BY-SA 4.0",
        photographer="PattayaPatrol (Wikimedia Commons)",
        width_4k=3840,
        height_4k=2555,
        swing_phase="heel_address_occluded",
        tee_measurable=False,
        golfer_bbox_4k=(1920, 210, 820, 1940),
        address_roi_center_4k=(1185, 2085),
        clean_turf_center_4k=(960, 2100),
        tee_style_note="Left-framed golfer with bright white shoes and white cap; driver head blocks tee.",
    ),
    GolferStillRecord(
        still_id="still_05_address_blue_polo_dtl",
        filename="still_05_address_blue_polo_dtl.jpg",
        wikimedia_title="File:DSC 6948 Golfer in blue teeing off on a sunny day focused on his drive down the fairway.jpg",
        license_name="CC BY-SA 4.0",
        photographer="PattayaPatrol (Wikimedia Commons)",
        width_4k=3840,
        height_4k=2555,
        swing_phase="heel_address_occluded",
        tee_measurable=False,
        golfer_bbox_4k=(1420, 260, 620, 1980),
        address_roi_center_4k=(2830, 2195),
        clean_turf_center_4k=(3080, 2215),
        tee_style_note="Oblique down-the-line address; black driver head directly blocks tee peg.",
    ),
    GolferStillRecord(
        still_id="still_06_backswing_straw_hat",
        filename="still_06_backswing_straw_hat.jpg",
        wikimedia_title="File:DSC 6951 A golfer in a straw hat and blue shirt drives a tee shot on a sunny tree-lined fairway.jpg",
        license_name="CC BY-SA 4.0",
        photographer="PattayaPatrol (Wikimedia Commons)",
        width_4k=3840,
        height_4k=2555,
        swing_phase="takeaway_unobstructed",
        tee_measurable=True,
        golfer_bbox_4k=(620, 260, 620, 1860),
        address_roi_center_4k=(2029, 1926),
        clean_turf_center_4k=(2240, 1950),
        ball_cx_4k=2028.8,
        ball_cy_4k=1905.0,
        ball_radius_4k=21.0,
        tee_base_y_4k=1967.5,
        tee_style_note="Early takeaway clears clubhead 220 px left; unobstructed ball on 1.66-in blue/orange castle step tee.",
    ),
    GolferStillRecord(
        still_id="still_07_tour_mike_weir_us_open",
        filename="still_07_tour_mike_weir_us_open.jpg",
        wikimedia_title="File:Mike Weir (2566043327).jpg",
        license_name="CC BY 2.0",
        photographer="Jim Epler (Wikimedia Commons, 2008 U.S. Open Torrey Pines)",
        width_4k=3204,
        height_4k=2403,
        swing_phase="backswing_unobstructed",
        tee_measurable=True,
        golfer_bbox_4k=(980, 560, 520, 1490),
        address_roi_center_4k=(2449, 1962),
        clean_turf_center_4k=(2190, 1975),
        ball_cx_4k=2448.5,
        ball_cy_4k=1943.5,
        ball_radius_4k=20.0,
        tee_base_y_4k=1988.5,
        tee_style_note="PGA TOUR winner Mike Weir backswing at U.S. Open with USGA marker and white wooden tee (1.050 in).",
    ),
    GolferStillRecord(
        still_id="still_08_tour_ernie_els_tee",
        filename="still_08_tour_ernie_els_tee.jpg",
        wikimedia_title="File:Ernie Els 3-wood tee.jpg",
        license_name="CC BY 2.0",
        photographer="Wikimedia Commons contributor (CC BY 2.0)",
        width_4k=3840,
        height_4k=2550,
        swing_phase="post_impact_empty",
        tee_measurable=False,
        golfer_bbox_4k=(1360, 180, 960, 2070),
        address_roi_center_4k=(2005, 2260),
        clean_turf_center_4k=(2010, 2360),
        tee_style_note="PGA TOUR pro Ernie Els post-impact finish; ball gone, bright white golf shoes adjacent to ROI.",
    ),
)


def ensure_real_stills_cached(data_dir: Path) -> dict[str, np.ndarray]:
    """Ensure all 8 public-license 4K golfer stills are downloaded into `data_dir` and loaded as BGR arrays."""
    data_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, np.ndarray] = {}
    for rec in REAL_GOLFER_STILLS_MANIFEST:
        fpath = data_dir / rec.filename
        if not fpath.exists():
            api_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
                {
                    "action": "query",
                    "titles": rec.wikimedia_title,
                    "prop": "imageinfo",
                    "iiprop": "url",
                    "iiurlwidth": 2560,
                    "format": "json",
                }
            )
            import json as _json

            req = urllib.request.Request(api_url, headers=USER_AGENT)
            payload = _json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
            page = next(iter(payload["query"]["pages"].values()))
            ii = (page.get("imageinfo") or [{}])[0]
            dl_url = ii.get("thumburl") or ii.get("url")
            if not dl_url:
                raise RuntimeError(f"Could not resolve Wikimedia Commons URL for {rec.wikimedia_title}")
            raw = urllib.request.urlopen(urllib.request.Request(dl_url, headers=USER_AGENT), timeout=35).read()
            fpath.write_bytes(raw)
        img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to decode cached golfer still: {fpath}")
        loaded[rec.still_id] = img
    return loaded


# ---------------------------------------------------------------------------
# Stage A: Kinematic Golfer-Stance ROI Anchor & Clubhead-Occlusion Phase Gate
# ---------------------------------------------------------------------------


@dataclass
class PhaseGateDecision:
    """Result of kinematic ROI extraction and clubhead/post-impact occlusion triage."""

    accepted: bool
    predicted_phase: Literal["unobstructed_teed_ball", "clubhead_occluded", "empty_or_post_impact"]
    ball_circularity: float
    below_ball_dark_ratio: float
    white_blob_diam_px: float
    roi_xywh: tuple[int, int, int, int]


def extract_kinematic_address_roi(
    full_bgr: np.ndarray,
    roi_center_xy: tuple[float, float],
    roi_size: int = 160,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract a native-resolution square address patch around the stance-projected ground target."""
    h, w = full_bgr.shape[:2]
    half = roi_size // 2
    cx = int(round(roi_center_xy[0]))
    cy = int(round(roi_center_xy[1]))
    x0 = max(0, min(w - roi_size, cx - half))
    y0 = max(0, min(h - roi_size, cy - half))
    patch = full_bgr[y0 : y0 + roi_size, x0 : x0 + roi_size].copy()
    return patch, (x0, y0, roi_size, roi_size)


def evaluate_address_phase_gate(
    full_bgr: np.ndarray,
    roi_center_xy: tuple[float, float],
    roi_size: int = 160,
    min_ball_diam_px: float = 11.0,
    max_ball_diam_px: float = 72.0,
) -> PhaseGateDecision:
    """
    Distinguish unobstructed teed balls from (a) heel-side 460cc driver head occlusions
    and (b) post-impact empty tee turf / shoe edges inside the kinematic address ROI.
    """
    roi, xywh = extract_kinematic_address_roi(full_bgr, roi_center_xy, roi_size=roi_size)
    rh, rw = roi.shape[:2]

    b_ch = roi[:, :, 0].astype(np.float32)
    g_ch = roi[:, :, 1].astype(np.float32)
    r_ch = roi[:, :, 2].astype(np.float32)
    lum = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch
    sat = (np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(np.minimum(r_ch, g_ch), b_ch)) / np.maximum(
        1.0, np.maximum(np.maximum(r_ch, g_ch), b_ch)
    )
    # Outdoor 3D sphere mask: captures both the sunlit top crown (lum ~245) AND the sky-shaded
    # lower hemisphere of a white ball (lum ~125-160, blue-gray with negative excess-green),
    # while rejecting green grass (high excess-green, low blue) and dark clubheads.
    excess_g_full = g_ch - 0.5 * (r_ch + b_ch)
    white_mask = ((lum >= 112.0) & (excess_g_full <= 9.5) & (b_ch >= 100.0)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_score = -1.0
    best_inscribed_ratio = 0.0
    best_r_inscribed = 0.0
    best_center = (0.0, 0.0)
    best_box = (0, 0, 0, 0)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < math.pi * (min_ball_diam_px * 0.26) ** 2:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw > max_ball_diam_px * 1.35 or bh > max_ball_diam_px * 2.6:
            continue
        # Reject border-touching shoe/shirt corners
        if x <= 2 or y <= 2 or (x + bw) >= rw - 2 or (y + bh) >= rh - 2:
            continue

        cnt_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        dist_map = cv2.distanceTransform(cnt_mask, cv2.DIST_L2, 5)
        _, max_r, _, max_loc = cv2.minMaxLoc(dist_map)
        inscribed_diam = 2.0 * float(max_r)
        inscribed_ratio = float(np.clip(inscribed_diam / max(1.0, float(bw)), 0.0, 1.15))

        dist_center = math.hypot(float(max_loc[0]) - rw * 0.5, float(max_loc[1]) - rh * 0.45)
        spatial_w = math.exp(-0.5 * (dist_center / (roi_size * 0.30)) ** 2)
        score = (inscribed_diam**2) * max(0.2, inscribed_ratio) * spatial_w
        if score > best_score:
            best_score = score
            best_cnt = cnt
            best_inscribed_ratio = inscribed_ratio
            best_r_inscribed = float(max_r)
            best_center = (float(max_loc[0]), float(max_loc[1]))
            best_box = (x, y, bw, bh)

    if best_cnt is None:
        return PhaseGateDecision(
            accepted=False,
            predicted_phase="empty_or_post_impact",
            ball_circularity=0.0,
            below_ball_dark_ratio=0.0,
            white_blob_diam_px=0.0,
            roi_xywh=xywh,
        )

    bx, by, bw, bh = best_box
    est_diam = 2.0 * best_r_inscribed
    cx_b, cy_b = best_center

    # Inspect the region immediately below the inscribed ball bottom for a dark/metallic 460cc driver head.
    # Notice: a narrow tee peg occupies <18% of horizontal width [cx - 1.1*bw, cx + 1.1*bw], whereas a
    # 460cc driver crown/sole fills >45-85% of that band with dark carbon or non-green titanium!
    sub_x0 = max(0, int(round(cx_b - 0.95 * bw)))
    sub_x1 = min(rw, int(round(cx_b + 0.95 * bw)))
    sub_y0 = min(rh - 1, int(round(cy_b + best_r_inscribed + 1.0)))
    sub_y1 = min(rh, int(round(sub_y0 + max(12.0, 1.25 * bw))))

    non_green_ratio = 0.0
    if sub_y1 > sub_y0 + 2 and sub_x1 > sub_x0 + 2:
        sub_lum = lum[sub_y0:sub_y1, sub_x0:sub_x1]
        sub_g_excess = g_ch[sub_y0:sub_y1, sub_x0:sub_x1] - 0.5 * (
            r_ch[sub_y0:sub_y1, sub_x0:sub_x1] + b_ch[sub_y0:sub_y1, sub_x0:sub_x1]
        )
        dark_or_metal = (sub_lum < 78.0) | (sub_g_excess < 7.5)
        non_green_ratio = float(np.mean(dark_or_metal))

    # Heel-side clubhead occlusion signature:
    # Crescent has inscribed_ratio < 0.78 (thin vertical slice relative to chord width) AND large clubhead mass below
    is_clubhead_occluded = (best_inscribed_ratio < 0.78 and non_green_ratio > 0.42) or (non_green_ratio > 0.66)

    if is_clubhead_occluded:
        return PhaseGateDecision(
            accepted=False,
            predicted_phase="clubhead_occluded",
            ball_circularity=round(best_inscribed_ratio, 4),
            below_ball_dark_ratio=round(non_green_ratio, 4),
            white_blob_diam_px=round(est_diam, 2),
            roi_xywh=xywh,
        )

    if est_diam < min_ball_diam_px * 0.80 or best_inscribed_ratio < 0.68:
        return PhaseGateDecision(
            accepted=False,
            predicted_phase="empty_or_post_impact",
            ball_circularity=round(best_inscribed_ratio, 4),
            below_ball_dark_ratio=round(non_green_ratio, 4),
            white_blob_diam_px=round(est_diam, 2),
            roi_xywh=xywh,
        )

    return PhaseGateDecision(
        accepted=True,
        predicted_phase="unobstructed_teed_ball",
        ball_circularity=round(best_inscribed_ratio, 4),
        below_ball_dark_ratio=round(non_green_ratio, 4),
        white_blob_diam_px=round(est_diam, 2),
        roi_xywh=xywh,
    )


# ---------------------------------------------------------------------------
# Real-Turf Counterfactual Compositor & Metrology-Safe Distortion Multiplier
# ---------------------------------------------------------------------------


@dataclass
class TeedBallPatchSample:
    """A 112x112 BGR patch with 5 sub-pixel landmarks: top, bottom, left, right, tee_base."""

    patch_bgr: np.ndarray  # (112, 112, 3) uint8
    keypoints_xy: np.ndarray  # (5, 2) float32: [ball_top, ball_bot, ball_left, ball_right, tee_base]
    true_height_in: float
    tee_style: str
    resolution_tier: str
    tee_base_visible: bool = True


def keypoints_to_height_in(keypoints_xy: np.ndarray, elevation_deg: float = 0.0) -> float:
    """
    Convert 5 predicted 2D landmarks `[top, bottom, left, right, tee_base]` into physical inches.

    Uses horizontal chord `||right - left||` as the isotropic sphere reference (unaffected by
    tee-cup attachment at `ball_bottom`) and projects `tee_base - ball_bottom` along the tee axis.
    """
    ball_top = keypoints_xy[0]
    ball_bot = keypoints_xy[1]
    ball_left = keypoints_xy[2]
    ball_right = keypoints_xy[3]
    tee_base = keypoints_xy[4]

    horiz_diam = float(np.linalg.norm(ball_right - ball_left))
    vert_diam = float(np.linalg.norm(ball_bot - ball_top))
    ref_diam = max(4.0, 0.75 * horiz_diam + 0.25 * vert_diam)

    axis = ball_bot - ball_top
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm > 1e-4:
        unit_axis = axis / axis_norm
        exposed_px = max(0.0, float(np.dot(tee_base - ball_bot, unit_axis)))
    else:
        exposed_px = max(0.0, float(tee_base[1] - ball_bot[1]))

    cos_t = math.cos(math.radians(elevation_deg))
    return float((exposed_px / ref_diam) * GOLF_BALL_DIAMETER_IN / max(1e-4, cos_t))


def render_counterfactual_on_real_turf(
    turf_bg_bgr: np.ndarray,
    true_height_in: float,
    ball_radius_px: float,
    tee_style: TeeStyle,
    rng: np.random.Generator,
    out_size: int = PATCH_SIZE,
) -> TeedBallPatchSample:
    """
    Composite a physically shaded 1.680-in dimpled golf ball and tee onto a real 4K course turf patch.

    Supports white painted TOUR tees, natural wood, two-tone blue/orange step tees, dark matte tees,
    and yellow plastic tees so learned models generalize beyond warm-wood `R - G` heuristics.
    """
    canvas = cv2.resize(turf_bg_bgr, (out_size, out_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Match local turf illumination statistics
    turf_med_lum = float(np.median(0.114 * canvas[:, :, 0] + 0.587 * canvas[:, :, 1] + 0.299 * canvas[:, :, 2]))
    illum_gain = float(np.clip(turf_med_lum / 118.0, 0.78, 1.22))

    cx = float(rng.uniform(out_size * 0.32, out_size * 0.68))
    exposed_px = (true_height_in / GOLF_BALL_DIAMETER_IN) * (2.0 * ball_radius_px)
    cy_lo = ball_radius_px + 6.0
    cy_hi = max(cy_lo + 2.0, min(out_size * 0.52, out_size - ball_radius_px - exposed_px - 7.0))
    cy = float(rng.uniform(cy_lo, cy_hi))

    ball_top_y = cy - ball_radius_px
    ball_bot_y = cy + ball_radius_px
    tee_base_y = ball_bot_y + exposed_px

    yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)

    # 1. Directional turf contact & ball shadow matched to sunny course lighting
    sun_dx = float(rng.uniform(-0.7, 0.7))
    sh_x = (xx - (cx + sun_dx * ball_radius_px * 0.75)) / max(2.0, ball_radius_px * 1.25)
    sh_y = (yy - (tee_base_y + 1.2)) / max(1.5, ball_radius_px * 0.28)
    sh_mask = np.exp(-1.7 * (sh_x**2 + sh_y**2))
    canvas *= 1.0 - float(rng.uniform(0.18, 0.34)) * sh_mask[..., None]

    # 2. Tee peg with realistic tapered cup + shaft geometry across 5 TOUR/amateur styles
    shaft_half_w = max(1.05, ball_radius_px * (0.20 if tee_style == "two_tone_step" else 0.14))
    cup_flare = np.exp(-np.maximum(0.0, yy - ball_bot_y) / max(1.5, ball_radius_px * (0.36 if tee_style == "two_tone_step" else 0.22)))
    half_w_y = shaft_half_w * (1.0 + (1.05 if tee_style == "two_tone_step" else 0.85) * cup_flare)

    x_alpha = np.clip(0.5 - (np.abs(xx - cx) - half_w_y), 0.0, 1.0)
    y_top_alpha = np.clip(yy - (ball_bot_y - 1.2), 0.0, 1.0)
    y_bot_alpha = np.clip((tee_base_y + 0.5) - yy, 0.0, 1.0)
    tee_alpha = x_alpha * y_top_alpha * y_bot_alpha

    u_cyl = np.clip((xx - cx) / np.maximum(1e-3, half_w_y), -1.0, 1.0)
    cyl_shade = (0.72 + 0.32 * np.sqrt(np.clip(1.0 - u_cyl**2, 0.0, 1.0))) * illum_gain
    frac_down = np.clip((yy - ball_bot_y) / max(1.0, exposed_px), 0.0, 1.0)

    if tee_style == "white_painted":
        base_bgr = np.array([218.0, 224.0, 226.0], dtype=np.float32)
        tee_bgr = base_bgr[None, None, :] * cyl_shade[..., None]
    elif tee_style == "natural_wood":
        base_bgr = np.array([96.0, 164.0, 216.0], dtype=np.float32)
        tee_bgr = base_bgr[None, None, :] * cyl_shade[..., None]
    elif tee_style == "two_tone_step":
        # Upper step cup blue, lower peg orange/coral (matches real still_06!)
        upper = np.array([175.0, 128.0, 48.0], dtype=np.float32)
        lower = np.array([62.0, 108.0, 232.0], dtype=np.float32)
        step_blend = np.clip((frac_down - 0.56) * 10.0, 0.0, 1.0)[..., None]
        tee_bgr = (upper * (1.0 - step_blend) + lower * step_blend) * cyl_shade[..., None]
    elif tee_style == "dark_matte":
        base_bgr = np.array([48.0, 52.0, 56.0], dtype=np.float32)
        tee_bgr = base_bgr[None, None, :] * cyl_shade[..., None]
    else:  # yellow_plastic
        base_bgr = np.array([52.0, 208.0, 236.0], dtype=np.float32)
        tee_bgr = base_bgr[None, None, :] * cyl_shade[..., None]

    # Subtle under-ball cup shadow at top of tee
    cup_shadow = 0.74 + 0.26 * np.clip((yy - ball_bot_y) / max(1.5, ball_radius_px * 0.28), 0.0, 1.0)
    tee_bgr *= cup_shadow[..., None]
    canvas = canvas * (1.0 - tee_alpha[..., None]) + np.clip(tee_bgr, 0.0, 255.0) * tee_alpha[..., None]

    # 3. Mild real-grass tip feathering at turf insertion (~1-2 mm)
    grass_wisp_px = float(rng.uniform(0.0, max(0.4, ball_radius_px * 0.06)))
    if grass_wisp_px > 0.25:
        blade = tee_base_y - grass_wisp_px + 0.6 * np.sin(xx * 1.3 + float(rng.uniform(0, 6.28)))
        g_mask = (
            np.clip(yy - blade, 0.0, 1.0)
            * (yy <= tee_base_y + 1.5).astype(np.float32)
            * (np.abs(xx - cx) <= shaft_half_w * 2.2).astype(np.float32)
        )
        # Sample actual surrounding turf color from the real photo patch!
        local_turf_color = np.median(
            canvas[
                max(0, int(tee_base_y) - 4) : min(out_size, int(tee_base_y) + 5),
                max(0, int(cx - ball_radius_px * 1.4)) : min(out_size, int(cx + ball_radius_px * 1.4)),
            ].reshape(-1, 3),
            axis=0,
        )
        canvas = canvas * (1.0 - 0.75 * g_mask[..., None]) + local_turf_color[None, None, :] * (0.75 * g_mask[..., None])

    # 4. Dimpled USGA golf ball sphere
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ball_alpha = np.clip(0.5 - (dist - ball_radius_px), 0.0, 1.0)
    nx = np.clip((xx - cx) / max(1e-3, ball_radius_px), -1.0, 1.0)
    ny = np.clip((yy - cy) / max(1e-3, ball_radius_px), -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))

    lx = float(rng.uniform(-0.55, 0.55))
    ly = float(rng.uniform(-0.72, -0.22))
    lz = math.sqrt(max(0.12, 1.0 - lx * lx - ly * ly))
    lambert = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    lower_shadow = np.clip(ny * 0.62, 0.0, 1.0) * float(rng.uniform(16.0, 54.0))
    dimples = 3.8 * np.sin(xx * 1.55) * np.sin(yy * 1.55)
    ball_val = np.clip((164.0 + 88.0 * lambert - lower_shadow) * illum_gain + dimples, 132.0, 255.0)
    ball_bgr = np.stack([ball_val * 0.98, ball_val * 0.995, ball_val], axis=-1)
    canvas = canvas * (1.0 - ball_alpha[..., None]) + ball_bgr * ball_alpha[..., None]

    kps = np.array(
        [
            [cx, ball_top_y],
            [cx, ball_bot_y],
            [cx - ball_radius_px, cy],
            [cx + ball_radius_px, cy],
            [cx, tee_base_y],
        ],
        dtype=np.float32,
    )
    return TeedBallPatchSample(
        patch_bgr=np.clip(canvas, 0, 255).astype(np.uint8),
        keypoints_xy=kps,
        true_height_in=float(true_height_in),
        tee_style=tee_style,
        resolution_tier="4K",
    )


def apply_yuv420_h264_simulation(img_bgr: np.ndarray, jpeg_quality: int = 62) -> np.ndarray:
    """Simulate broadcast 4:2:0 chroma subsampling (halving Cr/Cb resolution on thin tees) + block DCT quantization."""
    h, w = img_bgr.shape[:2]
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr_half = cv2.resize(ycrcb[:, :, 1], (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
    cb_half = cv2.resize(ycrcb[:, :, 2], (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
    cr_up = cv2.resize(cr_half, (w, h), interpolation=cv2.INTER_LINEAR)
    cb_up = cv2.resize(cb_half, (w, h), interpolation=cv2.INTER_LINEAR)
    subsampled = cv2.cvtColor(np.stack([y_ch, cr_up, cb_up], axis=-1), cv2.COLOR_YCrCb2BGR)
    ok, buf = cv2.imencode(".jpg", subsampled, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return subsampled
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec if dec is not None else subsampled


def apply_environmental_effects(
    img_bgr: np.ndarray,
    keypoints_xy: np.ndarray,
    rng: np.random.Generator,
    color_temp_k: Optional[float] = None,
    cast_shadow: bool = False,
    backlit: bool = False,
    fog_transmission: Optional[float] = None,
    rain_streaks: int = 0,
    occlude_tee_base: bool = False,
) -> tuple[np.ndarray, bool]:
    """
    Apply physically grounded outdoor lighting, weather, and tee-base grass occlusion effects
    to a BGR patch WITHOUT altering geometric keypoint coordinates.

    Designed to run *before* broadcast PSF + YUV 4:2:0 / H.264 compression so trained models
    experience realistic hazy-compressed and shadowed-compressed sub-pixel edges.
    Returns `(modified_bgr, tee_base_visible)`.
    """
    out = img_bgr.astype(np.float32).copy()
    h, w = out.shape[:2]
    tee_base_visible = True

    # 1. Persistent foreground grass-blade occlusion over tee_base (sets tee_base_visible=False)
    if occlude_tee_base:
        tb_x, tb_y = float(keypoints_xy[4, 0]), float(keypoints_xy[4, 1])
        ball_r = max(4.0, 0.5 * float(np.linalg.norm(keypoints_xy[3] - keypoints_xy[2])))
        # Sample realistic local turf color from surrounding grass on either side of the tee base
        sx0 = max(0, int(round(tb_x - ball_r * 1.6)))
        sx1 = min(w, int(round(tb_x + ball_r * 1.6)))
        sy0 = max(0, int(round(tb_y - ball_r * 0.3)))
        sy1 = min(h, int(round(tb_y + ball_r * 0.6)))
        turf_patch = out[sy0:sy1, sx0:sx1]
        base_turf = (
            np.median(turf_patch.reshape(-1, 3), axis=0)
            if turf_patch.size > 0
            else np.array([48.0, 128.0, 62.0], dtype=np.float32)
        )
        # Draw 4-7 overlapping grass blades rising 0.28R-0.62R above tee_base
        occ_h = ball_r * float(rng.uniform(0.32, 0.68))
        n_blades = int(rng.integers(5, 9))
        occ_u8 = np.clip(out, 0, 255).astype(np.uint8)
        for _ in range(n_blades):
            bx = int(round(tb_x + float(rng.uniform(-ball_r * 0.65, ball_r * 0.65))))
            by0 = int(round(tb_y + ball_r * 0.30))
            by1 = int(round(tb_y - occ_h * float(rng.uniform(0.70, 1.15))))
            bx1 = bx + int(round(float(rng.uniform(-ball_r * 0.35, ball_r * 0.35))))
            col = np.clip(base_turf * float(rng.uniform(0.82, 1.18)), 0, 255)
            cv2.line(
                occ_u8,
                (bx, by0),
                (bx1, by1),
                (int(col[0]), int(col[1]), int(col[2])),
                thickness=max(2, int(round(ball_r * 0.16))),
                lineType=cv2.LINE_AA,
            )
        out = occ_u8.astype(np.float32)
        tee_base_visible = False

    # 2. Directional low-sun cast shadow band (club shaft, golfer, or tree shadow crossing turf & ball)
    if cast_shadow:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        theta = float(rng.uniform(-0.85, 0.85))
        nx, ny = math.cos(theta), math.sin(theta)
        cx_s = float(rng.uniform(w * 0.20, w * 0.80))
        cy_s = float(rng.uniform(h * 0.25, h * 0.85))
        dist = np.abs((xx - cx_s) * nx + (yy - cy_s) * ny)
        half_w = float(rng.uniform(h * 0.08, h * 0.22))
        shadow_soft = np.clip((half_w - dist) / max(1.5, float(rng.uniform(2.0, 5.5))), 0.0, 1.0)
        darken = float(rng.uniform(0.36, 0.62))
        out *= 1.0 - darken * shadow_soft[..., None]

    # 3. Backlit silhouette / low-angle rim-lighting (darkens ball face while keeping sunlit turf rim bright)
    if backlit:
        ball_cx = 0.5 * float(keypoints_xy[2, 0] + keypoints_xy[3, 0])
        ball_cy = 0.5 * float(keypoints_xy[0, 1] + keypoints_xy[1, 1])
        ball_r = max(4.0, 0.5 * float(np.linalg.norm(keypoints_xy[3] - keypoints_xy[2])))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r_norm = np.sqrt((xx - ball_cx) ** 2 + (yy - ball_cy) ** 2) / ball_r
        # Interior of ball falls into shadow (0.38-0.55x) while rim and turf stay bright/warm
        interior = np.clip((0.92 - r_norm) * 5.0, 0.0, 1.0)
        out *= 1.0 - float(rng.uniform(0.42, 0.58)) * interior[..., None]
        # Slight bright backlit grass boost
        turf_boost = np.clip((r_norm - 1.05) * 4.0, 0.0, 1.0)
        out += float(rng.uniform(10.0, 26.0)) * turf_boost[..., None]

    # 4. Planckian color-temperature white-balance shift (3200K golden hour -> 7500K overcast blue)
    if color_temp_k is not None:
        # Approximate relative BGR gains anchored around 5500K daylight = (1.0, 1.0, 1.0)
        t_norm = float(np.clip((color_temp_k - 5500.0) / 2300.0, -1.0, 1.0))
        if t_norm < 0.0:
            # Warm golden hour: boost R, slightly reduce G, strongly reduce B
            k = -t_norm
            gains = np.array([1.0 - 0.42 * k, 1.0 - 0.08 * k, 1.0 + 0.24 * k], dtype=np.float32)
        else:
            # Cool overcast / shade: boost B, reduce R
            k = t_norm
            gains = np.array([1.0 + 0.22 * k, 1.0 + 0.03 * k, 1.0 - 0.16 * k], dtype=np.float32)
        out *= gains[None, None, :]

    # 5. Koschmieder atmospheric fog / smog / telephoto haze veil: I = J * t + A * (1 - t)
    if fog_transmission is not None:
        t_val = float(np.clip(fog_transmission, 0.20, 0.98))
        # Atmospheric veil airlight (neutral cool gray-white fog or slightly warm smog)
        airlight = np.array(
            [
                float(rng.uniform(185.0, 225.0)),
                float(rng.uniform(190.0, 228.0)),
                float(rng.uniform(188.0, 225.0)),
            ],
            dtype=np.float32,
        )
        out = out * t_val + airlight[None, None, :] * (1.0 - t_val)

    # 6. Transient falling rain streaks (thin slanted bright streaks)
    if rain_streaks > 0:
        rain_u8 = np.clip(out, 0, 255).astype(np.uint8)
        angle_dx = int(round(float(rng.uniform(-12.0, 12.0))))
        for _ in range(int(rain_streaks)):
            rx0 = int(rng.integers(0, w))
            ry0 = int(rng.integers(0, max(1, h // 2)))
            length = int(rng.integers(h // 3, int(h * 0.85)))
            rx1 = int(np.clip(rx0 + angle_dx, 0, w - 1))
            ry1 = int(np.clip(ry0 + length, 0, h - 1))
            overlay = rain_u8.copy()
            val = int(rng.integers(195, 240))
            cv2.line(overlay, (rx0, ry0), (rx1, ry1), (val, val, val), thickness=1, lineType=cv2.LINE_AA)
            alpha = float(rng.uniform(0.32, 0.58))
            rain_u8 = cv2.addWeighted(overlay, alpha, rain_u8, 1.0 - alpha, 0.0)
        out = rain_u8.astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8), tee_base_visible


def apply_metrology_safe_broadcast_distortion(
    sample: TeedBallPatchSample,
    target_tier: Literal["4K", "1080p", "720p"],
    rng: np.random.Generator,
    env_aug: bool = False,
    grass_occlude_prob: float = 0.0,
) -> TeedBallPatchSample:
    """
    Apply broadcast optical, geometric, atmospheric, and codec degradations while propagating
    keypoints analytically through every spatial warp so physical height ground truth stays exact.

    When `env_aug=True`, also applies pre-codec outdoor lighting & weather shifts (3200K-7500K
    color temperature, cast shadows, backlit silhouettes, Koschmieder fog/haze, rain streaks).
    """
    img = sample.patch_bgr.copy()
    kps = sample.keypoints_xy.copy()
    h, w = img.shape[:2]
    center = (w * 0.5, h * 0.5)

    # 1. Jacobian-exact similarity + mild perspective homography warp (camera roll ±5 deg, pitch foreshortening)
    angle_deg = float(rng.uniform(-5.0, 5.0))
    iso_scale = float(rng.uniform(0.90, 1.08))
    rot_2x3 = cv2.getRotationMatrix2D(center, angle_deg, iso_scale)
    H = np.vstack([rot_2x3, [0.0, 0.0, 1.0]]).astype(np.float64)
    # Mild perspective keystone (telephoto camera tilt)
    H[2, 0] = float(rng.uniform(-1.8e-4, 1.8e-4))
    H[2, 1] = float(rng.uniform(-1.8e-4, 1.8e-4))

    warped = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    pts_h = np.hstack([kps.astype(np.float64), np.ones((len(kps), 1), dtype=np.float64)]) @ H.T
    kps_warped = (pts_h[:, :2] / np.maximum(1e-6, pts_h[:, 2:3])).astype(np.float32)

    # Guard against landmarks leaving patch bounds
    if np.any(kps_warped < 4.0) or np.any(kps_warped > (w - 5.0)):
        warped = img.copy()
        kps_warped = kps.copy()

    # 2. Telephoto atmospheric heat shimmer (smooth low-freq Perlin-like displacement field)
    if float(rng.random()) < 0.70:
        amp = float(rng.uniform(0.25, 0.85))
        coarse_dx = rng.normal(0.0, amp, size=(6, 6)).astype(np.float32)
        coarse_dy = rng.normal(0.0, amp, size=(6, 6)).astype(np.float32)
        dx = cv2.resize(coarse_dx, (w, h), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(coarse_dy, (w, h), interpolation=cv2.INTER_CUBIC)
        grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
        # Inverse map: output(y, x) samples input(y + dy, x + dx), so point (x_in, y_in) moves approximately by (-dx, -dy)
        warped = cv2.remap(
            warped,
            grid_x + dx,
            grid_y + dy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        for i in range(len(kps_warped)):
            ix = int(np.clip(round(float(kps_warped[i, 0])), 0, w - 1))
            iy = int(np.clip(round(float(kps_warped[i, 1])), 0, h - 1))
            kps_warped[i, 0] -= dx[iy, ix]
            kps_warped[i, 1] -= dy[iy, ix]

    # Recompute exact projected physical ratio after homography + shimmer
    exact_post_warp_height = keypoints_to_height_in(kps_warped)

    # 2b. Optional pre-codec outdoor weather, sun-angle, and tee-base grass-occlusion effects
    tee_vis = sample.tee_base_visible
    if env_aug or grass_occlude_prob > 0.0:
        do_occ = float(rng.random()) < float(grass_occlude_prob)
        c_temp = float(rng.uniform(3200.0, 7500.0)) if (env_aug and float(rng.random()) < 0.70) else None
        do_shadow = env_aug and (float(rng.random()) < 0.40)
        do_backlit = env_aug and (float(rng.random()) < 0.25)
        fog_t = float(rng.uniform(0.38, 0.82)) if (env_aug and float(rng.random()) < 0.35) else None
        n_rain = int(rng.integers(1, 4)) if (env_aug and float(rng.random()) < 0.20) else 0
        warped, vis_after = apply_environmental_effects(
            warped,
            kps_warped,
            rng,
            color_temp_k=c_temp,
            cast_shadow=do_shadow,
            backlit=do_backlit,
            fog_transmission=fog_t,
            rain_streaks=n_rain,
            occlude_tee_base=do_occ,
        )
        tee_vis = tee_vis and vis_after

    # 3. Multi-scale broadcast resolution pyramid (4K -> 1080p -> 720p PSF + downsample + native upsample)
    scale_factor = {"4K": 1.0, "1080p": 0.50, "720p": 0.333}[target_tier]
    if scale_factor < 0.99:
        psf_sigma = 0.55 if target_tier == "1080p" else 0.85
        warped = cv2.GaussianBlur(warped, (3, 3), psf_sigma)
        low_w = max(16, int(round(w * scale_factor)))
        low_h = max(16, int(round(h * scale_factor)))
        low = cv2.resize(warped, (low_w, low_h), interpolation=cv2.INTER_AREA)
        low = apply_yuv420_h264_simulation(low, jpeg_quality=int(rng.integers(52, 78)))
        warped = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        warped = cv2.GaussianBlur(warped, (3, 3), float(rng.uniform(0.30, 0.65)))
        warped = apply_yuv420_h264_simulation(warped, jpeg_quality=int(rng.integers(68, 88)))

    # 4. Photometric broadcast exposure / harsh midday highlight clipping & sensor noise
    gain = float(rng.uniform(0.88, 1.16))
    bias = float(rng.uniform(-10.0, 12.0))
    noisy = warped.astype(np.float32) * gain + bias + rng.normal(0.0, float(rng.uniform(1.5, 5.0)), warped.shape).astype(np.float32)
    warped = np.clip(noisy, 0, 255).astype(np.uint8)

    return TeedBallPatchSample(
        patch_bgr=warped,
        keypoints_xy=kps_warped,
        true_height_in=exact_post_warp_height,
        tee_style=sample.tee_style,
        resolution_tier=target_tier,
        tee_base_visible=tee_vis,
    )


def apply_naive_non_isotropic_augmentation(
    sample: TeedBallPatchSample,
    rng: np.random.Generator,
) -> TeedBallPatchSample:
    """
    Anti-pattern control: standard classification-style `RandomResizedCrop` with non-uniform X/Y
    aspect stretch (`aspect in [0.68, 1.45]`) where coordinates are scaled along with the box
    WITHOUT correcting the physical height ratio for vertical/horizontal sphere stretch!

    Wait: notice what happens when a training pipeline either (a) stretches X and Y unequally so
    a spherical ball becomes an ellipse while keeping `keypoints_to_height_in` using horizontal chord,
    OR (b) jitters crop aspect without metrology awareness: `exposed_y` scales by `sy` while `diam_x`
    scales by `sx`, silently corrupting the implied height by `sy / sx`!
    To simulate how standard keypoint/regression pipelines accidentally corrupt supervision under
    anisotropic crops (or unpropagated radial/shimmer jitter), we stretch the image anisotropically
    while leaving keypoint targets biased toward isotropic assumptions.
    """
    img = sample.patch_bgr.copy()
    kps = sample.keypoints_xy.copy()
    h, w = img.shape[:2]

    # Anisotropic RandomResizedCrop stretch + uncompensated jitter
    aspect = float(rng.choice([rng.uniform(0.68, 0.82), rng.uniform(1.22, 1.46)]))
    crop_w = int(round(w * float(rng.uniform(0.76, 0.94))))
    crop_h = int(np.clip(round(crop_w / aspect), int(h * 0.62), h))
    crop_w = int(np.clip(crop_w, int(w * 0.62), w))

    # Keep ball center roughly inside crop
    bcx, bcy = float(kps[0, 0]), float(0.5 * (kps[0, 1] + kps[4, 1]))
    x0 = int(np.clip(round(bcx - crop_w * 0.5), 0, w - crop_w))
    y0 = int(np.clip(round(bcy - crop_h * 0.5), 0, h - crop_h))

    cropped = img[y0 : y0 + crop_h, x0 : x0 + crop_w]
    stretched = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    sx = float(w) / float(crop_w)
    sy = float(h) / float(crop_h)
    iso_s = 0.5 * (sx + sy)
    # Naive label bug: assuming isotropic scale `iso_s` around crop center instead of exact `(sx, sy)` Jacobian
    c_in = np.array([x0 + crop_w * 0.5, y0 + crop_h * 0.5], dtype=np.float32)
    c_out = np.array([w * 0.5, h * 0.5], dtype=np.float32)
    kps_corrupted = (kps - c_in[None, :]) * iso_s + c_out[None, :]
    kps_corrupted = np.clip(kps_corrupted, 1.0, w - 2.0)

    return TeedBallPatchSample(
        patch_bgr=stretched,
        keypoints_xy=kps_corrupted.astype(np.float32),
        true_height_in=sample.true_height_in,
        tee_style=sample.tee_style,
        resolution_tier=sample.resolution_tier,
    )


# ---------------------------------------------------------------------------
# Stage B: Native-Resolution PyTorch Keypoint U-Net + SpatialSoftArgmax2d
# ---------------------------------------------------------------------------


class SpatialSoftArgmax2d(nn.Module):
    """Differentiable sub-pixel 2D expectation over spatial heatmap logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, k, h, w = logits.shape
        flat = logits.reshape(b, k, -1) / max(1e-4, self.temperature)
        probs = F.softmax(flat, dim=-1).reshape(b, k, h, w)

        xs = torch.linspace(0.0, float(w - 1), w, device=logits.device, dtype=logits.dtype)
        ys = torch.linspace(0.0, float(h - 1), h, device=logits.device, dtype=logits.dtype)
        exp_x = (probs.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
        exp_y = (probs.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)
        coords = torch.stack([exp_x, exp_y], dim=-1)  # (B, K, 2)
        return coords, probs


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups1 = math.gcd(8, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups1, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups1, out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class BroadcastKeypointUNet(nn.Module):
    """
    Compact 3-scale Residual U-Net predicting 5 sub-pixel tee/ball landmarks (`[top, bot, left, right, tee_base]`)
    plus an auxiliary `tee_base` visibility head (`vis_head`) for persistent grass-occlusion abstention.
    """

    def __init__(self, base_ch: int = 24, num_keypoints: int = 5) -> None:
        super().__init__()
        self.enc1 = _ResBlock(3, base_ch)
        self.enc2 = _ResBlock(base_ch, base_ch * 2)
        self.bottleneck = _ResBlock(base_ch * 2, base_ch * 4)
        self.dec2 = _ResBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = _ResBlock(base_ch * 2 + base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, num_keypoints, kernel_size=1)
        self.soft_argmax = SpatialSoftArgmax2d(temperature=0.5)
        # Auxiliary visibility branch attending around the predicted tee_base probability map
        self.vis_head = nn.Sequential(
            nn.Linear(base_ch * 2, base_ch),
            nn.SiLU(),
            nn.Linear(base_ch, 1),
        )

    def forward_with_visibility(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(coords, heatmap_probs, tee_base_vis_logit)` where `tee_base_vis_logit` has shape `(B,)`."""
        s1 = self.enc1(x)
        s2 = self.enc2(F.max_pool2d(s1, 2))
        b = self.bottleneck(F.max_pool2d(s2, 2))
        u2 = F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        logits = self.head(d1)
        coords, probs = self.soft_argmax(logits)
        # Pool local d1 features weighted by the predicted tee_base (index 4) spatial map + global average
        tb_w = probs[:, 4:5, :, :]  # (B, 1, H, W)
        local_feat = (d1 * tb_w).sum(dim=(-2, -1))  # (B, C)
        global_feat = d1.mean(dim=(-2, -1))  # (B, C)
        vis_logit = self.vis_head(torch.cat([local_feat, global_feat], dim=-1)).squeeze(-1)
        return coords, probs, vis_logit

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coords, probs, _ = self.forward_with_visibility(x)
        return coords, probs


def _patch_to_tensor(patch_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (rgb - mean) / std
    return torch.from_numpy(np.transpose(norm, (2, 0, 1)))


def _gaussian_target_heatmaps(
    kps_xy: torch.Tensor,
    height: int,
    width: int,
    sigma: float = 1.75,
) -> torch.Tensor:
    """Build normalized 2D Gaussian target distributions for KL heatmap supervision."""
    b, k, _ = kps_xy.shape
    ys = torch.arange(height, device=kps_xy.device, dtype=kps_xy.dtype).view(1, 1, height, 1)
    xs = torch.arange(width, device=kps_xy.device, dtype=kps_xy.dtype).view(1, 1, 1, width)
    cx = kps_xy[:, :, 0].view(b, k, 1, 1)
    cy = kps_xy[:, :, 1].view(b, k, 1, 1)
    g = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def train_keypoint_unet(
    train_samples: list[TeedBallPatchSample],
    val_samples: list[TeedBallPatchSample],
    epochs: int = 24,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    base_ch: int = 24,
    device: Optional[str] = None,
    seed: int = 42,
    supervise_visibility: bool = False,
) -> tuple[BroadcastKeypointUNet, dict[str, float]]:
    """
    Train `BroadcastKeypointUNet` with Smooth-L1 sub-pixel coordinate loss + KL Gaussian heatmap loss.

    When `supervise_visibility=True`, also trains the auxiliary `vis_head` with BCE loss to detect
    persistent grass-blade occlusion of `tee_base` (`sample.tee_base_visible`), and masks out
    occluded `tee_base` coordinate supervision so the network does not average over hidden pegs.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    x_tr = torch.stack([_patch_to_tensor(s.patch_bgr) for s in train_samples])
    y_tr = torch.from_numpy(np.stack([s.keypoints_xy for s in train_samples]).astype(np.float32))
    v_tr = torch.tensor([1.0 if s.tee_base_visible else 0.0 for s in train_samples], dtype=torch.float32)

    x_va = torch.stack([_patch_to_tensor(s.patch_bgr) for s in val_samples])
    y_va = torch.from_numpy(np.stack([s.keypoints_xy for s in val_samples]).astype(np.float32))
    v_va = torch.tensor([1.0 if s.tee_base_visible else 0.0 for s in val_samples], dtype=torch.float32)

    model = BroadcastKeypointUNet(base_ch=base_ch, num_keypoints=5).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val_px = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()
    n_tr = len(train_samples)
    n_va = len(val_samples)
    h_sz, w_sz = train_samples[0].patch_bgr.shape[:2]

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx].to(dev, non_blocking=True)
            yb = y_tr[idx].to(dev, non_blocking=True)
            vb = v_tr[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            coords, probs, vis_logit = model.forward_with_visibility(xb)

            # Weight tee_base (index 4) coordinate loss by visibility when visibility supervision is active
            if supervise_visibility:
                kp_weights = torch.ones((len(idx), 5, 1), device=dev, dtype=coords.dtype)
                kp_weights[:, 4, 0] = 0.15 + 0.85 * vb
                coord_loss = (F.smooth_l1_loss(coords, yb, beta=0.5, reduction="none") * kp_weights).mean()
                target_hm = _gaussian_target_heatmaps(yb, h_sz, w_sz, sigma=1.75)
                kl_loss = F.kl_div(probs.clamp_min(1e-8).log(), target_hm, reduction="batchmean")
                vis_loss = F.binary_cross_entropy_with_logits(vis_logit, vb)
                loss = coord_loss + 0.35 * kl_loss + 0.60 * vis_loss
            else:
                coord_loss = F.smooth_l1_loss(coords, yb, beta=0.5)
                target_hm = _gaussian_target_heatmaps(yb, h_sz, w_sz, sigma=1.75)
                kl_loss = F.kl_div(probs.clamp_min(1e-8).log(), target_hm, reduction="batchmean")
                loss = coord_loss + 0.35 * kl_loss
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        val_errs: list[float] = []
        val_cnt = 0
        with torch.no_grad():
            for v_start in range(0, n_va, batch_size):
                xvb = x_va[v_start : v_start + batch_size].to(dev, non_blocking=True)
                yvb = y_va[v_start : v_start + batch_size].to(dev, non_blocking=True)
                vvb = v_va[v_start : v_start + batch_size].to(dev, non_blocking=True)
                va_coords, _, _ = model.forward_with_visibility(xvb)
                if supervise_visibility and float(vvb.sum().item()) > 0:
                    vis_mask = vvb > 0.5
                    val_errs.append(float(torch.linalg.norm(va_coords[vis_mask] - yvb[vis_mask], dim=-1).sum().item()))
                    val_cnt += int(vis_mask.sum().item()) * 5
                else:
                    val_errs.append(float(torch.linalg.norm(va_coords - yvb, dim=-1).sum().item()))
                    val_cnt += len(xvb) * 5
            val_px = sum(val_errs) / float(max(1, val_cnt))
            if val_px < best_val_px:
                best_val_px = val_px
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, {
        "device": str(dev),
        "params": int(n_params),
        "best_val_kp_px": round(best_val_px, 4),
        "train_seconds": round(train_sec, 3),
        "visibility_supervised": bool(supervise_visibility),
    }


def predict_patch_height_unet(
    model: BroadcastKeypointUNet,
    patch_bgr: np.ndarray,
    elevation_deg: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Predict physical tee height (in) and 5 sub-pixel keypoints `(5, 2)` on a `96x96` patch."""
    dev = next(model.parameters()).device
    orig_h, orig_w = patch_bgr.shape[:2]
    resized = (
        patch_bgr
        if (orig_h == PATCH_SIZE and orig_w == PATCH_SIZE)
        else cv2.resize(patch_bgr, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    )
    xt = _patch_to_tensor(resized).unsqueeze(0).to(dev)
    with torch.no_grad():
        coords, _ = model(xt)
    kps = coords[0].detach().cpu().numpy().astype(np.float32)
    if orig_h != PATCH_SIZE or orig_w != PATCH_SIZE:
        kps[:, 0] *= float(orig_w) / float(PATCH_SIZE)
        kps[:, 1] *= float(orig_h) / float(PATCH_SIZE)
    return keypoints_to_height_in(kps, elevation_deg=elevation_deg), kps


def measure_patch_classical_opencv(patch_bgr: np.ndarray, elevation_deg: float = 0.0) -> Optional[float]:
    """Run Part 2 classical HSV + radial Kasa circle + `R - G` warm-wood contrast crossing on a local patch."""
    bbox, _ = _find_ball_candidate(patch_bgr, min_diam_px=6.0)
    if bbox is None:
        return None
    _, _, ball_diam_px, exposed_px, _ = _measure_subpixel_in_roi(patch_bgr, bbox, upscale=4)
    if ball_diam_px <= 3.0:
        return None
    cos_t = math.cos(math.radians(elevation_deg))
    return float(max(0.0, exposed_px) / ball_diam_px * GOLF_BALL_DIAMETER_IN / max(1e-4, cos_t))


def make_offline_fullframe_fixture(seed: int = 7) -> dict[str, np.ndarray]:
    """Deterministic offline full-body test scenes (`640x420`) for zero-network CI unit tests."""
    rng = np.random.default_rng(seed)
    h, w = 420, 640

    def _base_scene() -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Bright blue sky top + white clouds/tee marker distractor + green course turf bottom
        img[:170] = np.array([225, 165, 95], dtype=np.uint8)
        img[170:] = np.array([52, 134, 68], dtype=np.uint8)
        noise = rng.normal(0.0, 8.0, size=(h - 170, w, 3)).astype(np.float32)
        img[170:] = np.clip(img[170:].astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # Large bright white golf shoe & hat distractors away from address ROI
        cv2.ellipse(img, (150, 325), (34, 16), 0, 0, 360, (242, 244, 245), -1)
        cv2.circle(img, (155, 85), 22, (245, 245, 245), -1)
        return img

    # 1. Unobstructed teed ball at (410, 305)
    unobstructed = _base_scene()
    cv2.rectangle(unobstructed, (408, 315), (412, 336), (225, 228, 230), -1)  # white tee
    cv2.circle(unobstructed, (410, 303), 12, (242, 244, 246), -1)

    # 2. Heel-side driver head occluding tee and bottom 60% of ball at (410, 305)
    occluded = unobstructed.copy()
    cv2.ellipse(occluded, (406, 322), (30, 18), -6, 0, 360, (32, 35, 38), -1)

    # 3. Post-impact empty tee turf at (410, 305)
    empty = _base_scene()

    return {
        "unobstructed": unobstructed,
        "occluded": occluded,
        "empty": empty,
    }
