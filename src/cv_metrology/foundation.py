"""Foundation vision (CLIP ViT-B/32 ONNX) zero-shot triage, zero-label distillation & coarse-box resilience."""

from __future__ import annotations

import time
from typing import Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv_metrology.geometry import GOLF_BALL_DIAMETER_IN, estimate_height_from_reference
from cv_metrology.pipeline import _measure_subpixel_in_roi


CAMERA_ANGLE_KEYS: list[str] = ["wide_pre", "tee_closeup", "sky_tracer"]

CAMERA_ANGLE_PROMPTS: dict[str, str] = {
    "wide_pre": "golf course fairway landscape with horizon",
    "tee_closeup": "white ball on a wooden golf tee on green grass",
    "sky_tracer": "blue sky with a small white dot",
}

VERBOSE_CAMERA_ANGLE_PROMPTS: dict[str, str] = {
    "wide_pre": "a wide outdoor landscape shot with sky horizon, distant green fairway, and a dark broadcast scoreboard bar at the bottom",
    "tee_closeup": "a close-up photo of a white golf ball resting on a wooden tee over green grass turf",
    "sky_tracer": "a solid bright blue sky gradient with a tiny white ball flying high above a thin dark horizon line",
}


def compute_ece_10bin(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label 10-bin Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    accs = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive scalar temperature T minimizing NLL on validation logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)

    def _nll(temp: float) -> float:
        scaled = z / temp
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]))

    res = minimize_scalar(_nll, bounds=(0.05, 15.0), method="bounded")
    return float(res.x)


def extract_compact_frame_features(image_bgr: np.ndarray) -> np.ndarray:
    """
    Fast (<0.5 ms CPU) 44-dim handcrafted visual feature vector for distilled frame triage.

    Encodes upper/lower-half color histograms, sky-blue vs turf-green fractions, center white
    ball-candidate prominence, bottom scorebug darkness, Laplacian sharpness & Sobel edge density.
    """
    small = cv2.resize(image_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    h_mid = small.shape[0] // 2
    upper = hsv[:h_mid, :, :]
    lower = hsv[h_mid:, :, :]

    # Normalized 12-bin hue + 4-bin saturation histograms for upper & lower halves (32 dims)
    uh = cv2.calcHist([upper], [0], None, [12], [0, 180]).ravel()
    us = cv2.calcHist([upper], [1], None, [4], [0, 256]).ravel()
    lh = cv2.calcHist([lower], [0], None, [12], [0, 180]).ravel()
    ls = cv2.calcHist([lower], [1], None, [4], [0, 256]).ravel()
    uh = uh / max(1.0, uh.sum())
    us = us / max(1.0, us.sum())
    lh = lh / max(1.0, lh.sum())
    ls = ls / max(1.0, ls.sum())

    # Semantic color fractions (blue sky vs green turf vs bright white center)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sky_upper = float(np.mean((h_ch[:h_mid] >= 85) & (h_ch[:h_mid] <= 130) & (s_ch[:h_mid] >= 45)))
    sky_lower = float(np.mean((h_ch[h_mid:] >= 85) & (h_ch[h_mid:] <= 130) & (s_ch[h_mid:] >= 45)))
    turf_upper = float(np.mean((h_ch[:h_mid] >= 35) & (h_ch[:h_mid] <= 85) & (s_ch[:h_mid] >= 40)))
    turf_lower = float(np.mean((h_ch[h_mid:] >= 35) & (h_ch[h_mid:] <= 85) & (s_ch[h_mid:] >= 40)))

    # Center patch (where tee close-up ball lives)
    cy0, cy1 = int(90 * 0.25), int(90 * 0.65)
    cx0, cx1 = int(160 * 0.35), int(160 * 0.65)
    center_white = float(np.mean((s_ch[cy0:cy1, cx0:cx1] < 65) & (v_ch[cy0:cy1, cx0:cx1] > 145)))
    center_v_mean = float(np.mean(v_ch[cy0:cy1, cx0:cx1]) / 255.0)
    center_v_std = float(np.std(v_ch[cy0:cy1, cx0:cx1]) / 255.0)

    # Bottom-left dark scorebug bar indicator
    bl = gray[int(90 * 0.84) : int(90 * 0.94), int(160 * 0.04) : int(160 * 0.42)]
    bl_mean = float(np.mean(bl) / 255.0)
    bl_dark_frac = float(np.mean(bl < 60.0))

    # Global sharpness & gradient energy
    lap_var = float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_density = float(np.mean(np.hypot(gx, gy) > 25.0))
    mean_v = float(np.mean(v_ch) / 255.0)

    scalars = np.array(
        [
            sky_upper, sky_lower, turf_upper, turf_lower,
            center_white, center_v_mean, center_v_std,
            bl_mean, bl_dark_frac, lap_var, edge_density, mean_v,
        ],
        dtype=np.float32,
    )
    return np.concatenate([uh, us, lh, ls, scalars]).astype(np.float32)


class ClipZeroShotTriager:
    """Zero-shot ONNX CLIP ViT-B/32 frame triager using FastEmbed on CPU."""

    def __init__(
        self,
        prompts: dict[str, str] | None = None,
        vision_model: str = "Qdrant/clip-ViT-B-32-vision",
        text_model: str = "Qdrant/clip-ViT-B-32-text",
        default_tau: float = 0.05,
    ) -> None:
        from fastembed import ImageEmbedding, TextEmbedding

        self.prompts = prompts or CAMERA_ANGLE_PROMPTS
        self.class_keys = list(self.prompts.keys())
        self.default_tau = default_tau
        self._img_model = ImageEmbedding(model_name=vision_model)
        self._txt_model = TextEmbedding(model_name=text_model)

        txt_vecs = list(self._txt_model.embed([self.prompts[k] for k in self.class_keys]))
        t_arr = np.asarray(txt_vecs, dtype=np.float64)
        self._text_mat = t_arr / np.clip(np.linalg.norm(t_arr, axis=1, keepdims=True), 1e-12, None)

    def predict_logits_and_latency(
        self,
        frames_bgr: Sequence[np.ndarray],
        measure_single: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (logits [N, K], per_frame_latency_ms [N])."""
        pil_imgs = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in frames_bgr]
        if measure_single:
            emb_rows: list[np.ndarray] = []
            latencies: list[float] = []
            for p_img in pil_imgs:
                t0 = time.perf_counter()
                vec = list(self._img_model.embed([p_img]))[0]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                emb_rows.append(np.asarray(vec, dtype=np.float64))
                latencies.append(dt_ms)
            i_arr = np.vstack(emb_rows)
            lat_arr = np.asarray(latencies, dtype=np.float64)
        else:
            t0 = time.perf_counter()
            i_arr = np.asarray(list(self._img_model.embed(pil_imgs, batch_size=16)), dtype=np.float64)
            dt_per = ((time.perf_counter() - t0) * 1000.0) / max(1, len(pil_imgs))
            lat_arr = np.full(len(pil_imgs), dt_per, dtype=np.float64)

        i_norm = i_arr / np.clip(np.linalg.norm(i_arr, axis=1, keepdims=True), 1e-12, None)
        logits = (i_norm @ self._text_mat.T) / self.default_tau
        return logits, lat_arr

    def predict_proba(
        self,
        frames_bgr: Sequence[np.ndarray],
        temperature: float = 1.0,
        measure_single: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits, lat_ms = self.predict_logits_and_latency(frames_bgr, measure_single=measure_single)
        probs = softmax(logits / temperature, axis=1)
        return probs, logits, lat_ms


class DistilledFrameTriager:
    """Compact CPU student classifier trained on CLIP pseudo-labels (or supervised labels)."""

    def __init__(self, class_keys: list[str] | None = None, c_reg: float = 2.0) -> None:
        self.class_keys = class_keys or list(CAMERA_ANGLE_KEYS)
        self.pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_reg, max_iter=1000, random_state=42)),
            ]
        )

    def fit_images(self, frames_bgr: Sequence[np.ndarray], y_labels: np.ndarray) -> DistilledFrameTriager:
        x_mat = np.vstack([extract_compact_frame_features(img) for img in frames_bgr])
        self.pipe.fit(x_mat, np.asarray(y_labels, dtype=np.int64))
        return self

    def predict_proba_and_latency(
        self,
        frames_bgr: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        clf = self.pipe.named_steps["clf"]
        n_classes = len(self.class_keys)
        probs_rows: list[np.ndarray] = []
        lat_ms: list[float] = []
        for img in frames_bgr:
            t0 = time.perf_counter()
            feat = extract_compact_frame_features(img).reshape(1, -1)
            raw_p = self.pipe.predict_proba(feat)[0]
            full_p = np.zeros(n_classes, dtype=np.float64)
            for col_i, cls_id in enumerate(clf.classes_):
                full_p[int(cls_id)] = float(raw_p[col_i])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            probs_rows.append(full_p)
            lat_ms.append(dt_ms)
        return np.vstack(probs_rows), np.asarray(lat_ms, dtype=np.float64)


def measure_direct_from_box(
    ball_bbox: tuple[float, float, float, float],
    tee_bottom_y_px: float,
    elevation_deg: float,
) -> float:
    """Direct physical height from coarse bounding-box coordinates (VLM / patch-grid analog)."""
    _, by, _, bh = ball_bbox
    ref_d = max(1.0, float(bh))
    exposed_px = max(0.0, float(tee_bottom_y_px) - (float(by) + ref_d))
    est = estimate_height_from_reference(
        exposed_px=exposed_px,
        ref_diam_px=ref_d,
        ref_diam_in=GOLF_BALL_DIAMETER_IN,
        elevation_deg=elevation_deg,
    )
    return float(est.height_in)


def measure_refined_from_noisy_box(
    image_bgr: np.ndarray,
    noisy_ball_bbox: tuple[int, int, int, int],
    elevation_deg: float,
    upscale: int = 4,
) -> float:
    """Hand the exact same noisy coarse box to Stage 3 sub-pixel localizer as a padded ROI."""
    _, _, diam_px, exposed_px, _ = _measure_subpixel_in_roi(
        image_bgr=image_bgr,
        bbox=noisy_ball_bbox,
        upscale=upscale,
    )
    est = estimate_height_from_reference(
        exposed_px=exposed_px,
        ref_diam_px=max(1.0, diam_px),
        ref_diam_in=GOLF_BALL_DIAMETER_IN,
        elevation_deg=elevation_deg,
    )
    return float(est.height_in)
