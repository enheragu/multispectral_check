"""Blur/motion quality metrics and the auto-marking rule, plus the thread-pool tasks that measure them.

The metrics (measure_quality) and the classification (classify_quality) are shared by the GUI
sweep (QualityScanManager) and the workspace sweep (DatasetSession.run_quality_sweep).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QThreadPool

from backend.services.image_source import ImageSource
from backend.services.pair_channel_task import PairChannelController, PairChannelTask
from common.reasons import REASON_BLURRY, REASON_MOTION
from config import get_config

@dataclass
class QualityMetrics:
    laplacian_var: Optional[float]
    anisotropy: Optional[float]


@dataclass
class QualityRecord:
    """The metrics of both channels of one base."""
    base: str
    lwir: QualityMetrics
    visible: QualityMetrics


class QualityTask(PairChannelTask):
    """The blur/motion metrics of both images of one base."""

    def _compute(self, channel: str) -> QualityMetrics:
        return measure_quality(self.source, self.base, channel)


def measure_quality(source: ImageSource, base: str, channel: str) -> QualityMetrics:
    """Sharpness (Laplacian variance) and gradient anisotropy of the image of base in a channel.

    The image is read through source.read_image, in its stored orientation (EXIF orientation
    ignored), so the gradient directions match the image the viewer shows. A missing image (a
    missing pair) gives (None, None). An image that exists but cannot be decoded raises
    ValueError, so the sweep reports that image as failed instead of recording itself as complete.
    """
    if source.get_image_path(base, channel) is None:
        return QualityMetrics(None, None)
    img = source.read_image(base, channel, gray=True)
    if img is None:
        raise ValueError(f"cannot decode the {channel} image of {base}")
    if img.size == 0:
        return QualityMetrics(None, None)
    lap = cv2.Laplacian(img, cv2.CV_64F)
    lap_var = float(lap.var()) if lap.size else None
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mean_gx = float(np.mean(np.abs(gx))) if gx.size else 0.0
    mean_gy = float(np.mean(np.abs(gy))) if gy.size else 0.0
    lo = min(mean_gx, mean_gy)
    hi = max(mean_gx, mean_gy)
    ratio = hi / (lo + 1e-6) if hi > 0.0 else None
    return QualityMetrics(lap_var, ratio)


def _median_and_sigma(values: Sequence[float]) -> Tuple[float, float]:
    """Median and robust sigma (1.4826 * MAD) of values."""
    arr = np.array(values, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return med, (1.4826 * mad if mad > 0 else 0.0)


def blur_threshold(values: Sequence[float]) -> Optional[float]:
    """Laplacian variance at or below which an image is blurry; None below the minimum sample count."""
    cfg = get_config()
    if len(values) < cfg.quality_sweep_min_samples:
        return None
    med, sigma = _median_and_sigma(values)
    # Blurry only if BOTH a statistical outlier (median - k*sigma) and a clear
    # relative drop in sharpness (<= rel_cap * median). The relative cap avoids
    # marking the bottom of a uniformly-OK distribution as "blurry".
    thr = med - cfg.quality_blur_k_mad * sigma
    thr = min(thr, med * cfg.quality_blur_rel_cap)
    return max(thr, 0.0)


def motion_threshold(values: Sequence[float]) -> Optional[float]:
    """Anisotropy at or above which an image is a motion candidate; None below the minimum sample count."""
    cfg = get_config()
    if len(values) < cfg.quality_sweep_min_samples:
        return None
    med, sigma = _median_and_sigma(values)
    thr = med + cfg.quality_motion_k_mad * sigma
    return max(thr, cfg.quality_motion_floor)


def classify_quality(records: Sequence[QualityRecord]) -> Dict[str, str]:
    """Return {base: REASON_BLURRY | REASON_MOTION} for the records that are blur/motion candidates.

    Thresholds are computed per channel over all the records (blur_threshold, motion_threshold).
    Motion wins over blur, in either channel.
    """
    lap_values: Dict[str, List[float]] = {"lwir": [], "visible": []}
    aniso_values: Dict[str, List[float]] = {"lwir": [], "visible": []}
    for rec in records:
        for channel, metrics in (("lwir", rec.lwir), ("visible", rec.visible)):
            if metrics.laplacian_var is not None:
                lap_values[channel].append(metrics.laplacian_var)
            if metrics.anisotropy is not None:
                aniso_values[channel].append(metrics.anisotropy)
    # Median sharpness per channel gates motion: a sharp scene can be naturally
    # anisotropic (horizon, road) without any motion blur, so motion candidates
    # must also be at-or-below typical sharpness.
    min_samples = get_config().quality_sweep_min_samples
    lap_median = {
        ch: (float(np.median(vals)) if len(vals) >= min_samples else None)
        for ch, vals in lap_values.items()
    }
    blur_thr = {ch: blur_threshold(vals) for ch, vals in lap_values.items()}
    motion_thr = {ch: motion_threshold(vals) for ch, vals in aniso_values.items()}

    reasons: Dict[str, str] = {}
    for rec in records:
        reason = None
        for channel, metrics in (("visible", rec.visible), ("lwir", rec.lwir)):
            lap = metrics.laplacian_var
            if lap is None:
                continue
            aniso = metrics.anisotropy
            med_lap = lap_median[channel]
            is_blur = blur_thr[channel] is not None and lap <= blur_thr[channel]
            is_motion = (
                motion_thr[channel] is not None
                and aniso is not None
                and aniso >= motion_thr[channel]
                and med_lap is not None
                and lap <= med_lap
            )
            if is_motion:
                reason = REASON_MOTION
                break
            if is_blur and reason is None:
                reason = REASON_BLURRY
        if reason:
            reasons[rec.base] = reason
    return reasons


class QualityController(PairChannelController):
    """Controller for quality scan tasks (itemReady carries the two QualityMetrics)."""

    task_class = QualityTask

    def __init__(self, thread_pool: Optional[QThreadPool] = None) -> None:
        super().__init__(thread_pool, max_concurrent=4)
