"""Fused anomaly map → binary mask → connected components → bounding boxes (ROI coords)."""

from __future__ import annotations

import cv2
import numpy as np


def anomaly_map_to_bboxes(
    fused_map_hw: np.ndarray,
    global_score: float,
    threshold_score: float,
    sensitivity_percentile: float = 92.0,
    min_area: int = 120,
) -> list[tuple[int, int, int, int]]:
    """
    If global_score <= threshold, no boxes.
    Else threshold local map at adaptive percentile; morphology; CC stats → (x, y, w, h).
    """
    fused = np.asarray(fused_map_hw, dtype=np.float64)
    fused = np.nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0)

    if (
        fused.size == 0
        or not np.isfinite(global_score)
        or not np.isfinite(threshold_score)
        or not np.isfinite(sensitivity_percentile)
    ):
        return []

    if global_score <= threshold_score:
        return []

    margin = (global_score - threshold_score) / max(float(threshold_score), 1e-6)
    adaptive_pct = float(sensitivity_percentile) - float(margin) * 8.0
    adaptive_pct = float(np.clip(adaptive_pct, 65.0, 99.0))
    if not np.isfinite(adaptive_pct):
        adaptive_pct = 90.0
    adaptive_pct = float(np.clip(adaptive_pct, 0.0, 100.0))

    tv = np.percentile(fused, adaptive_pct)
    mask = (fused > tv).astype(np.uint8)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            boxes.append((x, y, bw, bh))
    return boxes


def draw_boxes_bgr(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    out = frame.copy()
    for (x, y, bw, bh) in boxes:
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thickness)
    return out


def fused_map_to_heatmap_overlay(
    roi_bgr: np.ndarray,
    fused_map_hw: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Resize fused map to ROI, normalize to [0,1], JET colormap, blend."""
    h, w = roi_bgr.shape[:2]
    m = cv2.resize(fused_map_hw.astype(np.float32), (w, h))
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(roi_bgr, 1.0 - alpha, heat, alpha, 0)
