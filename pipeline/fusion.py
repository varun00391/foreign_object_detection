"""Global anomaly score from raw maps; z-norm reserved for multi-branch fusion."""

from __future__ import annotations

import torch


def z_normalize_map(m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Spatial map → zero mean, unit std (per image)."""
    flat = m.reshape(-1)
    mean = flat.mean()
    std = flat.std().clamp_min(eps)
    return (m - mean) / std


def anomaly_global_score(score_map: torch.Tensor, top_fraction: float = 0.02) -> float:
    """
    Scalar score from a per-pixel map (e.g. one branch normalized by calibration σ).

    Mean of the largest k values, k = max(3, ceil(n * top_fraction)). Branch maps should be
    scaled by fixed calibration statistics so scores stay comparable across images.
    """
    flat = torch.nan_to_num(score_map.reshape(-1).float(), nan=0.0, posinf=1e6, neginf=-1e6)
    n = flat.numel()
    if n == 0:
        return 0.0
    k = max(3, int(n * top_fraction + 0.999))
    k = min(k, n)
    topk = torch.topk(flat, k, largest=True).values
    return float(topk.mean())


def fuse_maps(
    map_a: torch.Tensor,
    map_b: torch.Tensor,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
) -> torch.Tensor:
    """Z-normalize each map, then weighted sum (legacy / visualization only)."""
    za = z_normalize_map(map_a.float())
    zb = z_normalize_map(map_b.float())
    wsum = weight_a + weight_b
    if wsum <= 0:
        wsum = 1.0
    return (weight_a * za + weight_b * zb) / wsum


def fuse_maps_scaled(
    map_a: torch.Tensor,
    map_b: torch.Tensor,
    scale_a: float,
    scale_b: float,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Divide each raw branch map by a **fixed** scale (from normal calibration stats), then
    weighted average. Keeps cross-image comparability for ``anomaly_global_score``; avoids
    per-image z-norm which collapses global score range across frames.
    """
    sa = max(float(scale_a), eps)
    sb = max(float(scale_b), eps)
    na = map_a.float() / sa
    nb = map_b.float() / sb
    wsum = weight_a + weight_b
    if wsum <= 1e-12:
        return 0.5 * (na + nb)
    return (weight_a * na + weight_b * nb) / wsum


def global_score(score_map: torch.Tensor) -> float:
    """Scalar for thresholding (max over spatial locations)."""
    return float(score_map.max().cpu())
