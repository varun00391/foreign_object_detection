"""Global anomaly score from raw maps; z-norm reserved for multi-branch fusion."""

from __future__ import annotations

import torch


def z_normalize_map(m: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Spatial map → zero mean, unit std (per image)."""
    flat = m.reshape(-1)
    mean = flat.mean()
    std = flat.std().clamp_min(eps)
    return (m - mean) / std


def anomaly_global_score(raw_knn_map: torch.Tensor, top_fraction: float = 0.02) -> float:
    """
    Scalar score from raw PatchCore k-NN distance map (no per-image z-norm).

    Mean of the largest k values, k = max(3, ceil(n * top_fraction)). Avoids relying on
    a single pixel and avoids z-normalization, which can inflate scores on uniform
    normal maps (tiny std) and hide defects on mixed maps.
    """
    flat = raw_knn_map.reshape(-1).float()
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
    """Combine two z-normalized branch maps (reserved for optional second branch later)."""
    za = z_normalize_map(map_a.float())
    zb = z_normalize_map(map_b.float())
    wsum = weight_a + weight_b
    if wsum <= 0:
        wsum = 1.0
    return (weight_a * za + weight_b * zb) / wsum


def global_score(score_map: torch.Tensor) -> float:
    """Scalar for thresholding (max over spatial locations)."""
    return float(score_map.max().cpu())
