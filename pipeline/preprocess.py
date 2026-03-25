"""Industrial-style preprocessing: optional denoise → CLAHE → optional sharpen → resize → ImageNet normalize."""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PreprocessConfig:
    """
    Applied in order: bilateral (optional) → CLAHE → unsharp (optional) → resize → RGB → ImageNet norm.

    Defaults: CLAHE **on** for uneven conveyor lighting; bilateral/unsharp **off** (enable if needed).
    """

    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile: int = 8
    use_bilateral: bool = False
    bilateral_d: int = 7
    bilateral_sigma_color: float = 64.0
    bilateral_sigma_space: float = 64.0
    use_unsharp: bool = False
    unsharp_weight: float = 0.35
    unsharp_sigma: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PreprocessConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        merged = asdict(PreprocessConfig())
        for k, v in d.items():
            if k in names:
                merged[k] = v
        return cls(**merged)


def apply_clahe_bgr(
    bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile: int = 8,
) -> np.ndarray:
    """CLAHE on L channel (LAB) — improves local contrast without blowing global tone."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def apply_bilateral_bgr(
    bgr: np.ndarray,
    d: int = 7,
    sigma_color: float = 64.0,
    sigma_space: float = 64.0,
) -> np.ndarray:
    """Edge-preserving denoise (run before CLAHE on full-resolution ROI)."""
    d = int(d)
    if d % 2 == 0:
        d += 1
    d = max(3, min(d, 15))
    return cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)


def apply_unsharp_bgr(
    bgr: np.ndarray,
    weight: float = 0.35,
    sigma: float = 1.0,
) -> np.ndarray:
    """Mild unsharp mask: improves texture/edge clarity for the backbone."""
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = cv2.addWeighted(bgr, 1.0 + weight, blurred, -weight, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess_bgr_roi(bgr: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Run spatial preprocessing only (uint8 BGR in/out)."""
    out = bgr.copy()
    if config.use_bilateral:
        out = apply_bilateral_bgr(
            out,
            d=config.bilateral_d,
            sigma_color=config.bilateral_sigma_color,
            sigma_space=config.bilateral_sigma_space,
        )
    if config.use_clahe:
        out = apply_clahe_bgr(
            out,
            clip_limit=config.clahe_clip_limit,
            tile=config.clahe_tile,
        )
    if config.use_unsharp:
        out = apply_unsharp_bgr(
            out,
            weight=config.unsharp_weight,
            sigma=config.unsharp_sigma,
        )
    return out


def bgr_to_tensor(
    bgr: np.ndarray,
    size: int = 288,
    device: str = "cpu",
    config: PreprocessConfig | None = None,
    *,
    use_clahe: bool | None = None,
) -> torch.Tensor:
    """
    BGR uint8 ROI → float tensor [1, 3, H, W] with ImageNet normalization.

    Steps: config pipeline → RGB → resize (LANCZOS if downscaling, else BICUBIC) → scale to [0,1]
    → subtract ImageNet mean / divide by std.

    ``use_clahe`` overrides ``config.use_clahe`` when not None (backward compatibility).
    """
    cfg = config if config is not None else PreprocessConfig()
    if use_clahe is not None:
        cfg = dataclasses.replace(cfg, use_clahe=use_clahe)

    roi = preprocess_bgr_roi(bgr, cfg)
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    h0, w0 = rgb.shape[:2]
    try:
        lanczos = Image.Resampling.LANCZOS
        bicubic = Image.Resampling.BICUBIC
    except AttributeError:
        lanczos = Image.LANCZOS
        bicubic = Image.BICUBIC
    interp = lanczos if max(h0, w0) >= size else bicubic
    pil = Image.fromarray(rgb).resize((size, size), interp)
    arr = np.asarray(pil).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t.to(device)
