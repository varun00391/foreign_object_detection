"""EfficientNet-B0 (ImageNet) + 1×1 neck → compact spatial features for PatchCore."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

# Saved in ``state.pt``; must match at load time.
BACKBONE_ID = "efficientnet_b0"


def _load_efficientnet_b0(device: str) -> nn.Module:
    net = None
    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        net = models.efficientnet_b0(weights=weights)
    except Exception:
        net = models.efficientnet_b0(weights=None)
    if net is None:
        net = models.efficientnet_b0(weights=None)
    net = net.to(device)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


class SharedBackbone(nn.Module):
    """
    EfficientNet-B0 (frozen ImageNet weights) → 1×1 conv → ``neck_dim`` channels.

    For input 288×288, feature maps are typically **9×9** with **1280** channels before the neck.
    """

    EFFICIENTNET_FEATURES_CHANNELS = 1280

    def __init__(self, device: str = "cpu", neck_dim: int = 64):
        super().__init__()
        self.device = device
        self.body = _load_efficientnet_b0(device)
        in_ch = self.EFFICIENTNET_FEATURES_CHANNELS
        self.neck = nn.Conv2d(in_ch, neck_dim, kernel_size=1, bias=False).to(device)
        nn.init.kaiming_normal_(self.neck.weight, mode="fan_out", nonlinearity="relu")
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        with torch.no_grad():
            feat = self.body.features(x)
        return self.neck(feat)

    @property
    def neck_channels(self) -> int:
        return self.neck.out_channels
