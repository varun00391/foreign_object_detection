"""2D coupling-stack normalizing flow (FastFlow-style): NLL per spatial location."""

from __future__ import annotations

import torch
from torch import nn


class ConvSubnet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mid_mult: int = 2):
        super().__init__()
        mid = max(in_channels * mid_mult, 32)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_channels * 2, 3, padding=1),
        )

    def forward(self, x):
        out = self.net(x)
        c = out.shape[1] // 2
        s, t = out[:, :c], out[:, c:]
        return s, t


class CouplingLayer(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.in_channels = channels
        self.c_half = channels // 2
        self.subnet = ConvSubnet(self.c_half, self.c_half)

    def forward(self, x, reverse: bool = False):
        a, b = x[:, : self.c_half], x[:, self.c_half :]
        s, t = self.subnet(a)
        s = s.clamp(-5.0, 5.0)
        if reverse:
            z_b = (b - t) * torch.exp(-s)
            z_a = a
            log_det = -s.sum(dim=1)
        else:
            z_b = b * torch.exp(s) + t
            z_a = a
            log_det = s.sum(dim=1)
        z = torch.cat([z_a, z_b], dim=1)
        return z, log_det


class FastFlow2D(nn.Module):
    def __init__(self, in_channels: int, n_steps: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.steps = nn.ModuleList([CouplingLayer(in_channels) for _ in range(n_steps)])

    def forward(self, x, reverse: bool = False):
        log_det_total: torch.Tensor | None = None
        out = x
        step_list = list(reversed(self.steps)) if reverse else list(self.steps)
        for i, step in enumerate(step_list):
            if i > 0:
                out = torch.cat([out[:, self.in_channels // 2 :], out[:, : self.in_channels // 2]], dim=1)
            out, log_det = step(out, reverse=reverse)
            log_det_total = log_det if log_det_total is None else log_det_total + log_det
        if len(step_list) % 2 == 1:
            out = torch.cat([out[:, self.in_channels // 2 :], out[:, : self.in_channels // 2]], dim=1)
        return out, log_det_total
