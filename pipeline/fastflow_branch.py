"""FastFlow: train normalizing flow on normal features; inference = per-pixel NLL map."""

from __future__ import annotations

import torch
import torch.nn as nn

from pipeline.fastflow_model import FastFlow2D


class FastFlowBranch(nn.Module):
    def __init__(self, in_channels: int, n_steps: int = 8, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.flow = FastFlow2D(in_channels, n_steps=n_steps).to(device)

    def score_map(self, feat: torch.Tensor) -> torch.Tensor:
        self.eval()
        feat = feat.to(self.device)
        with torch.no_grad():
            z, log_det = self.flow(feat, reverse=False)
        nll = 0.5 * (z**2).sum(dim=1) - log_det
        return nll.squeeze(0)

    def train_step(self, feat: torch.Tensor, optimizer) -> float:
        self.train()
        feat = feat.to(self.device)
        z, log_det = self.flow(feat, reverse=False)
        loss = (0.5 * (z**2).sum(dim=1) - log_det).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu())
