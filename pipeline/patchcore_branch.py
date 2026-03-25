"""PatchCore-style branch: random-projected patch features + k-NN distance score map."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.random_projection import SparseRandomProjection


class KNNDistanceScorer:
    """Per-patch score = k-th smallest distance to the memory bank (higher = more anomalous)."""

    def __init__(self, memory_bank: torch.Tensor, k: int = 9):
        self.memory_bank = memory_bank
        self.k = min(k, int(memory_bank.shape[0]))

    def score(self, embedding: torch.Tensor, batch_size: int = 4096) -> torch.Tensor:
        _, c, h, w = embedding.shape
        x = embedding.squeeze(0).permute(1, 2, 0).reshape(h * w, c)
        device = x.device
        memory = self.memory_bank.to(device)
        scores = []
        for start in range(0, x.shape[0], batch_size):
            block = x[start : start + batch_size]
            d = torch.cdist(block, memory)
            knn_d, _ = torch.topk(d, self.k, dim=1, largest=False)
            scores.append(knn_d[:, -1])
        return torch.cat(scores).reshape(h, w)


class PatchCoreBranch:
    def __init__(self, projector_dim: int = 256, knn_k: int = 9, random_state: int = 42):
        self.projector_dim = projector_dim
        self.knn_k = knn_k
        self.random_state = random_state
        self.projector: SparseRandomProjection | None = None
        self.scorer: KNNDistanceScorer | None = None

    def fit_projector(self, patches_np) -> None:
        """patches_np: (N, C) float32 CPU — fit SparseRandomProjection once."""
        n_samples, n_feat = int(patches_np.shape[0]), int(patches_np.shape[1])
        # JL: n_components < n_samples; avoid expanding low-dim neck features
        dim = min(self.projector_dim, n_feat, max(8, n_samples - 1))
        self.projector = SparseRandomProjection(
            n_components=dim,
            random_state=self.random_state,
        )
        self.projector.fit(patches_np)

    def embed(self, feat: torch.Tensor) -> torch.Tensor:
        """feat [1, C, H, W] → projected [1, D, H, W]."""
        if self.projector is None:
            raise RuntimeError("Call fit_projector before embed.")
        b, c, h, w = feat.shape
        flat = feat.squeeze(0).permute(1, 2, 0).reshape(-1, c).detach().cpu().numpy()
        out = np.asarray(self.projector.transform(flat), dtype=np.float32)
        t = torch.from_numpy(out).to(feat.device)
        t = t.reshape(h, w, -1).permute(2, 0, 1).unsqueeze(0)
        # L2-normalize patch vectors (PatchCore-style); k-NN on unit sphere ≈ angular distance
        b, d, hh, ww = t.shape
        t = t.view(b, d, -1).permute(0, 2, 1)
        t = F.normalize(t, p=2, dim=2, eps=1e-12)
        t = t.permute(0, 2, 1).view(b, d, hh, ww)
        return t

    def set_memory_bank(self, bank: torch.Tensor) -> None:
        bank = F.normalize(bank.float(), p=2, dim=1, eps=1e-12)
        self.scorer = KNNDistanceScorer(bank, k=self.knn_k)

    def score_map(self, feat: torch.Tensor) -> torch.Tensor:
        emb = self.embed(feat)
        if self.scorer is None:
            raise RuntimeError("Memory bank not set.")
        return self.scorer.score(emb)
