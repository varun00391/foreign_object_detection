"""
Conveyor anomaly engine: PatchCore (k-NN) + FastFlow (NLL) on a shared backbone.
Scalar score = weighted mean of each branch's top-fraction map statistic (σ-normalized);
localization uses max(branch maps) so either modality can surface a defect.
"""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.optim

from pipeline.backbone import BACKBONE_ID, SharedBackbone
from pipeline.fastflow_branch import FastFlowBranch
from pipeline.fusion import anomaly_global_score
from pipeline.localize import anomaly_map_to_bboxes, draw_boxes_bgr, fused_map_to_heatmap_overlay
from pipeline.patchcore_branch import PatchCoreBranch
from pipeline.preprocess import PreprocessConfig, bgr_to_tensor

# Dual-branch checkpoints (calibration σ scales + scalar score fusion + max-map localization).
_DUAL_SCHEMA = 6


class ConveyorAnomalyEngine:
    def __init__(
        self,
        device: str | None = None,
        input_size: int = 288,
        neck_dim: int = 64,
        patchcore_dim: int = 256,
        knn_k: int = 5,
        flow_steps: int = 8,
        score_top_fraction: float = 0.05,
        fusion_weight_patchcore: float = 0.5,
        fusion_weight_fastflow: float = 0.5,
        preprocess_config: PreprocessConfig | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = input_size
        self.score_top_fraction = score_top_fraction
        self.fusion_w_pc = fusion_weight_patchcore
        self.fusion_w_ff = fusion_weight_fastflow
        self.preprocess_config = preprocess_config or PreprocessConfig()

        self.backbone = SharedBackbone(device=self.device, neck_dim=neck_dim)
        self.patchcore = PatchCoreBranch(projector_dim=patchcore_dim, knn_k=knn_k)
        self.fastflow = FastFlowBranch(in_channels=neck_dim, n_steps=flow_steps, device=self.device)

        self.threshold: float | None = None
        self.calibration_percentile: float = 97.0
        self.calibrated: bool = False
        # Pooled std of raw branch maps on calibration normals (not per-image z-norm).
        self._score_scale_pc: float = 1.0
        self._score_scale_ff: float = 1.0

    def _cfg_for_inference(
        self,
        preprocess_override: PreprocessConfig | None,
        use_clahe: bool | None,
    ) -> PreprocessConfig:
        cfg = preprocess_override if preprocess_override is not None else self.preprocess_config
        if use_clahe is not None:
            cfg = dataclasses.replace(cfg, use_clahe=use_clahe)
        return cfg

    def _bgr_to_tensor(self, bgr: np.ndarray, cfg: PreprocessConfig) -> torch.Tensor:
        return bgr_to_tensor(bgr, size=self.input_size, device=self.device, config=cfg)

    def _extract_feat(self, tensor_bchw: torch.Tensor) -> torch.Tensor:
        return self.backbone(tensor_bchw)

    @torch.no_grad()
    def _collect_calibration_features(self, images_bgr: list[np.ndarray], cfg: PreprocessConfig) -> list[torch.Tensor]:
        feats = []
        for bgr in images_bgr:
            t = self._bgr_to_tensor(bgr, cfg)
            feats.append(self._extract_feat(t))
        return feats

    def _effective_fusion_weights(self) -> tuple[float, float]:
        """Avoid (0, 0) which makes pixel-fused maps and scores identically zero."""
        a = max(0.0, float(self.fusion_w_pc))
        b = max(0.0, float(self.fusion_w_ff))
        if a + b < 1e-12:
            return 0.5, 0.5
        return a, b

    def _branch_maps_normalized(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pc = self.patchcore.score_map(feat)
        ff = self.fastflow.score_map(feat)
        pc = torch.nan_to_num(pc.float(), nan=0.0, posinf=1e6, neginf=-1e6)
        ff = torch.nan_to_num(ff.float(), nan=0.0, posinf=1e6, neginf=-1e6)
        ff_c = ff - ff.mean()
        eps = 1e-6
        pc_n = pc / (self._score_scale_pc + eps)
        ff_n = ff_c / (self._score_scale_ff + eps)
        return pc, ff, pc_n, ff_n

    def _branch_scalar_scores(self, pc_n: torch.Tensor, ff_n: torch.Tensor) -> tuple[float, float, float]:
        """Per-branch robust map scores and weighted combined scalar (threshold / HUD)."""
        wa, wb = self._effective_fusion_weights()
        wsum = wa + wb
        gpc = anomaly_global_score(pc_n, top_fraction=self.score_top_fraction)
        gff = anomaly_global_score(ff_n, top_fraction=self.score_top_fraction)
        if wa < 1e-12:
            combined = float(gff)
        elif wb < 1e-12:
            combined = float(gpc)
        else:
            combined = float((wa * gpc + wb * gff) / wsum)
        return float(gpc), float(gff), combined

    def _localization_map(self, pc_n: torch.Tensor, ff_n: torch.Tensor) -> torch.Tensor:
        """Spatial map for heatmap / boxes: either branch can flag an anomaly."""
        wa, wb = self._effective_fusion_weights()
        if wa < 1e-12:
            return ff_n
        if wb < 1e-12:
            return pc_n
        return torch.maximum(pc_n, ff_n)

    def calibrate(
        self,
        normal_images_bgr: list[np.ndarray],
        *,
        preprocess: PreprocessConfig | None = None,
        use_clahe: bool | None = None,
        percentile: float = 97.0,
        memory_bank_max: int = 50_000,
        fastflow_epochs: int = 25,
        fastflow_lr: float = 1e-3,
        fusion_weight_patchcore: float | None = None,
        fusion_weight_fastflow: float | None = None,
    ) -> dict[str, Any]:
        if preprocess is not None:
            self.preprocess_config = preprocess
        elif use_clahe is not None:
            self.preprocess_config = dataclasses.replace(self.preprocess_config, use_clahe=use_clahe)

        if fusion_weight_patchcore is not None:
            self.fusion_w_pc = float(fusion_weight_patchcore)
        if fusion_weight_fastflow is not None:
            self.fusion_w_ff = float(fusion_weight_fastflow)
        if self.fusion_w_pc + self.fusion_w_ff < 1e-12:
            self.fusion_w_pc = self.fusion_w_ff = 0.5

        if len(normal_images_bgr) < 2:
            raise ValueError("Provide at least 2 normal (conveyor-only) images for calibration.")

        self.calibration_percentile = percentile
        cfg = self.preprocess_config
        feats = self._collect_calibration_features(normal_images_bgr, cfg)

        chunks = []
        for f in feats:
            b, c, h, w = f.shape
            flat = f.squeeze(0).permute(1, 2, 0).reshape(-1, c).cpu().numpy()
            chunks.append(flat)
        all_flat = np.concatenate(chunks, axis=0).astype(np.float32)
        self.patchcore.fit_projector(all_flat)

        proj_list = []
        for f in feats:
            emb = self.patchcore.embed(f)
            b, d, h, w = emb.shape
            proj_list.append(emb.reshape(d, -1).permute(1, 0).cpu())
        bank_np = torch.cat(proj_list, dim=0).numpy()
        n = bank_np.shape[0]
        if n > memory_bank_max:
            idx = np.random.choice(n, size=memory_bank_max, replace=False)
            bank_np = bank_np[idx]
        self.patchcore.set_memory_bank(torch.from_numpy(bank_np).float())

        opt = torch.optim.Adam(self.fastflow.flow.parameters(), lr=fastflow_lr)
        self.fastflow.train()
        for _ in range(fastflow_epochs):
            for f in feats:
                self.fastflow.train_step(f.detach(), opt)
        self.fastflow.eval()

        with torch.no_grad():
            pc_flat_parts: list[torch.Tensor] = []
            ff_flat_parts: list[torch.Tensor] = []
            for f in feats:
                pc = self.patchcore.score_map(f)
                ff = self.fastflow.score_map(f)
                pc = torch.nan_to_num(pc.float(), nan=0.0, posinf=1e6, neginf=-1e6)
                ff = torch.nan_to_num(ff.float(), nan=0.0, posinf=1e6, neginf=-1e6)
                pc_flat_parts.append(pc.reshape(-1))
                # Per-image spatial mean removal: raw NLL can sit below zero everywhere; we need
                # a score where local excursions (anomalies) raise the tail.
                ff_c = ff - ff.mean()
                ff_flat_parts.append(ff_c.reshape(-1))
            pc_all = torch.cat(pc_flat_parts)
            ff_all = torch.cat(ff_flat_parts)
            self._score_scale_pc = float(pc_all.std().clamp_min(1e-3))
            self._score_scale_ff = float(ff_all.std().clamp_min(1e-3))

        cal_scores: list[float] = []
        cal_diag: list[dict[str, float]] = []
        for f in feats:
            with torch.no_grad():
                _, _, pc_n, ff_n = self._branch_maps_normalized(f)
                gpc, gff, gc = self._branch_scalar_scores(pc_n, ff_n)
                cal_scores.append(gc)
                cal_diag.append({"patchcore": gpc, "fastflow": gff, "combined": gc})
        self.threshold = float(np.percentile(cal_scores, percentile))
        self.calibrated = True

        scores_out = [float(x) for x in cal_scores]
        return {
            "n_images": len(normal_images_bgr),
            "memory_bank": int(bank_np.shape[0]),
            "calibration_scores": scores_out,
            "threshold": self.threshold,
            "percentile": percentile,
            "preprocess": self.preprocess_config.to_dict(),
            "fusion_w_pc": self.fusion_w_pc,
            "fusion_w_ff": self.fusion_w_ff,
            "fastflow_epochs": fastflow_epochs,
            "score_scale_patchcore": self._score_scale_pc,
            "score_scale_fastflow": self._score_scale_ff,
            "calibration_diagnostics": cal_diag,
        }

    @torch.no_grad()
    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        preprocess_override: PreprocessConfig | None = None,
        use_clahe: bool | None = None,
        roi_box: tuple[int, int, int, int] | None = None,
        sensitivity_percentile: float = 92.0,
        min_bbox_area: int = 80,
    ) -> dict[str, Any]:
        if not self.calibrated or self.threshold is None:
            raise RuntimeError("Calibrate the engine on normal images before detect().")

        h0, w0 = image_bgr.shape[:2]
        if roi_box is None:
            x1, y1, x2, y2 = 0, 0, w0, h0
        else:
            x1, y1, x2, y2 = roi_box
            x1 = max(0, min(x1, w0 - 1))
            x2 = max(x1 + 1, min(x2, w0))
            y1 = max(0, min(y1, h0 - 1))
            y2 = max(y1 + 1, min(y2, h0))

        roi = image_bgr[y1:y2, x1:x2].copy()
        rh, rw = roi.shape[:2]
        cfg = self._cfg_for_inference(preprocess_override, use_clahe)
        t = self._bgr_to_tensor(roi, cfg)
        feat = self._extract_feat(t)

        _, _, pc_n, ff_n = self._branch_maps_normalized(feat)
        _gpc, _gff, gscore = self._branch_scalar_scores(pc_n, ff_n)
        loc = self._localization_map(pc_n, ff_n)
        map_np = loc.float().cpu().numpy()
        map_up = cv2.resize(map_np, (rw, rh), interpolation=cv2.INTER_CUBIC)

        alert = gscore > self.threshold
        boxes_roi = anomaly_map_to_bboxes(
            map_up,
            gscore,
            self.threshold,
            sensitivity_percentile=sensitivity_percentile,
            min_area=min_bbox_area,
        )
        boxes_full = [(x + x1, y + y1, bw, bh) for (x, y, bw, bh) in boxes_roi]

        overlay_roi = fused_map_to_heatmap_overlay(roi, map_up)
        out = image_bgr.copy()
        out[y1:y2, x1:x2] = overlay_roi
        if boxes_full:
            out = draw_boxes_bgr(out, boxes_full)
        color = (0, 0, 255) if alert else (0, 200, 0)
        status = "ALERT: foreign object" if alert else "OK"
        cv2.putText(
            out,
            f"{status} | score={gscore:.3f} thr={self.threshold:.3f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 200, 0), 1)

        return {
            "image_bgr": out,
            "alert": alert,
            "score": gscore,
            "score_patchcore": _gpc,
            "score_fastflow": _gff,
            "threshold": self.threshold,
            "boxes_xywh": boxes_full,
            "fused_map_roi": map_up,
            "roi": (x1, y1, x2, y2),
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        proj_bytes = pickle.dumps(self.patchcore.projector)
        payload = {
            "schema_version": _DUAL_SCHEMA,
            "backbone": BACKBONE_ID,
            "neck": self.backbone.neck.state_dict(),
            "flow_n_steps": len(self.fastflow.flow.steps),
            "flow_state_dict": self.fastflow.flow.state_dict(),
            "memory_bank": self.patchcore.scorer.memory_bank.cpu() if self.patchcore.scorer else None,
            "projector_pickle": proj_bytes,
            "threshold": self.threshold,
            "calibration_percentile": self.calibration_percentile,
            "input_size": self.input_size,
            "score_top_fraction": self.score_top_fraction,
            "knn_k": self.patchcore.knn_k,
            "preprocess": self.preprocess_config.to_dict(),
            "fusion_w_pc": self.fusion_w_pc,
            "fusion_w_ff": self.fusion_w_ff,
            "score_scale_patchcore": self._score_scale_pc,
            "score_scale_fastflow": self._score_scale_ff,
        }
        torch.save(payload, path)

    def load(self, path: str | Path) -> None:
        path = Path(path)
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=self.device)

        sv = int(payload.get("schema_version", 0))
        if (
            sv < _DUAL_SCHEMA
            or "flow_state_dict" not in payload
            or "score_scale_patchcore" not in payload
            or "score_scale_fastflow" not in payload
        ):
            raise ValueError(
                "This state.pt is outdated (need schema 6: score scales, FastFlow, scalar-fused scores). "
                "Run calibration again."
            )

        bb = payload.get("backbone", "efficientnet_b0")
        if bb != BACKBONE_ID:
            raise ValueError(
                f"This state.pt uses backbone {bb!r}; the current build expects {BACKBONE_ID!r}. "
                "Recalibrate and save a new state.pt."
            )

        self.backbone.neck.load_state_dict(payload["neck"])
        n_steps = int(payload.get("flow_n_steps", len(self.fastflow.flow.steps)))
        if len(self.fastflow.flow.steps) != n_steps:
            self.fastflow = FastFlowBranch(
                in_channels=self.backbone.neck_channels,
                n_steps=n_steps,
                device=self.device,
            )
        self.fastflow.flow.load_state_dict(payload["flow_state_dict"])
        bank = payload["memory_bank"]
        if bank is None:
            raise ValueError("Invalid checkpoint: missing memory_bank.")
        self.patchcore.projector = pickle.loads(payload["projector_pickle"])
        self.patchcore.knn_k = int(payload.get("knn_k", 5))
        self.patchcore.set_memory_bank(bank.to(self.device))
        self.threshold = float(payload["threshold"])
        self.calibration_percentile = float(payload.get("calibration_percentile", 97.0))
        self.input_size = int(payload.get("input_size", 288))
        self.score_top_fraction = float(payload.get("score_top_fraction", 0.02))
        self.preprocess_config = PreprocessConfig.from_dict(payload.get("preprocess") or {})
        self.fusion_w_pc = float(payload.get("fusion_w_pc", 0.5))
        self.fusion_w_ff = float(payload.get("fusion_w_ff", 0.5))
        self._score_scale_pc = float(payload["score_scale_patchcore"])
        self._score_scale_ff = float(payload["score_scale_fastflow"])
        if self.fusion_w_pc + self.fusion_w_ff < 1e-12:
            self.fusion_w_pc = self.fusion_w_ff = 0.5
        self.calibrated = True

    def refresh_bank_with_confirmed_normal(
        self,
        image_bgr: np.ndarray,
        *,
        max_new_patches: int = 2000,
        preprocess_override: PreprocessConfig | None = None,
        use_clahe: bool | None = None,
    ) -> None:
        if not self.calibrated or self.patchcore.scorer is None:
            raise RuntimeError("Calibrate before refreshing the bank.")
        cfg = self._cfg_for_inference(preprocess_override, use_clahe)
        t = self._bgr_to_tensor(image_bgr, cfg)
        feat = self._extract_feat(t)
        emb = self.patchcore.embed(feat)
        b, d, h, w = emb.shape
        flat = emb.reshape(d, -1).permute(1, 0).cpu()
        n = flat.shape[0]
        if n > max_new_patches:
            idx = torch.randperm(n)[:max_new_patches]
            flat = flat[idx]
        old = self.patchcore.scorer.memory_bank.cpu()
        merged = torch.cat([old, flat], dim=0)
        cap = 60_000
        if merged.shape[0] > cap:
            idx = torch.randperm(merged.shape[0])[:cap]
            merged = merged[idx]
        self.patchcore.set_memory_bank(merged.to(self.device))


def image_bytes_to_bgr(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image bytes.")
    return bgr


def bgr_to_png_bytes(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encode failed.")
    return buf.tobytes()
