"""
Conveyor anomaly engine (PatchCore-only): calibrate on normal images, detect foreign objects.

Pipeline: preprocess → shared backbone → PatchCore (L2-normalized patches, k-NN) →
raw distance map → robust global score (mean of top-% highs) → adaptive threshold → bbox + heatmap.
"""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from pipeline.backbone import BACKBONE_ID, SharedBackbone
from pipeline.fusion import anomaly_global_score
from pipeline.localize import anomaly_map_to_bboxes, draw_boxes_bgr, fused_map_to_heatmap_overlay
from pipeline.patchcore_branch import PatchCoreBranch
from pipeline.preprocess import PreprocessConfig, bgr_to_tensor

# Saved checkpoints with this key require recalibration (old FastFlow+dual-branch build).
_LEGACY_FLOW_KEY = "flow"
# Threshold scale changed (raw k-NN vs z-norm); must recalibrate older PatchCore-only saves.
_MIN_SCHEMA = 3


class ConveyorAnomalyEngine:
    def __init__(
        self,
        device: str | None = None,
        input_size: int = 288,
        neck_dim: int = 64,
        patchcore_dim: int = 256,
        knn_k: int = 5,
        score_top_fraction: float = 0.02,
        preprocess_config: PreprocessConfig | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = input_size
        self.score_top_fraction = score_top_fraction
        self.preprocess_config = preprocess_config or PreprocessConfig()

        self.backbone = SharedBackbone(device=self.device, neck_dim=neck_dim)
        self.patchcore = PatchCoreBranch(projector_dim=patchcore_dim, knn_k=knn_k)

        self.threshold: float | None = None
        self.calibration_percentile: float = 97.0
        self.calibrated: bool = False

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

    def calibrate(
        self,
        normal_images_bgr: list[np.ndarray],
        *,
        preprocess: PreprocessConfig | None = None,
        use_clahe: bool | None = None,
        percentile: float = 97.0,
        memory_bank_max: int = 50_000,
    ) -> dict[str, Any]:
        """
        Fit projector + memory bank on normals; set adaptive threshold = given percentile
        of global scores (mean of top patch k-NN distances) on calibration images.

        If ``preprocess`` is set, it replaces ``self.preprocess_config`` (persisted on save).
        ``use_clahe`` alone updates only that flag on ``self.preprocess_config`` when not None.
        """
        if preprocess is not None:
            self.preprocess_config = preprocess
        elif use_clahe is not None:
            self.preprocess_config = dataclasses.replace(self.preprocess_config, use_clahe=use_clahe)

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

        cal_scores = []
        for f in feats:
            with torch.no_grad():
                pc = self.patchcore.score_map(f)
                cal_scores.append(
                    anomaly_global_score(pc, top_fraction=self.score_top_fraction)
                )
        self.threshold = float(np.percentile(cal_scores, percentile))
        self.calibrated = True

        return {
            "n_images": len(normal_images_bgr),
            "memory_bank": bank_np.shape[0],
            "calibration_scores": cal_scores,
            "threshold": self.threshold,
            "percentile": percentile,
            "preprocess": self.preprocess_config.to_dict(),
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
        """
        roi_box: optional (x1, y1, x2, y2) in full-image pixels; default = full frame.
        Returns overlay BGR, heatmap ROI, boxes in full-image coords, alert flag, score.
        """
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

        pc = self.patchcore.score_map(feat)
        gscore = anomaly_global_score(pc, top_fraction=self.score_top_fraction)

        map_np = pc.float().cpu().numpy()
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
            "schema_version": 3,
            "backbone": BACKBONE_ID,
            "neck": self.backbone.neck.state_dict(),
            "memory_bank": self.patchcore.scorer.memory_bank.cpu() if self.patchcore.scorer else None,
            "projector_pickle": proj_bytes,
            "threshold": self.threshold,
            "calibration_percentile": self.calibration_percentile,
            "input_size": self.input_size,
            "score_top_fraction": self.score_top_fraction,
            "knn_k": self.patchcore.knn_k,
            "preprocess": self.preprocess_config.to_dict(),
        }
        torch.save(payload, path)

    def load(self, path: str | Path) -> None:
        path = Path(path)
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=self.device)

        if _LEGACY_FLOW_KEY in payload and payload[_LEGACY_FLOW_KEY] is not None:
            raise ValueError(
                "This state.pt was produced by the dual-branch (PatchCore + FastFlow) build. "
                "Recalibrate with the current PatchCore-only version to generate a new state.pt."
            )

        sv = int(payload.get("schema_version", 2))
        if sv < _MIN_SCHEMA:
            raise ValueError(
                f"This state.pt is schema v{sv}; scoring and embeddings were updated in v{_MIN_SCHEMA}. "
                "Run calibration again and save a new state.pt."
            )

        bb = payload.get("backbone", "efficientnet_b0")
        if bb != BACKBONE_ID:
            raise ValueError(
                f"This state.pt uses backbone {bb!r}; the current build expects {BACKBONE_ID!r} "
                "(EfficientNet-B0). Recalibrate and save a new state.pt."
            )

        self.backbone.neck.load_state_dict(payload["neck"])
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
        self.calibrated = True

    def refresh_bank_with_confirmed_normal(
        self,
        image_bgr: np.ndarray,
        *,
        max_new_patches: int = 2000,
        preprocess_override: PreprocessConfig | None = None,
        use_clahe: bool | None = None,
    ) -> None:
        """Append projected patches from a confirmed-normal frame (capped random subsample)."""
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
