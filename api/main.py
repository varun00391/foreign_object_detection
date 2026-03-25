"""
FastAPI service for the PatchCore + FastFlow conveyor anomaly pipeline.

Run from the ``anamoly_2`` directory::

  cd anamoly_2
  uvicorn api.main:app --host 0.0.0.0 --port 8000

Optional env: ``ANOMOLY2_STATE`` — path to ``state.pt`` to load on startup.
"""

from __future__ import annotations

import base64
import dataclasses
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engine import ConveyorAnomalyEngine, bgr_to_png_bytes, image_bytes_to_bgr
from pipeline.backbone import BACKBONE_ID
from pipeline.preprocess import PreprocessConfig

DEVICE = os.environ.get("ANOMOLY2_DEVICE", "").strip() or None
STATE_PATH = os.environ.get("ANOMOLY2_STATE", str(_ROOT / "artifacts" / "state.pt")).strip()

_engine: ConveyorAnomalyEngine | None = None


def get_engine() -> ConveyorAnomalyEngine:
    global _engine
    if _engine is None:
        _engine = ConveyorAnomalyEngine(device=DEVICE)
    return _engine


def _calibrate_preprocess(
    eng: ConveyorAnomalyEngine,
    *,
    use_clahe: bool = True,
    use_bilateral: bool = False,
    use_unsharp: bool = False,
) -> PreprocessConfig:
    """Full pipeline flags for calibration (persisted on engine + state.pt)."""
    return dataclasses.replace(
        eng.preprocess_config,
        use_clahe=use_clahe,
        use_bilateral=use_bilateral,
        use_unsharp=use_unsharp,
    )


def _detect_preprocess_override(
    eng: ConveyorAnomalyEngine,
    *,
    use_clahe: bool | None = None,
    use_bilateral: bool | None = None,
    use_unsharp: bool | None = None,
) -> PreprocessConfig | None:
    """If all None, use ``eng.preprocess_config`` (e.g. from state.pt). Else merge given flags."""
    kw = {}
    if use_clahe is not None:
        kw["use_clahe"] = use_clahe
    if use_bilateral is not None:
        kw["use_bilateral"] = use_bilateral
    if use_unsharp is not None:
        kw["use_unsharp"] = use_unsharp
    if not kw:
        return None
    return dataclasses.replace(eng.preprocess_config, **kw)


@asynccontextmanager
async def lifespan(app: FastAPI):
    p = Path(STATE_PATH)
    if p.is_file():
        try:
            get_engine().load(p)
        except Exception as e:
            print(f"ANOMOLY2_STATE load skipped: {e}")
    yield


app = FastAPI(title="Conveyor Foreign Object API (anamoly_2)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DetectResponse(BaseModel):
    alert: bool
    score: float
    score_patchcore: float
    score_fastflow: float
    threshold: float
    boxes_xywh: list[list[int]] = Field(description="[x, y, w, h] in image pixels")
    image_png_base64: str
    calibrated: bool


class CalibrateResponse(BaseModel):
    ok: bool
    threshold: float
    n_images: int
    memory_bank: int
    message: str


@app.get("/health")
def health():
    eng = get_engine()
    return {
        "status": "ok",
        "calibrated": eng.calibrated,
        "device": eng.device,
        "state_path": STATE_PATH,
        "preprocess": eng.preprocess_config.to_dict(),
        "backbone": BACKBONE_ID,
    }


@app.post("/calibrate", response_model=CalibrateResponse)
async def calibrate(
    files: list[UploadFile] = File(..., description="Normal conveyor images (no foreign objects)"),
    use_clahe: bool = True,
    use_bilateral: bool = False,
    use_unsharp: bool = False,
    percentile: float = 97.0,
    fastflow_epochs: int = 25,
    fastflow_lr: float = 1e-3,
    fusion_w_pc: float = 0.5,
    fusion_w_ff: float = 0.5,
):
    if not files or len(files) < 2:
        raise HTTPException(400, "Upload at least 2 normal images.")
    images = []
    for uf in files:
        data = await uf.read()
        try:
            images.append(image_bytes_to_bgr(data))
        except ValueError as e:
            raise HTTPException(400, f"Bad image {uf.filename}: {e}") from e
    eng = get_engine()
    pcfg = _calibrate_preprocess(
        eng,
        use_clahe=use_clahe,
        use_bilateral=use_bilateral,
        use_unsharp=use_unsharp,
    )
    try:
        info = eng.calibrate(
            images,
            preprocess=pcfg,
            percentile=percentile,
            fastflow_epochs=fastflow_epochs,
            fastflow_lr=fastflow_lr,
            fusion_weight_patchcore=fusion_w_pc,
            fusion_weight_fastflow=fusion_w_ff,
        )
    except Exception as e:
        raise HTTPException(500, str(e)) from e
    out_path = Path(STATE_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eng.save(out_path)
    return CalibrateResponse(
        ok=True,
        threshold=info["threshold"],
        n_images=info["n_images"],
        memory_bank=info["memory_bank"],
        message=f"Saved state to {out_path}",
    )


@app.post("/detect", response_model=DetectResponse)
async def detect(
    file: UploadFile = File(...),
    use_clahe: bool | None = None,
    use_bilateral: bool | None = None,
    use_unsharp: bool | None = None,
    sensitivity_percentile: float = 92.0,
    min_bbox_area: int = 80,
):
    eng = get_engine()
    if not eng.calibrated:
        raise HTTPException(400, "Calibrate first (POST /calibrate) or provide ANOMOLY2_STATE.")
    data = await file.read()
    try:
        bgr = image_bytes_to_bgr(data)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    poverride = _detect_preprocess_override(
        eng,
        use_clahe=use_clahe,
        use_bilateral=use_bilateral,
        use_unsharp=use_unsharp,
    )
    try:
        out = eng.detect(
            bgr,
            preprocess_override=poverride,
            sensitivity_percentile=sensitivity_percentile,
            min_bbox_area=min_bbox_area,
        )
    except Exception as e:
        raise HTTPException(500, str(e)) from e
    png_b64 = base64.standard_b64encode(bgr_to_png_bytes(out["image_bgr"])).decode("ascii")
    boxes = [[int(x), int(y), int(w), int(h)] for x, y, w, h in out["boxes_xywh"]]
    return DetectResponse(
        alert=out["alert"],
        score=out["score"],
        score_patchcore=out["score_patchcore"],
        score_fastflow=out["score_fastflow"],
        threshold=out["threshold"],
        boxes_xywh=boxes,
        image_png_base64=png_b64,
        calibrated=True,
    )


@app.post("/refresh_bank")
async def refresh_bank(
    file: UploadFile = File(...),
    use_clahe: bool | None = None,
    use_bilateral: bool | None = None,
    use_unsharp: bool | None = None,
):
    """Append features from a confirmed-normal image (diagram: confirmed normals refresh bank)."""
    eng = get_engine()
    if not eng.calibrated:
        raise HTTPException(400, "Calibrate first.")
    data = await file.read()
    bgr = image_bytes_to_bgr(data)
    poverride = _detect_preprocess_override(
        eng,
        use_clahe=use_clahe,
        use_bilateral=use_bilateral,
        use_unsharp=use_unsharp,
    )
    eng.refresh_bank_with_confirmed_normal(bgr, preprocess_override=poverride)
    eng.save(Path(STATE_PATH))
    return {"ok": True, "message": "Memory bank updated and state saved."}
