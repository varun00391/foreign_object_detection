# anamoly_2 — Conveyor foreign object detection

Unsupervised anomaly detection for **conveyor belt** images: **PatchCore** (**k-NN** on projected patches) plus **FastFlow** (**NLL** on neck features). Each branch gets a **calibration σ** scale; the **alert score** is a **weighted mean of branch scores** (top-fraction map statistic). **Heatmaps / boxes** use the **pixel-wise max** of the two normalized maps so either branch can flag a defect.

**Stack:** Python · PyTorch / torchvision · FastAPI (backend) · Streamlit (frontend) · **streamlit-cropper** (interactive ROI in the UI)

---

## What this does

1. **Calibration** — You upload **only normal** images (belt + product as expected, **no** foreign objects). The system:
   - fits a patch **random projector** and builds a **memory bank** of normal patch features (**PatchCore**),
   - trains **FastFlow** on the same neck features for a few epochs,
   - sets an **adaptive threshold** (default: **97th percentile** of per-image **combined** branch scores).

2. **Detection** — **Backbone → PatchCore + FastFlow maps** (σ-normalized) → **combined scalar** vs threshold; **boxes** from the **max** of the two maps.

Pipeline: preprocess → **EfficientNet-B0** + neck → **PatchCore** + **FastFlow** → σ scales from normals → **scalar fuse** + **max** map → threshold → localize.

---

## Requirements

- Python **3.10+** recommended  
- CUDA optional (CPU works; GPU is faster for calibration)

---

## Install

From the **`anamoly_2`** directory (this folder):

```bash
cd anamoly_2
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run will download **EfficientNet-B0** ImageNet weights via torchvision (~20 MB).

**Notable dependencies:** **streamlit-cropper** powers the draggable ROI in the Detect tab (no `streamlit-drawable-canvas`; it breaks on recent Streamlit versions).

---

## Docker

From **`anamoly_2`**:

```bash
cd anamoly_2
docker compose up --build
```

- **Streamlit:** [http://localhost:8501](http://localhost:8501)  
- **FastAPI:** [http://localhost:8000](http://localhost:8000) · [http://localhost:8000/docs](http://localhost:8000/docs)

The host folders **`anamoly_2/artifacts`** → **`/app/artifacts`** (for `state.pt`) and **`anamoly_2/saved_runs`** → **`/app/saved_runs`** (for Streamlit **Run detection** input/output images) are mounted so data survives on your machine, not only inside the container. Keep the default save paths in the Streamlit sidebar under `/app/saved_runs/...` (the defaults already do). The image uses **CPU** PyTorch by default; for GPU you would extend the Dockerfile / compose with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) and set `ANOMOLY2_DEVICE=cuda` with a CUDA base image or mounted drivers.

---

## Run the Streamlit UI

```bash
cd anamoly_2
streamlit run streamlit_app.py
```

1. Open the URL shown in the terminal (usually `http://localhost:8501`).
2. **Calibrate (normals)** tab: upload **at least two** normal conveyor images → **Run calibration**. State is saved to `artifacts/state.pt` (path editable in the sidebar). The UI shows per-image calibration scores and diagnostics below the run (persisted across reruns).
3. **Detect** tab:
   - Upload a test image.
   - Choose **Analysis region**:
     - **Entire image** — the full frame is scored (same as no ROI).
     - **Crop ROI (drag handles on preview)** — use the **orange rectangle** to focus on the belt / product area. The cropper works on the **full-resolution** image; coordinates are mapped correctly for inference.
   - Click **Run detection**. The app saves results to session state and **reruns** so the **Input vs output** row updates immediately.
   - **Side by side:** **Input** (downscaled preview with cyan ROI outline when using a crop) and **Output** (heatmap + boxes), then **Results** (score, threshold, alert, object count, save paths, region label).
   - Each run also writes the **original** upload under `saved_runs/inputs/` and the **full-resolution** result PNG under `saved_runs/outputs/` (paths configurable in the sidebar).

Optional: **Load state** from disk in the sidebar if you already have a `state.pt`.

---

## Run the FastAPI backend

```bash
cd anamoly_2
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- Interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  
- Health: `GET /health`

### API overview

| Method | Path | Purpose |
|--------|------|--------|
| `GET` | `/health` | Service status and whether a model is calibrated / loaded |
| `POST` | `/calibrate` | Multipart: `files` — normal images; PatchCore bank + FastFlow training + fused threshold; query: `fastflow_epochs`, `fastflow_lr`, `fusion_w_pc`, `fusion_w_ff`, preprocess flags, `percentile` |
| `POST` | `/detect` | Multipart: `file` — one image; returns JSON + base64 PNG |
| `POST` | `/refresh_bank` | Multipart: confirmed-normal image; updates PatchCore memory bank (API only; not exposed in Streamlit) |

**Example (calibrate with curl):**

```bash
curl -X POST "http://127.0.0.1:8000/calibrate" \
  -F "files=@normal1.jpg" \
  -F "files=@normal2.jpg" \
  -F "files=@normal3.jpg"
```

**Example (detect):**

```bash
curl -X POST "http://127.0.0.1:8000/detect" \
  -F "file=@test.jpg" \
  -o response.json
```

---

## Environment variables

| Variable | Meaning |
|----------|--------|
| `ANOMOLY2_STATE` | Path to `state.pt` to **load on API startup** (default: `artifacts/state.pt` under `anamoly_2`) |
| `ANOMOLY2_DEVICE` | Force device, e.g. `cuda` or `cpu` (empty = auto) |

---

## Project layout

```
anamoly_2/
  README.md                 ← this file
  Dockerfile
  docker-compose.yml
  requirements.txt
  engine.py                 # Calibration, detect, save/load, bank refresh
  streamlit_app.py          # Calibrate + Detect (cropper ROI, side‑by‑side I/O, metrics)
  artifacts/                # Default location for state.pt
  api/
    main.py                 # FastAPI app
  pipeline/
    preprocess.py           # Bilateral (opt) → CLAHE → unsharp (opt) → resize → ImageNet norm
    backbone.py             # EfficientNet-B0 + 1×1 neck
    patchcore_branch.py     # k-NN / memory bank
    fastflow_model.py       # coupling-stack flow
    fastflow_branch.py      # NLL map + train step
    fusion.py               # anomaly_global_score (+ optional fuse_maps_scaled)
    localize.py             # Blobs → bboxes, heatmap overlay
```

---

## Usage tips

- **Calibration quality** drives everything: use **many** normal images that match real lighting, belt speed blur, and product variation.
- **CLAHE** can help under uneven lighting; try with and without.
- If you get **too many false alarms**, raise the percentile slightly (e.g. 99 → 99.5 conceptually — the UI/API expose `percentile` where applicable) or add more diverse normals. To extend the PatchCore bank programmatically, call **`POST /refresh_bank`** (FastAPI).
- **ROI:** In the **Streamlit Detect** tab, use **Crop ROI** and drag the box, or use **Entire image**. In Python, `ConveyorAnomalyEngine.detect(..., roi_box=(x1, y1, x2, y2))` uses pixel coordinates `(x1,y1)` top-left, `(x2,y2)` bottom-right on the **original** BGR image.

---

## Troubleshooting

- **Torchvision backbone download / hash error** — Remove the corrupted checkpoint under `~/.cache/torch/hub/checkpoints/` (or your torch hub cache) and run again so it re-downloads.
- **`Calibrate first`** on `/detect` — Call `/calibrate` or place a valid `state.pt` at `ANOMOLY2_STATE` and restart the API.
- **Very small calibration sets** — You need **at least two** images; more is better. The random projection size is capped automatically when patch count is low.
- **Old `state.pt`** — Expect **`schema_version` 6** (scalar-fused branch scores, max-map localization, FastFlow demean). Older checkpoints — **recalibrate**. **`backbone` ≠ `efficientnet_b0`** also requires a new calibration.
- **Still missing obvious FOD** — Lower the percentile slider (e.g. **95**), enable **CLAHE** if lighting is harsh, add more **diverse normal** calibration images, reduce **min bbox area** for small objects, and try a **tighter Crop ROI** so the model ignores background.
- **Output image blank in Streamlit** — Fixed in current builds by `st.rerun()` after detection; use an up-to-date `streamlit_app.py`. If the cropper fails to load, reinstall: `pip install streamlit-cropper`.

---

## License / data

Use your own images and comply with your site’s privacy and safety policies. Pretrained backbone weights are subject to their respective licenses (e.g. torchvision / PyTorch).
