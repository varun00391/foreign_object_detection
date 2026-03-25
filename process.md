# Process flow — `anamoly_2`

This document describes **how the conveyor foreign-object system works end-to-end** with the **PatchCore-only** stack: **calibration** (normal images only), **detection**, and **outputs** (heatmap, boxes, alert).

---

## 1. High-level idea

The system is **unsupervised**: it does not learn class names like “screw” or “stone.” It builds a **memory bank** of patch features from **normal** conveyor images, then flags frames where patch **k-NN distances** are unusually large.

- **PatchCore-style branch:** backbone features per spatial location are **random-projected**, then compared to the **memory bank** via **k-nearest-neighbor distances** → a **raw score map** (higher = less like stored normals).
- **Global score:** **mean of the largest ~2%** of raw k-NN distances (not a single-pixel max). **No per-image z-normalization** for the score (z-norm on near-flat normal maps used to inflate calibration thresholds and hide defects).
- **L2-normalized** projected patch vectors so k-NN reflects **angular** similarity (PatchCore-style).
- **Decision:** that scalar is compared to a **threshold** from **normal-only** calibration (default: **97th percentile** of calibration scores).
- **Localization:** if the frame is flagged, the upsampled map is **thresholded locally**, morphed, and **connected components** yield **axis-aligned bounding boxes**.

*(A second branch such as FastFlow can be added later and fused in `pipeline/fusion.py` if needed.)*

---

## 2. Diagram (logical pipeline)

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    CAM[Camera / image BGR]
    NORM[Normal images for calibration]
  end

  subgraph pre [Preprocessing]
    ROI[Optional ROI crop]
    RS[Resize default 288]
    CLAHE[Optional CLAHE]
    NORMIMG[ImageNet normalize]
  end

  subgraph back [Backbone]
    EN[EfficientNet-B0 frozen]
    NECK[1x1 conv neck → 64 ch]
  end

  subgraph score [Scoring]
    PC[PatchCore: project + L2 norm + k-NN map]
    TOPM[Global score = mean of top ~2% of map]
  end

  subgraph post [Decision]
    THR[Compare to adaptive threshold]
  end

  subgraph out [Output]
    HM[Heatmap overlay]
    BB[Bounding boxes]
    ALERT[Alert if score > threshold]
  end

  CAM --> ROI --> RS --> CLAHE --> NORMIMG
  NORMIMG --> EN --> NECK
  NECK --> PC --> TOPM --> THR
  THR --> HM
  THR --> BB
  THR --> ALERT
```

Calibration uses **normal images** to fit the **projector**, build the **memory bank**, and compute the **threshold**. Detection reuses those artifacts.

---

## 3. Phase A — Calibration (normal images only)

**Prerequisite:** at least **two** BGR images showing **only** acceptable conveyor / product (no foreign objects).

**Steps (order matters):**

1. **Preprocess each image** (see `PreprocessConfig`; **CLAHE is on by default**)  
   Optional **bilateral** denoise → **CLAHE** on LAB L-channel (clip + tile configurable) → optional **unsharp mask** → RGB → resize (**LANCZOS** when downscaling) → scale to [0,1] → **ImageNet** mean/std normalization.  
   `pipeline/preprocess.py`

2. **Shared backbone**  
   **EfficientNet-B0** (ImageNet, frozen): **`features`** output (1280-D) + **1×1 neck** → **64** channels (e.g. 9×9 at 288×288 input).  
   `pipeline/backbone.py`

3. **Random projection**  
   All patch vectors from all calibration images → **fit** `SparseRandomProjection` once (dimension capped by sample count and channel count).  
   `pipeline/patchcore_branch.py` (`fit_projector`)

4. **Memory bank**  
   Projected vectors concatenated; if longer than **50,000**, random subsample.  
   `set_memory_bank` in `engine.py`

5. **Threshold**  
   For each calibration image: raw k-NN map → **`anomaly_global_score`** (mean of top fraction of values).  
   **Threshold** = chosen **percentile** of those scores (default **97th**).  
   `pipeline/fusion.py`, `engine.py` (`calibrate`)

6. **State (`state.pt`)**  
   Saves **`schema_version`: 3**, **`backbone`**: `efficientnet_b0`, neck, projector, normalized memory bank, threshold, `preprocess`, `input_size` (default **288**), `score_top_fraction`, `knn_k`.  
   **Legacy:** `flow` payloads, **`schema_version` &lt; 3**, or a mismatched **`backbone`** (e.g. ResNeXt) — **recalibrate**.

---

## 4. Phase B — Detection (test image)

1. Preprocess (same as calibration); optional **ROI**.  
2. Backbone → feature map.  
3. PatchCore **k-NN** raw distance map (upsampled for viz/boxes).  
4. **Global score** = mean of top ~2% of map; **alert** if score **>** threshold.  
5. If above threshold, **localize** on upsampled map (`pipeline/localize.py`).  
6. Heatmap blend + optional boxes (`fused_map_to_heatmap_overlay` still names the map tensor for visualization).

---

## 5. Phase C — Optional feedback (“confirm normal”)

**Refresh memory bank:** append a random subset of patches from a trusted normal frame (caps in `engine.py`). **Threshold is not recomputed** automatically.

---

## 6. Where the code lives

| Stage | Main modules |
|--------|----------------|
| Preprocess | `pipeline/preprocess.py` |
| Backbone | `pipeline/backbone.py` |
| PatchCore | `pipeline/patchcore_branch.py` |
| Global score from raw map | `pipeline/fusion.py` (`anomaly_global_score`) |
| Optional multi-branch fuse | `pipeline/fusion.py` (`fuse_maps`, for future use) |
| Boxes + heatmap | `pipeline/localize.py` |
| Orchestration | `engine.py` |
| HTTP API | `api/main.py` |
| UI | `streamlit_app.py` |

---

## 7. Operational notes

Same as before: **calibration diversity** matters; **max** over the map is sensitive; tune **percentile** and use **refresh bank** for drift.

---

## 8. Related assets

- `README.md`  
- `Dockerfile`, `docker-compose.yml`
