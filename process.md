# Process flow — `anamoly_2`

This document describes **how the conveyor foreign-object system works end-to-end** with **PatchCore + FastFlow** and **fused** scoring: **calibration** (normal images only), **detection**, and **outputs** (heatmap, boxes, alert).

---

## 1. High-level idea

The system is **unsupervised**: it does not learn class names like “screw” or “stone.” It builds a **memory bank** of patch features from **normal** conveyor images (**PatchCore**), trains a **normalizing flow** on normal neck features (**FastFlow**), then flags frames where the **fused** anomaly map is unusually high.

- **PatchCore branch:** backbone features per spatial location are **random-projected**, then compared to the **memory bank** via **k-nearest-neighbor distances** → a **raw k-NN score map** (higher = less like stored normals).
- **FastFlow branch:** same neck tensor → **negative log-likelihood** map under a flow fit on normals (higher = less likely under the normal density).
- **Fusion (global alert score):** each branch map is σ-normalized using pooled calibration statistics. **PatchCore** uses raw k-NN distances. **FastFlow** uses **NLL minus its spatial mean** (so the field isn’t uniformly negative). The **combined score** is the **weighted mean** of the two branch **scalar** scores (each = mean of top ~5% of that branch’s normalized map). **Pixel-wise** weighted sum is **not** used for the threshold — it could wash out when the two branches peak in different places, or go to **zero** if both UI weights were 0.
- **Localization / heatmap:** **element-wise max** of the two σ-normalized maps so either branch can highlight a foreign object.
- **Global score:** the combined scalar above (not a second pass on a pixel-fused map).
- **L2-normalized** projected patch vectors so k-NN reflects **angular** similarity (PatchCore-style).
- **Decision:** that scalar is compared to a **threshold** from **normal-only** calibration (default: **97th percentile** of calibration scores on the fused map).
- **Localization:** the **fused** map is upsampled for viz; if the frame is flagged, it is **thresholded locally**, morphed, and **connected components** yield **axis-aligned bounding boxes**.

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
    FF[FastFlow: NLL map]
    FUSE[σ-normalize each branch; scalar fuse + max map for viz]
    TOPM[Global score = weighted mean of branch scores]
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
  NECK --> PC --> FUSE
  NECK --> FF --> FUSE
  FUSE --> TOPM --> THR
  THR --> HM
  THR --> BB
  THR --> ALERT
```

Calibration uses **normal images** to fit the **projector**, build the **memory bank**, **train FastFlow**, and compute the **threshold** on fused maps. Detection reuses those artifacts (including fusion weights saved in `state.pt`).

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

5. **FastFlow**  
   Adam on flow parameters for **`fastflow_epochs`** passes over calibration feature tensors (detached); loss = mean NLL.  
   `pipeline/fastflow_branch.py`, `engine.py`

6. **Branch score scales**  
   PatchCore: pooled std over all calibration **raw** map pixels. FastFlow: pooled std over **mean-removed** map pixels (same transform as at inference). Min std 1e-3.

7. **Threshold**  
   Per calibration image: branch scalars → weighted combined score → **`threshold`** = percentile of those values.  
   `pipeline/fusion.py` (`anomaly_global_score`), `engine.py`

8. **State (`state.pt`)**  
   **`schema_version`: 6** — scales, FastFlow, scalar-fused scoring semantics.  
   **Legacy:** **v5** and below — **recalibrate**. Mismatched **`backbone`** — **recalibrate**.

---

## 4. Phase B — Detection (test image)

1. Preprocess (same as calibration); optional **ROI**.  
2. Backbone → feature map.  
3. PatchCore **k-NN** map + FastFlow **NLL** map (FastFlow **demeaned** spatially) → σ-normalize with saved scales.  
4. **Global score** = weighted mean of each branch’s top-fraction statistic; **alert** if score **>** threshold.  
5. If above threshold, **localize** on upsampled **max(branch maps)** (`pipeline/localize.py`).  
6. Heatmap blend + optional boxes (`fused_map_to_heatmap_overlay`).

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
| FastFlow | `pipeline/fastflow_model.py`, `pipeline/fastflow_branch.py` |
| Branch scores + fusion | `pipeline/fusion.py` (`anomaly_global_score`), `engine.py` |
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
