"""
Streamlit UI: calibrate on normal images, then run detection with heatmap and boxes.

  cd anamoly_2
  streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from engine import ConveyorAnomalyEngine, image_bytes_to_bgr
from pipeline.preprocess import PreprocessConfig

STATE_DEFAULT = _ROOT / "artifacts" / "state.pt"


def _json_safe(obj):
    """Convert numpy scalars / arrays so ``st.json`` shows numbers, not null."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
SAVED_INPUTS_DEFAULT = _ROOT / "saved_runs" / "inputs"
SAVED_OUTPUTS_DEFAULT = _ROOT / "saved_runs" / "outputs"

# Max side of preview image (inference always uses full resolution).
_ROI_PREVIEW_MAX_SIDE = 720


def rect_dict_to_roi_box(rect: dict | None, w0: int, h0: int) -> tuple[int, int, int, int] | None:
    """
    Convert ``streamlit_cropper`` box (left, top, width, height in **full-image** pixels) to
    ``(x1, y1, x2, y2)``. Returns ``None`` if invalid or effectively the whole frame.
    """
    if not rect or not isinstance(rect, dict):
        return None
    try:
        left = int(rect["left"])
        top = int(rect["top"])
        rw = int(rect["width"])
        rh = int(rect["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if rw < 2 or rh < 2:
        return None
    x1 = max(0, min(left, w0 - 1))
    y1 = max(0, min(top, h0 - 1))
    x2 = max(x1 + 1, min(left + rw, w0))
    y2 = max(y1 + 1, min(top + rh, h0))
    area = (x2 - x1) * (y2 - y1)
    if area >= int(w0 * h0 * 0.97):
        return None
    return (x1, y1, x2, y2)


def resize_for_preview(bgr: np.ndarray, max_side: int) -> tuple[np.ndarray, int, int]:
    h0, w0 = bgr.shape[:2]
    m = max(h0, w0)
    if m <= max_side:
        return bgr.copy(), w0, h0
    scale = max_side / m
    wd, hd = int(round(w0 * scale)), int(round(h0 * scale))
    return cv2.resize(bgr, (wd, hd), interpolation=cv2.INTER_AREA), wd, hd


@st.cache_resource
def get_engine():
    return ConveyorAnomalyEngine()


def main():
    st.set_page_config(page_title="Conveyor foreign object (anamoly_2)", layout="wide")
    st.title("Conveyor belt — foreign object detection")
    st.caption(
        "Dual branch: **PatchCore** (k-NN on projected patches) + **FastFlow** (normalizing flow NLL on neck features), "
        "fused with z-normalized weighted sum. Frozen EfficientNet-B0 + 1×1 neck. "
        "Calibrate only on **normal** conveyor images, then test with images that may contain foreign objects."
    )

    eng = get_engine()
    if "calibrated" not in st.session_state:
        st.session_state.calibrated = eng.calibrated

    with st.sidebar:
        st.header("Settings")
        st.subheader("Preprocessing (calibration)")
        st.caption(
            "Applied when you **Run calibration**. Detection uses the pipeline saved in the model / state file."
        )
        pc_clahe = st.checkbox("CLAHE (LAB local contrast)", value=True)
        pc_clip = st.slider("CLAHE clip limit", 1.0, 4.0, 2.0, 0.5)
        pc_tile = st.selectbox("CLAHE tile grid", [4, 8, 16], index=1)
        pc_bilateral = st.checkbox("Bilateral denoise (slower)", value=False)
        pc_unsharp = st.checkbox("Unsharp mask (sharpen)", value=False)
        st.subheader("FastFlow + fusion (calibration)")
        ff_epochs = st.slider("FastFlow training epochs", 5, 80, 25, help="More epochs can fit normals tighter; too many may overfit.")
        ff_lr = st.select_slider("FastFlow learning rate", options=[1e-4, 3e-4, 1e-3, 3e-3], value=1e-3)
        w_pc = st.slider("Fusion weight PatchCore", 0.0, 1.0, 0.5, 0.05)
        w_ff = st.slider("Fusion weight FastFlow", 0.0, 1.0, 0.5, 0.05)
        st.caption(
            "Global score = weighted mean of each branch’s map statistic. "
            "If both weights are 0, they default to 0.5 each. Heatmap uses **max** of the two σ-normalized maps."
        )
        st.subheader("Detection")
        percentile = st.slider(
            "Normal score percentile (threshold)",
            90,
            99,
            97,
            help="Lower = stricter threshold = more alerts (may add false positives).",
        )
        sens = st.slider("Localization sensitivity (percentile)", 80, 98, 92)
        min_area = st.number_input("Min bbox area (pixels)", 30, 2000, 80, step=10)
        st.caption("After each detection, the **original** frame and **result** (heatmap + boxes) are saved here.")
        save_inputs_dir = st.text_input("Save folder — input images", value=str(SAVED_INPUTS_DEFAULT))
        save_outputs_dir = st.text_input("Save folder — output images", value=str(SAVED_OUTPUTS_DEFAULT))
        state_path = st.text_input("State file", value=str(STATE_DEFAULT))
        if st.button("Load state from disk"):
            p = Path(state_path)
            if not p.is_file():
                st.error("File not found.")
            else:
                eng.load(p)
                st.session_state.calibrated = True
                st.success("Loaded.")

    tab_cal, tab_det, tab_api = st.tabs(["Calibrate (normals)", "Detect", "API hints"])

    with tab_cal:
        st.subheader("Upload normal conveyor images")
        st.write("Use **at least two** images with only normal product/belt (no foreign objects).")
        up = st.file_uploader("Normal images", type=["png", "jpg", "jpeg", "webp", "bmp"], accept_multiple_files=True)
        run_cal = st.button("Run calibration", type="primary")
        if run_cal:
            if not up or len(up) < 2:
                st.error("Upload at least 2 images.")
            else:
                imgs = []
                for f in up:
                    imgs.append(image_bytes_to_bgr(f.getvalue()))
                eng.preprocess_config = PreprocessConfig(
                    use_clahe=pc_clahe,
                    clahe_clip_limit=float(pc_clip),
                    clahe_tile=int(pc_tile),
                    use_bilateral=pc_bilateral,
                    use_unsharp=pc_unsharp,
                )
                try:
                    with st.spinner("Calibrating (PatchCore bank + FastFlow + fused threshold)…"):
                        info = eng.calibrate(
                            imgs,
                            percentile=float(percentile),
                            fastflow_epochs=int(ff_epochs),
                            fastflow_lr=float(ff_lr),
                            fusion_weight_patchcore=float(w_pc),
                            fusion_weight_fastflow=float(w_ff),
                        )
                except Exception as e:
                    st.exception(e)
                else:
                    Path(state_path).parent.mkdir(parents=True, exist_ok=True)
                    eng.save(state_path)
                    st.session_state.calibrated = True
                    scores = [float(x) for x in info["calibration_scores"]]
                    st.session_state["last_calibration_scores"] = scores
                    st.session_state["last_calibration_info"] = _json_safe(info)
                    st.session_state["last_calibration_banner"] = (
                        f"Done. Threshold={info['threshold']:.4f} (p{percentile}), "
                        f"memory bank={info['memory_bank']} patches. Saved to `{state_path}`."
                    )
                    st.success(st.session_state["last_calibration_banner"])

        # Outside the button branch: Streamlit resets button to False on the next rerun, which
        # would otherwise wipe all widgets that were only drawn inside ``if st.button``.
        last_scores = st.session_state.get("last_calibration_scores")
        last_info = st.session_state.get("last_calibration_info")
        if last_scores:
            if not run_cal and st.session_state.get("last_calibration_banner"):
                st.info(st.session_state["last_calibration_banner"])
            st.caption(
                "Per-image **fused** score (mean of top ~2% of the map). "
                "PatchCore and FastFlow maps are scaled by pooled calibration σ, then weighted — "
                "so scores stay comparable across frames (unlike per-image z-norm before fusion)."
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Min (cal images)", f"{min(last_scores):.4f}")
            with c2:
                st.metric("Max (cal images)", f"{max(last_scores):.4f}")
            with c3:
                thr = last_info.get("threshold") if last_info else None
                st.metric("Threshold", f"{float(thr):.4f}" if thr is not None else "—")
            lines = "\n".join(f"{i + 1}. **{s:.6f}**" for i, s in enumerate(last_scores))
            st.markdown(lines)
            st.dataframe(
                {
                    "Image": [str(i + 1) for i in range(len(last_scores))],
                    "Score": last_scores,
                },
                hide_index=True,
                use_container_width=True,
            )
            if last_info:
                with st.expander("Full calibration details (JSON)", expanded=False):
                    st.json(last_info)

    with tab_det:
        if not eng.calibrated:
            st.warning("Calibrate first or load a state file from the sidebar.")
        st.subheader("Test image and ROI")
        tfile = st.file_uploader("Image to inspect", type=["png", "jpg", "jpeg", "webp", "bmp"])
        if tfile and eng.calibrated:
            raw_bytes = tfile.getvalue()
            file_sig = f"{tfile.name}:{len(raw_bytes)}"
            if st.session_state.get("_det_file_sig") != file_sig:
                st.session_state["_det_file_sig"] = file_sig
                st.session_state["det_roi_ui_nonce"] = int(st.session_state.get("det_roi_ui_nonce", 0)) + 1
                for k in ("det_out_rgb", "det_in_rgb", "det_roi_label", "det_saved_paths", "det_metrics"):
                    st.session_state.pop(k, None)

            bgr = image_bytes_to_bgr(raw_bytes)
            h0, w0 = bgr.shape[:2]
            rk = st.session_state.get("det_roi_ui_nonce", 0)
            pil_full = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            st.caption(
                f"Full-resolution size: **{w0}×{h0}** px. Side‑by‑side input/output below updates after **Run detection**."
            )
            region_mode = st.radio(
                "Analysis region",
                ["Entire image", "Crop ROI (drag handles on preview)"],
                horizontal=True,
                key=f"det_region_{rk}",
            )

            crop_rect: dict | None = None
            if region_mode.startswith("Entire"):
                disp_bgr, _, _ = resize_for_preview(bgr, _ROI_PREVIEW_MAX_SIDE)
                st.image(
                    cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB),
                    caption="Input preview (full frame will be analyzed)",
                    use_container_width=True,
                )
            else:
                st.caption(
                    "Drag the orange box to choose the belt / product area. Coordinates are mapped to the **full** image for inference."
                )
                crop_rect = st_cropper(
                    pil_full,
                    realtime_update=True,
                    box_color="#FF8800",
                    aspect_ratio=None,
                    return_type="box",
                    key=f"det_st_crop_{rk}",
                )

            run_det = st.button("Run detection", type="primary", key="run_detection_roi")
            if run_det:
                roi_box = None
                if region_mode.startswith("Crop") and isinstance(crop_rect, dict):
                    roi_box = rect_dict_to_roi_box(crop_rect, w0, h0)

                roi_label = (
                    f"ROI ({roi_box[0]}, {roi_box[1]}) → ({roi_box[2]}, {roi_box[3]})"
                    if roi_box
                    else "Full image"
                )
                st.session_state["det_roi_label"] = roi_label
                with st.spinner("Running inference…"):
                    out = eng.detect(
                        bgr,
                        roi_box=roi_box,
                        sensitivity_percentile=float(sens),
                        min_bbox_area=int(min_area),
                    )

                vis_in = bgr.copy()
                if roi_box:
                    x1, y1, x2, y2 = roi_box
                    t = max(2, min(w0, h0) // 400)
                    cv2.rectangle(vis_in, (x1, y1), (x2, y2), (0, 200, 255), t)
                in_prev, _, _ = resize_for_preview(vis_in, _ROI_PREVIEW_MAX_SIDE)
                out_prev, _, _ = resize_for_preview(out["image_bgr"], _ROI_PREVIEW_MAX_SIDE)
                st.session_state["det_in_rgb"] = cv2.cvtColor(in_prev, cv2.COLOR_BGR2RGB)
                st.session_state["det_out_rgb"] = cv2.cvtColor(out_prev, cv2.COLOR_BGR2RGB)
                st.session_state["det_metrics"] = {
                    "score": float(out["score"]),
                    "threshold": float(out["threshold"]),
                    "alert": bool(out["alert"]),
                    "n_boxes": len(out["boxes_xywh"]),
                }

                in_root = Path(save_inputs_dir).expanduser()
                out_root = Path(save_outputs_dir).expanduser()
                in_root.mkdir(parents=True, exist_ok=True)
                out_root.mkdir(parents=True, exist_ok=True)
                orig_name = Path(tfile.name)
                stem = orig_name.stem or "frame"
                ext = orig_name.suffix.lower() if orig_name.suffix else ".png"
                if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    ext = ".png"
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                in_path = in_root / f"{ts}_{stem}{ext}"
                out_path = out_root / f"{ts}_{stem}_result.png"
                cv2.imwrite(str(in_path), bgr)
                cv2.imwrite(str(out_path), out["image_bgr"])
                st.session_state["det_saved_paths"] = (str(in_path), str(out_path))
                st.rerun()

            st.divider()
            st.markdown("**Input vs output**")
            col_in, col_out = st.columns(2, gap="medium")
            with col_in:
                in_rgb = st.session_state.get("det_in_rgb")
                if in_rgb is not None:
                    st.image(in_rgb, caption="Input (ROI outline if cropped)", use_container_width=True)
                else:
                    st.info("Run **Run detection** to show the analyzed input here.")
            with col_out:
                out_rgb = st.session_state.get("det_out_rgb")
                if out_rgb is not None:
                    st.image(out_rgb, caption="Output (heatmap + boxes)", use_container_width=True)
                else:
                    st.info("Run **Run detection** to show the result here.")

            st.divider()
            st.markdown("**Results**")
            paths = st.session_state.get("det_saved_paths")
            if paths:
                st.caption(f"Saved input: `{paths[0]}` · Saved output: `{paths[1]}`")
            roi_lbl = st.session_state.get("det_roi_label")
            if roi_lbl:
                st.caption(f"Region: **{roi_lbl}**")

            dm = st.session_state.get("det_metrics")
            if dm:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("Score", f"{dm['score']:.4f}")
                with m2:
                    st.metric("Threshold", f"{dm['threshold']:.4f}")
                with m3:
                    st.metric("Alert", "YES" if dm["alert"] else "no")
                with m4:
                    st.metric("Foreign objects detected", dm["n_boxes"])
            else:
                st.caption("Run detection to populate scores.")

    with tab_api:
        st.markdown(
            """
Start the API from the `anamoly_2` folder:

```bash
cd anamoly_2
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- `GET /health` — calibration status  
- `POST /calibrate` — multipart `files`; query `use_clahe`, `use_bilateral`, `use_unsharp`, `percentile`, `fastflow_epochs`, `fastflow_lr`, `fusion_w_pc`, `fusion_w_ff`  
- `POST /detect` — multipart `file`; optional query overrides for preprocess flags (omit to use state.pt pipeline)  
- **Streamlit Detect tab** — optional **interactive crop ROI** (`streamlit-cropper`) or full image; **input / output** shown side by side after detection.

Optional env: `ANOMOLY2_STATE` (path to `state.pt`), `ANOMOLY2_DEVICE=cuda`.
            """
        )


main()
