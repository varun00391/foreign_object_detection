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

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from engine import ConveyorAnomalyEngine, bgr_to_png_bytes, image_bytes_to_bgr
from pipeline.preprocess import PreprocessConfig

STATE_DEFAULT = _ROOT / "artifacts" / "state.pt"
SAVED_INPUTS_DEFAULT = _ROOT / "saved_runs" / "inputs"
SAVED_OUTPUTS_DEFAULT = _ROOT / "saved_runs" / "outputs"


@st.cache_resource
def get_engine():
    return ConveyorAnomalyEngine()


def main():
    st.set_page_config(page_title="Conveyor foreign object (anamoly_2)", layout="wide")
    st.title("Conveyor belt — foreign object detection")
    st.caption(
        "PatchCore-style pipeline: k-NN patch distances on a frozen EfficientNet-B0 backbone + 1×1 neck. "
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
        if st.button("Run calibration", type="primary"):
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
                with st.spinner("Calibrating (PatchCore memory bank + threshold)…"):
                    info = eng.calibrate(imgs, percentile=float(percentile))
                Path(state_path).parent.mkdir(parents=True, exist_ok=True)
                eng.save(state_path)
                st.session_state.calibrated = True
                st.success(
                    f"Done. Threshold={info['threshold']:.4f} (p{percentile}), "
                    f"memory bank={info['memory_bank']} patches. Saved to `{state_path}`."
                )
                st.json({k: v for k, v in info.items() if k != "calibration_scores"})
                st.caption("Calibration scores (per image, robust aggregate of raw k-NN map):")
                st.write(np.array(info["calibration_scores"]))

    with tab_det:
        if not eng.calibrated:
            st.warning("Calibrate first or load a state file from the sidebar.")
        st.subheader("Test image")
        tfile = st.file_uploader("Image to inspect", type=["png", "jpg", "jpeg", "webp", "bmp"])
        if tfile and eng.calibrated and st.button("Run detection"):
            bgr = image_bytes_to_bgr(tfile.getvalue())
            with st.spinner("Running PatchCore inference…"):
                out = eng.detect(
                    bgr,
                    sensitivity_percentile=float(sens),
                    min_bbox_area=int(min_area),
                )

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
            st.info(f"Saved input: `{in_path}`  \nSaved output: `{out_path}`")

            col1, col2 = st.columns(2)
            with col1:
                rgb = cv2.cvtColor(out["image_bgr"], cv2.COLOR_BGR2RGB)
                st.image(rgb, caption="Overlay + boxes (no labels)", use_container_width=True)
            with col2:
                n_foreign = len(out["boxes_xywh"])
                st.metric("Anomaly score", f"{out['score']:.4f}")
                st.metric("Threshold", f"{out['threshold']:.4f}")
                st.metric("Alert", "YES" if out["alert"] else "no")
                st.metric("Foreign objects detected", n_foreign)
            png = bgr_to_png_bytes(out["image_bgr"])
            st.download_button("Download result PNG", data=png, file_name="detection_result.png", mime="image/png")

        if eng.calibrated:
            st.subheader("Confirm normal (refresh memory bank)")
            st.caption("Use a frame you are sure is normal to slowly adapt the PatchCore bank.")
            cref = st.file_uploader("Confirmed normal frame", type=["png", "jpg", "jpeg"], key="cref")
            if cref and st.button("Refresh bank"):
                eng.refresh_bank_with_confirmed_normal(image_bytes_to_bgr(cref.getvalue()))
                eng.save(state_path)
                st.success("Bank updated and state saved.")

    with tab_api:
        st.markdown(
            """
Start the API from the `anamoly_2` folder:

```bash
cd anamoly_2
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

- `GET /health` — calibration status  
- `POST /calibrate` — multipart `files`; query `use_clahe` (default true), `use_bilateral`, `use_unsharp`, `percentile`  
- `POST /detect` — multipart `file`; optional query overrides for preprocess flags (omit to use state.pt pipeline)  
- `POST /refresh_bank` — confirmed normal image  

Optional env: `ANOMOLY2_STATE` (path to `state.pt`), `ANOMOLY2_DEVICE=cuda`.
            """
        )


main()
