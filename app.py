from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src import BiomassPredictor, TARGETS5, find_weights_dir


st.set_page_config(
    page_title="CSIRO - Image2Biomass Prediction",
    layout="wide",
)

CSS = """
<style>
:root {
  --card-bg: rgba(255,255,255,0.65);
  --card-border: rgba(30, 41, 59, 0.10);
  --shadow: 0 10px 25px rgba(2, 6, 23, 0.08);
}
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
[data-testid="stAppViewContainer"]{
  background: radial-gradient(1200px 600px at 10% 0%, rgba(16,185,129,0.18), transparent 55%),
              radial-gradient(900px 500px at 90% 10%, rgba(59,130,246,0.16), transparent 55%),
              linear-gradient(180deg, rgba(241,245,249,0.65), rgba(248,250,252,1));
}
div[data-testid="stSidebarContent"]{
  background: linear-gradient(180deg, rgba(255,255,255,0.85), rgba(255,255,255,0.65));
}
.card {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 18px;
  padding: 18px 18px;
  box-shadow: var(--shadow);
}
.kpi {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 12px;
}
.kpi .k {
  background: rgba(255,255,255,0.75);
  border: 1px solid rgba(2,6,23,0.08);
  border-radius: 14px;
  padding: 12px 12px;
  box-shadow: 0 6px 16px rgba(2, 6, 23, 0.06);
}
.k .t { font-size: 0.82rem; opacity: 0.75; }
.k .v { font-size: 1.25rem; font-weight: 700; margin-top: 4px; }
.small { font-size: 0.9rem; opacity: 0.8; }
hr { border: none; border-top: 1px solid rgba(2,6,23,0.08); margin: 14px 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def _find_local_weights_dir() -> Path | None:
    """
    Auto-detect weights directory relative to app.py location.
    Supports: weights / Weights / Weigts / weigts
    Also tries passing project root to find_weights_dir (if it searches inside root).
    """
    root = Path(__file__).resolve().parent

    # Try project root (some implementations search inside root)
    try:
        return find_weights_dir(root)
    except Exception:
        pass

    # Try common folder spellings
    for folder in ["weights", "Weights", "Weigts", "weigts"]:
        cand = root / folder
        if cand.exists():
            try:
                return find_weights_dir(cand)
            except Exception:
                continue

    return None


@st.cache_resource(show_spinner=False)
def _load_predictor(weights_dir_str: str, device: str) -> BiomassPredictor:
    return BiomassPredictor(Path(weights_dir_str), device=device)


def _predict_df(predictor: BiomassPredictor, images: list[Image.Image], names: list[str]) -> pd.DataFrame:
    out = predictor.predict(images)
    pred5 = out["pred5"]
    df = pd.DataFrame(pred5, columns=TARGETS5)
    df.insert(0, "image_name", names)
    return df


st.title("CSIRO - Image2Biomass Prediction")

with st.sidebar:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Model assets")

    device = "cuda" if (st.toggle("Use CUDA", value=False) and torch.cuda.is_available()) else "cpu"
    st.caption(f"Device: `{device}`")

    wdir = _find_local_weights_dir()
    if wdir is None:
        st.markdown("<div class='small'>Status: <b>Not loaded</b></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.error("Weights not found.")
        st.info(
            "Put checkpoints in a folder next to app.py named `weights/`.\n\n"
            "Expected files like:\n"
            "- aux_fold1_*.pth ... aux_fold5_*.pth\n"
            "- main_fold1_*.pth ... main_fold5_*.pth\n"
            "- pretrained_*.pth (if required)\n"
        )
        st.stop()

    st.markdown(f"<div class='small'>Status: <b>Loaded from `{wdir}`</b></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

predictor = _load_predictor(str(wdir), device=device)

tab1, tab2 = st.tabs(["Single", "Batch"])

with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.2], gap="large")

    with c1:
        up = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp"])
        target_focus = st.selectbox("Target focus", TARGETS5, index=4)

        if up is None:
            st.markdown("</div>", unsafe_allow_html=True)
            st.stop()

        img = Image.open(up).convert("RGB")
        st.image(img, caption=up.name, use_container_width=True)

    with c2:
        df = _predict_df(predictor, [img], [up.name])
        row = df.iloc[0].to_dict()

        st.markdown("<div class='kpi'>", unsafe_allow_html=True)
        for t in TARGETS5:
            v = float(row[t])
            st.markdown(
                f"<div class='k'><div class='t'>{t}</div><div class='v'>{v:,.3f}</div></div>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='small'>Focus: <b>{target_focus}</b> = {float(row[target_focus]):,.3f}</div>",
            unsafe_allow_html=True,
        )

        st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Batch predictions")

    ups = st.file_uploader("Images", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
    if not ups:
        st.markdown("</div>", unsafe_allow_html=True)
        st.stop()

    images = [Image.open(u).convert("RGB") for u in ups]
    names = [u.name for u in ups]

    df = _predict_df(predictor, images, names)
    st.dataframe(df, use_container_width=True, hide_index=True)

    target_col = st.selectbox("Download target column", TARGETS5, index=4)

    wide_csv = df.to_csv(index=False).encode("utf-8")
    long = df.melt(id_vars=["image_name"], value_vars=TARGETS5, var_name="target_name", value_name="target")
    long_csv = long.to_csv(index=False).encode("utf-8")
    one = df[["image_name", target_col]].rename(columns={target_col: "target"}).to_csv(index=False).encode("utf-8")

    c1, c2, c3 = st.columns(3)
    c1.download_button("Download (wide CSV)", wide_csv, file_name="predictions_wide.csv", mime="text/csv")
    c2.download_button("Download (long CSV)", long_csv, file_name="predictions_long.csv", mime="text/csv")
    c3.download_button(f"Download ({target_col})", one, file_name=f"pred_{target_col}.csv", mime="text/csv")

    st.markdown("</div>", unsafe_allow_html=True)
