from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"


@st.cache_data
def read_report(name: str) -> pd.DataFrame:
    path = REPORT_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


st.set_page_config(page_title="Hyperspectral Crop Stress", layout="wide")
st.title("Hyperspectral Crop Stress Classification")
st.caption("Model comparison, spectral-spatial ablations, band explanations, and field map review.")

models = read_report("model_summary.csv")
importance = read_report("band_importance.csv")
ablation = read_report("ablation_study.csv")
signatures = read_report("spectral_signatures.csv")
stress_map = read_report("stress_map_summary.csv")
pca_map = read_report("pca_field_map.csv")

if models.empty:
    st.warning("Run `python -m src.pipeline --config configs/default.yaml` before opening the dashboard.")
    st.stop()

best = models.iloc[0]
cols = st.columns(4)
cols[0].metric("Best Model", best["model"])
cols[1].metric("Macro F1", f"{best['macro_f1']:.3f}")
cols[2].metric("Accuracy", f"{best['accuracy']:.3f}")
cols[3].metric("Augmentation", str(best["augmentation"]))

tab_models, tab_bands, tab_field = st.tabs(["Models", "Spectral Drivers", "Field Map"])

with tab_models:
    st.dataframe(models, width="stretch")
    st.plotly_chart(px.bar(models, x="model", y="macro_f1", color="accuracy"), width="stretch")
    st.subheader("Ablation")
    st.dataframe(ablation, width="stretch")
    st.plotly_chart(px.bar(ablation, x="experiment", y="macro_f1", color="accuracy"), width="stretch")

with tab_bands:
    st.dataframe(importance, width="stretch")
    st.plotly_chart(px.bar(importance.head(20), x="feature", y="importance"), width="stretch")
    if not signatures.empty:
        st.plotly_chart(
            px.line(signatures, x="wavelength_nm", y="mean_reflectance", color="class_name"),
            width="stretch",
        )

with tab_field:
    st.dataframe(stress_map, width="stretch")
    if not pca_map.empty:
        st.plotly_chart(
            px.scatter(
                pca_map.sample(min(len(pca_map), 1800), random_state=2),
                x="x",
                y="y",
                color="class_name",
                size=pca_map.sample(min(len(pca_map), 1800), random_state=2)["pc1"].abs() + 0.1,
                title="PCA field map sample",
            ),
            width="stretch",
        )
