from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px

from utils.pipeline import PipelineConfig, run_pipeline


st.set_page_config(page_title="Model Performance", page_icon="🏆", layout="wide")

with open("assets/styles.css", "r", encoding="utf-8") as f:
    st.markdown(f.read(), unsafe_allow_html=True)

st.title("🏆 Rendimiento del Modelo")

with st.sidebar:
    st.header("Configuración")
    csv_path = st.text_input("CSV", value="consumo_agua.csv")
    freq = st.selectbox("Frecuencia", ["D", "W", "M"], index=0)

    st.subheader("Validación temporal (rolling)")
    initial = st.number_input("Initial (train size)", min_value=50, value=700, step=50)
    horizon = st.number_input("Horizon (test size)", min_value=1, value=30, step=1)
    step = st.number_input("Step", min_value=1, value=30, step=1)

    st.subheader("Estacionalidad")
    m = st.number_input("m (season length)", min_value=1, value=7, step=1)

    st.subheader("Métrica")
    metric = st.selectbox("Metric", ["rmse", "mae", "mape", "mse"], index=0)

cfg = PipelineConfig(
    csv_path=csv_path,
    freq=freq,
    initial=int(initial),
    horizon=int(horizon),
    step=int(step),
    m=int(m),
    metric=metric,
)


@st.cache_data(show_spinner=True)
def _load_pipeline(cfg_dict: dict) -> dict:
    cfg_obj = PipelineConfig(**cfg_dict)
    return run_pipeline(cfg_obj, forecast_steps=30)


pipe = _load_pipeline(cfg.__dict__)
results: pd.DataFrame = pipe["model_results"]
best = pipe["best"]

c1, c2 = st.columns([2, 1])
with c1:
    st.subheader("Tabla de resultados (CV temporal)")
    st.dataframe(results, use_container_width=True, hide_index=True)

with c2:
    st.subheader("Mejor modelo")
    st.metric("Modelo", best["model"])
    st.metric(f"Mean {cfg.metric.upper()}", f"{best['score']:.4f}")
    st.caption(f"Parámetros: {best.get('fit_kwargs', {})}")

st.subheader("Comparación visual")
fig = px.bar(
    results,
    x="model",
    y="mean_score",
    title=f"CV Mean {cfg.metric.upper()} (menor es mejor)",
)
st.plotly_chart(fig, use_container_width=True)
