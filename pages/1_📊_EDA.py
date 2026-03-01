from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px

from utils.pipeline import PipelineConfig, run_pipeline


st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")

with open("assets/styles.css", "r", encoding="utf-8") as f:
    st.markdown(f.read(), unsafe_allow_html=True)

st.title("📊 Exploración de Datos (EDA)")

with st.sidebar:
    st.header("Configuración")
    csv_path = st.text_input("CSV", value="consumo_agua.csv")
    freq = st.selectbox("Frecuencia", ["D", "W", "M"], index=0)
    st.divider()
    st.caption("Tip: si tu CSV cambia de nombre, actualizalo aquí.")

cfg = PipelineConfig(csv_path=csv_path, freq=freq)


@st.cache_data(show_spinner=True)
def _load_pipeline(cfg_dict: dict) -> dict:
    # cache-friendly (dataclass no es hashable por default en streamlit)
    cfg_obj = PipelineConfig(**cfg_dict)
    return run_pipeline(cfg_obj, forecast_steps=30)


pipe = _load_pipeline(cfg.__dict__)

df_clean: pd.DataFrame = pipe["eda"]["df"]
ts: pd.Series = pipe["ts"]

c1, c2, c3 = st.columns(3)
c1.metric("Filas", f"{len(df_clean):,}")
c2.metric("Columnas", f"{df_clean.shape[1]}")
c3.metric("Rango de fechas", f"{ts.index.min().date()} → {ts.index.max().date()}")

st.subheader("Serie temporal")
fig = px.line(
    ts.reset_index().rename(columns={"index": "fecha", ts.name: "valor"}),
    x="fecha",
    y="valor",
    title="Consumo de agua (serie limpia)",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Nulos (antes vs después de eliminar duplicados)")
missing_before = pipe["eda"]["missing_before"].reset_index()
missing_before.columns = ["columna", "nulos_antes"]

missing_after = pipe["eda"]["missing_after"].reset_index()
missing_after.columns = ["columna", "nulos_despues"]

missing = missing_before.merge(missing_after, on="columna", how="outer").fillna(0)
st.dataframe(missing, use_container_width=True, hide_index=True)

st.subheader("Resumen estadístico (numéricas)")
st.dataframe(pipe["eda"]["describe"], use_container_width=True)

with st.expander("Ver muestra de datos limpios"):
    st.dataframe(df_clean.head(30), use_container_width=True)
