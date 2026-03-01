from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px

from utils.pipeline import PipelineConfig, run_pipeline
from time_series import make_event_series, roc_auc


st.set_page_config(page_title="Predictions", page_icon="📈", layout="wide")

with open("assets/styles.css", "r", encoding="utf-8") as f:
    st.markdown(f.read(), unsafe_allow_html=True)

st.title("📈 Predicciones")

with st.sidebar:
    st.header("Configuración")
    csv_path = st.text_input("CSV", value="consumo_agua.csv")
    freq = st.selectbox("Frecuencia", ["D", "W", "M"], index=0)

    st.subheader("Pronóstico")
    steps = st.number_input("Forecast steps", min_value=1, value=30, step=1)

    st.subheader("Estacionalidad")
    m = st.number_input("m (season length)", min_value=1, value=7, step=1)

cfg = PipelineConfig(csv_path=csv_path, freq=freq, m=int(m))


@st.cache_data(show_spinner=True)
def _load_pipeline(cfg_dict: dict, steps: int) -> dict:
    cfg_obj = PipelineConfig(**cfg_dict)
    return run_pipeline(cfg_obj, forecast_steps=int(steps))


pipe = _load_pipeline(cfg.__dict__, int(steps))
ts: pd.Series = pipe["ts"]
forecast: pd.Series = pipe["forecast"]
best = pipe["best"]

c1, c2, c3 = st.columns(3)
c1.metric("Modelo usado", best["model"])
c2.metric("Puntos históricos", f"{len(ts):,}")
c3.metric("Horizonte", f"{len(forecast)}")

st.subheader("Serie + pronóstico")
hist_df = ts.reset_index()
hist_df.columns = ["fecha", "valor"]
fc_df = forecast.reset_index()
fc_df.columns = ["fecha", "valor"]
fc_df["tipo"] = "Forecast"
hist_df["tipo"] = "Histórico"
plot_df = pd.concat([hist_df, fc_df], ignore_index=True)

fig = px.line(plot_df, x="fecha", y="valor", color="tipo", title="Histórico vs Forecast")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Valores pronosticados")
st.dataframe(fc_df, use_container_width=True, hide_index=True)

st.subheader("AUC (opcional, si lo convertís a clasificación)")
st.caption("AUC solo aplica si definís un evento binario (por ejemplo, 'alto consumo').")

colA, colB = st.columns([1, 2])
with colA:
    q = st.slider("Umbral (cuantil del histórico)", 0.5, 0.99, 0.9, 0.01)
    op = st.selectbox("Operador", [">", ">=", "<", "<="], index=0)

with colB:
    st.write(
        "Definimos evento=1 si el consumo real cumple la condición vs umbral.\n"
        "Usamos el forecast como score continuo para calcular ROC-AUC."
    )

try:
    threshold = float(ts.quantile(q))
    # Para AUC necesitamos comparar con valores reales; usamos un 'pseudo-test' tomando
    # los últimos N puntos históricos como test y pronosticando esos N.
    test_n = min(60, max(10, len(ts) // 10))
    train = ts.iloc[:-test_n]
    test = ts.iloc[-test_n:]

    # re-entrena mejor modelo en train y pronostica test_n
    # (reuse pipeline best choice)
    best_local = pipe["best"]
    cls = best_local["model_cls"]
    fit_kwargs = best_local.get("fit_kwargs") or {}
    model = cls(train).fit(**fit_kwargs)
    y_score = model.forecast(len(test))

    y_true = make_event_series(test, threshold=threshold, op=op)
    auc = roc_auc(y_true, y_score)

    st.success(f"AUC (últimos {len(test)} días como test): {auc:.4f}")
except ModuleNotFoundError:
    st.warning("Para AUC necesitás instalar scikit-learn:  pip install scikit-learn")
except Exception as e:
    st.warning(f"No se pudo calcular AUC: {e}")
