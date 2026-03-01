from __future__ import annotations

import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np

from ml_toolkit import EDAExplorer
from visualizer import Visualizer

from time_series import (
    MeanForecast,
    Naive,
    SeasonalNaive,
    Drift,
    SimpleExpSmoothing,
    HoltLinear,
    HoltWintersAdditive,
    mae,
    rmse,
    mape,
    cross_validate_forecaster,
)

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(page_title="Water Consumption | EDA + Time Series", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "consumo_agua.csv"

DEFAULT_DATE_COL = "fecha"
DEFAULT_VALUE_COL = "valor"
DEFAULT_FREQ = "D"      # diario
DEFAULT_SEASON_M = 7    # estacionalidad semanal típica en consumo diario


# ============================================================
# Carga + preparación (solo data, nada de UI)
# ============================================================
@st.cache_data(show_spinner=False)
def load_and_prepare_series(
    csv_path: str,
    date_col: str = DEFAULT_DATE_COL,
    value_col: str = DEFAULT_VALUE_COL,
    freq: str = DEFAULT_FREQ,
) -> pd.Series:
    """
    - Lee el CSV
    - Corre limpieza básica con EDAExplorer (duplicados, nulos)
    - Convierte a serie temporal con DatetimeIndex + frecuencia fija
    - Interpola faltantes (si aparecen al forzar frecuencia)
    """
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"No encontré el CSV en: {p}")

    # EDAExplorer carga el df desde archivo; aquí lo usamos para limpieza tabular simple
    eda = EDAExplorer(str(p), num=1)

    # Limpieza mínima (sin dummies ni nada raro)
    eda.eliminarDuplicados()
    eda.eliminarNulos()

    df = eda.df.copy()
    if date_col not in df.columns or value_col not in df.columns:
        raise ValueError(f"El CSV debe tener columnas '{date_col}' y '{value_col}'.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, value_col]).copy()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col]).copy()

    df = df.sort_values(date_col)
    ts = df.set_index(date_col)[value_col].astype(float)

    # Forzar frecuencia (esto puede introducir NaNs si faltan fechas)
    ts = ts.asfreq(freq)

    # Si aparecen NaNs por huecos, interpolamos de forma "suave"
    if ts.isna().any():
        ts = ts.interpolate(method="time").ffill().bfill()

    return ts


# ============================================================
# Evaluación de modelos (RMSE/MAE/MAPE) con CV temporal
# ============================================================
@st.cache_data(show_spinner=False)
def evaluate_models_cv(
    ts: pd.Series,
    season_m: int = DEFAULT_SEASON_M,
    initial: int = 120,
    horizon: int = 14,
    step: int = 7,
) -> pd.DataFrame:
    """
    Evalúa varios modelos con rolling-origin CV.
    """
    candidates = [
        ("MeanForecast", MeanForecast, {}),
        ("Naive", Naive, {}),
        ("Drift", Drift, {}),
        ("SES (alpha=0.2)", SimpleExpSmoothing, {"alpha": 0.2}),
        ("Holt (a=0.2,b=0.1)", HoltLinear, {"alpha": 0.2, "beta": 0.1}),
        (f"SeasonalNaive (m={season_m})", SeasonalNaive, {"m": season_m}),
        (f"Holt-Winters Add (m={season_m})", HoltWintersAdditive, {"m": season_m, "alpha": 0.2, "beta": 0.1, "gamma": 0.1}),
    ]

    rows = []
    for name, cls, fit_kwargs in candidates:
        out = cross_validate_forecaster(
            ts=ts,
            model_cls=cls,
            fit_kwargs=fit_kwargs,
            initial=initial,
            horizon=horizon,
            step=step,
            metric_fn=lambda yt, yp: rmse(yt, yp),
        )
        # Para MAE/MAPE promediamos por split usando las preds guardadas
        maes, mapes = [], []
        for pred in out["preds"]:
            test_idx = pred.index
            yt = ts.loc[test_idx]
            maes.append(mae(yt, pred))
            mapes.append(mape(yt, pred))

        rows.append({
            "Modelo": name,
            "RMSE_CV_mean": float(out["mean_score"]),
            "MAE_CV_mean": float(np.mean(maes)) if maes else np.nan,
            "MAPE_CV_mean": float(np.mean(mapes)) if mapes else np.nan,
            "Splits": out["n_splits"],
            "initial": initial,
            "horizon": horizon,
            "step": step,
        })

    res = pd.DataFrame(rows).sort_values("RMSE_CV_mean", ascending=True).reset_index(drop=True)
    return res


@st.cache_data(show_spinner=False)
def fit_best_and_forecast(
    ts: pd.Series,
    best_name: str,
    season_m: int = DEFAULT_SEASON_M,
    steps: int = 30,
) -> pd.Series:
    """
    Entrena el mejor modelo en toda la serie y pronostica.
    """
    # Mapping de nombre -> (clase, kwargs)
    mapping = {
        "MeanForecast": (MeanForecast, {}),
        "Naive": (Naive, {}),
        "Drift": (Drift, {}),
        "SES (alpha=0.2)": (SimpleExpSmoothing, {"alpha": 0.2}),
        "Holt (a=0.2,b=0.1)": (HoltLinear, {"alpha": 0.2, "beta": 0.1}),
        f"SeasonalNaive (m={season_m})": (SeasonalNaive, {"m": season_m}),
        f"Holt-Winters Add (m={season_m})": (HoltWintersAdditive, {"m": season_m, "alpha": 0.2, "beta": 0.1, "gamma": 0.1}),
    }
    if best_name not in mapping:
        raise ValueError("best_name no reconocido; usa el que sale en la tabla de evaluación.")

    cls, kwargs = mapping[best_name]
    model = cls(ts).fit(**kwargs)
    return model.forecast(steps)


# ============================================================
# UI
# ============================================================
st.title("🚰 Water Consumption — EDA + Time Series")
st.caption("Este Streamlit usa tu CSV real y corre modelos simples de series temporales (sin datos quemados).")

with st.sidebar:
    st.header("Datos")
    csv_path = st.text_input("Ruta CSV", value=str(DEFAULT_CSV))
    date_col = st.text_input("Columna fecha", value=DEFAULT_DATE_COL)
    value_col = st.text_input("Columna valor", value=DEFAULT_VALUE_COL)
    freq = st.selectbox("Frecuencia", ["D", "W", "M"], index=0)

    st.header("Time Series")
    season_m = st.number_input("m (estacionalidad)", min_value=1, max_value=365, value=DEFAULT_SEASON_M, step=1)

    st.header("Cross-validation")
    initial = st.number_input("initial (tamaño train inicial)", min_value=30, max_value=5000, value=120, step=10)
    horizon = st.number_input("horizon (tamaño test por split)", min_value=1, max_value=365, value=14, step=1)
    step = st.number_input("step (avance entre splits)", min_value=1, max_value=365, value=7, step=1)

    st.header("Pronóstico")
    steps = st.number_input("steps (días a pronosticar)", min_value=1, max_value=365, value=30, step=1)

tab1, tab2 = st.tabs(["EDA", "Modelos + Pronóstico"])

viz = Visualizer()

with tab1:
    st.subheader("EDA (calidad + estadísticos)")
    try:
        ts = load_and_prepare_series(csv_path, date_col=date_col, value_col=value_col, freq=freq)
    except Exception as e:
        st.error(str(e))
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observaciones", f"{len(ts):,}")
    c2.metric("Desde", f"{ts.index.min().date()}")
    c3.metric("Hasta", f"{ts.index.max().date()}")
    c4.metric("Nulos", f"{int(ts.isna().sum()):,}")

    st.pyplot(viz.ts_lineplot(ts, title="Consumo de agua (serie)"))

    st.markdown("### Estadísticos")
    st.dataframe(ts.describe().to_frame("valor").round(3), use_container_width=True)

with tab2:
    st.subheader("Evaluación (CV temporal) + Pronóstico real")
    try:
        ts = load_and_prepare_series(csv_path, date_col=date_col, value_col=value_col, freq=freq)
    except Exception as e:
        st.error(str(e))
        st.stop()

    with st.spinner("Evaluando modelos con rolling-origin CV..."):
        res = evaluate_models_cv(ts, season_m=season_m, initial=int(initial), horizon=int(horizon), step=int(step))

    st.dataframe(res.round(4), use_container_width=True)
    best_name = res.iloc[0]["Modelo"]
    st.success(f"Mejor (menor RMSE): {best_name}")

    with st.spinner("Entrenando mejor modelo en toda la serie y generando pronóstico..."):
        fc = fit_best_and_forecast(ts, best_name=str(best_name), season_m=season_m, steps=int(steps))

    st.pyplot(viz.ts_forecast_plot(ts, fc, title=f"Pronóstico — {best_name} (+{int(steps)} pasos)"))

    # Mostrar tabla combinada
    out_df = pd.DataFrame({"Real": ts, "Forecast": np.nan})
    out_df.loc[fc.index, "Forecast"] = fc.values
    st.markdown("### Valores recientes + pronóstico")
    st.dataframe(out_df.tail(60).round(3), use_container_width=True)
