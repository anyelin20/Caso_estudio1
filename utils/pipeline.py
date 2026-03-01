"""
utils/pipeline.py

Pipeline "pythonico" para:
- Cargar CSV real de consumo de agua
- Ejecutar EDA básico con EDAExplorer (ml_toolkit)
- Construir serie temporal limpia (freq diaria, interpolación)
- Evaluar modelos de pronóstico con CV temporal (rolling origin)
- Entrenar mejor modelo y generar pronóstico

Este módulo NO dibuja gráficos. Para eso: Visualizer o plotly en las páginas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd

from ml_toolkit import EDAExplorer

from time_series import (
    MeanForecast,
    Naive,
    Drift,
    SeasonalNaive,
    SimpleExpSmoothing,
    HoltLinear,
    HoltWintersAdditive,
    mse,
    mae,
    rmse,
    mape,
    cross_validate_forecaster,
)


@dataclass(frozen=True)
class PipelineConfig:
    csv_path: str = "consumo_agua.csv"
    date_col: str = "fecha"
    value_col: str = "valor"
    freq: str = "D"

    # CV
    initial: int = 700
    horizon: int = 30
    step: int = 30

    # Seasonality (para SNaive / HW)
    m: int = 7

    # Grids simples (podés ajustarlos luego)
    ses_alpha: float = 0.2
    holt_alpha: float = 0.2
    holt_beta: float = 0.1
    hw_alpha: float = 0.2
    hw_beta: float = 0.1
    hw_gamma: float = 0.1

    metric: str = "rmse"  # rmse|mae|mape|mse


def load_raw_df(cfg: PipelineConfig) -> pd.DataFrame:
    path = Path(cfg.csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el CSV: {path.resolve()}")

    df = pd.read_csv(path, sep=";", decimal=".")
    return df


def run_eda(cfg: PipelineConfig) -> Dict[str, Any]:
    """
    EDA usando tu clase EDAExplorer (sin visualización).
    Mantiene lo mínimo para alimentar el dashboard.
    """
    eda = EDAExplorer(cfg.csv_path, modo_csv=2)

    # snapshots
    dtypes = eda.tipo_datos()
    missing_before = eda.valores_faltantes()

    # limpieza base
    eda.eliminarDuplicados()

    # NO eliminamos nulos aquí porque en series temporales es mejor imputar luego
    # (pero dejamos el conteo para mostrar)
    missing_after = eda.valores_faltantes()

    desc = eda.resumen_estadistico()
    df_clean = eda.df.copy()

    return {
        "df": df_clean,
        "dtypes": dtypes,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "describe": desc,
    }


def build_time_series(df: pd.DataFrame, cfg: PipelineConfig) -> pd.Series:
    if cfg.date_col not in df.columns or cfg.value_col not in df.columns:
        raise ValueError(f"El df debe tener columnas '{cfg.date_col}' y '{cfg.value_col}'.")

    d = df[[cfg.date_col, cfg.value_col]].copy()
    d[cfg.date_col] = pd.to_datetime(d[cfg.date_col], errors="coerce")
    d = d.dropna(subset=[cfg.date_col])
    d = d.sort_values(cfg.date_col)

    ts = d.set_index(cfg.date_col)[cfg.value_col].astype(float)

    # fuerza frecuencia y rellena huecos (interpolación temporal)
    ts = ts.asfreq(cfg.freq)

    # interpolación por tiempo + fallback por forward fill
    ts = ts.interpolate(method="time").ffill().bfill()

    return ts


def _metric_fn(name: str):
    name = name.lower().strip()
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
    }.get(name)


def evaluate_models(ts: pd.Series, cfg: PipelineConfig) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evalúa varios modelos con CV temporal y retorna:
      - tabla de resultados (DataFrame)
      - dict con info del mejor modelo (cls + kwargs + score)
    """
    metric_fn = _metric_fn(cfg.metric)
    if metric_fn is None:
        raise ValueError("cfg.metric debe ser: mse, rmse, mae o mape.")

    # Modelos y parámetros (solo fórmulas)
    candidates: List[Tuple[str, Any, Dict[str, Any]]] = [
        ("MeanForecast", MeanForecast, {}),
        ("Naive", Naive, {}),
        ("Drift", Drift, {}),
        ("SeasonalNaive", SeasonalNaive, {"m": cfg.m}),
        ("SES", SimpleExpSmoothing, {"alpha": cfg.ses_alpha}),
        ("Holt", HoltLinear, {"alpha": cfg.holt_alpha, "beta": cfg.holt_beta}),
        ("HoltWintersAdd", HoltWintersAdditive, {"m": cfg.m, "alpha": cfg.hw_alpha, "beta": cfg.hw_beta, "gamma": cfg.hw_gamma}),
    ]

    rows = []
    best = {"model": None, "model_cls": None, "fit_kwargs": None, "score": float("inf")}

    for name, cls, fit_kwargs in candidates:
        cv = cross_validate_forecaster(
            ts=ts,
            model_cls=cls,
            fit_kwargs=fit_kwargs,
            initial=cfg.initial,
            horizon=cfg.horizon,
            step=cfg.step,
            metric_fn=metric_fn,
        )
        score = float(cv["mean_score"])
        rows.append({
            "model": name,
            "metric": cfg.metric,
            "mean_score": score,
            "n_splits": cv["n_splits"],
        })
        if score < best["score"]:
            best = {"model": name, "model_cls": cls, "fit_kwargs": fit_kwargs, "score": score}

    results = pd.DataFrame(rows).sort_values("mean_score", ascending=True).reset_index(drop=True)
    return results, best


def fit_best_and_forecast(ts: pd.Series, best: Dict[str, Any], steps: int) -> pd.Series:
    if best.get("model_cls") is None:
        raise ValueError("best no tiene model_cls. Corre evaluate_models primero.")

    cls = best["model_cls"]
    fit_kwargs = best.get("fit_kwargs") or {}
    model = cls(ts).fit(**fit_kwargs)
    fcst = model.forecast(steps)
    return fcst


def run_pipeline(cfg: PipelineConfig, forecast_steps: int = 30) -> Dict[str, Any]:
    eda_out = run_eda(cfg)
    ts = build_time_series(eda_out["df"], cfg)
    results, best = evaluate_models(ts, cfg)
    forecast = fit_best_and_forecast(ts, best, steps=forecast_steps)

    return {
        "cfg": cfg,
        "eda": eda_out,
        "ts": ts,
        "model_results": results,
        "best": best,
        "forecast": forecast,
    }
