"""
utils/mock_data.py

Datos y generadores mock inspirados en el dashboard original (Figma/React).
Útil cuando aún no conectás tu CSV/modelo real.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EDAStats:
    total_rows: int = 1250
    null_values: int = 12
    duplicates: int = 3
    date_start: str = "2024-01-01"
    date_end: str = "2025-01-30"
    missing_dates: int = 5
    outliers: int = 8

    # consumo
    mean: float = 1345.6
    median: float = 1340.0
    std: float = 125.4
    min: float = 980.0
    max: float = 1850.0
    q1: float = 1260.0
    q3: float = 1430.0


def historical_data() -> pd.DataFrame:
    """
    Serie histórica (mock) con columnas: date, actual
    """
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    actual = np.array(
        [1250,1180,1320,1420,1390,1280,1150,1260,1340,1450,
         1380,1310,1220,1190,1270,1360,1480,1410,1330,1240,
         1210,1290,1380,1500,1460,1370,1280,1200,1260,1350],
        dtype=float
    )
    return pd.DataFrame({"date": dates, "actual": actual})


def generate_predictions(horizon: int = 7, seed: int = 42) -> pd.DataFrame:
    """
    Genera predicciones mock para los próximos 'horizon' días.
    Columnas: date, predicted, lower, upper
    """
    rng = np.random.default_rng(seed)
    last_date = pd.Timestamp("2025-01-30")
    dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    base = 1350.0 + rng.normal(0, 40, size=horizon)
    uncertainty = rng.uniform(40, 90, size=horizon)

    return pd.DataFrame({
        "date": dates,
        "predicted": base,
        "lower": base - uncertainty,
        "upper": base + uncertainty,
    })


def calculate_model_metrics(seed: int = 42) -> pd.DataFrame:
    """
    Métricas mock por modelo (para mostrar en Model Performance).
    """
    rng = np.random.default_rng(seed)
    models = ["ARIMA", "LSTM", "Prophet", "RandomForest"]

    # valores "realistas" solo para demo visual
    rmse = rng.uniform(40, 85, size=len(models))
    mae_ = rng.uniform(30, 70, size=len(models))
    mape = rng.uniform(2.0, 6.5, size=len(models))
    r2 = rng.uniform(0.82, 0.93, size=len(models))

    return pd.DataFrame({
        "model": models,
        "RMSE": rmse.round(2),
        "MAE": mae_.round(2),
        "MAPE_%": mape.round(2),
        "R2": r2.round(3),
    })


def cross_validation_results(kfolds: int = 5, seed: int = 42) -> pd.DataFrame:
    """
    CV mock estilo 'k folds' (en series lo correcto es rolling CV; esto es visual/demo).
    Retorna scores tipo AUC/Accuracy/R2 (solo como ejemplo).
    """
    rng = np.random.default_rng(seed)
    folds = np.arange(1, kfolds + 1)

    def _col(lo, hi):
        return (lo + rng.random(kfolds) * (hi - lo)).round(3)

    return pd.DataFrame({
        "fold": folds,
        "ARIMA": _col(0.85, 0.93),
        "LSTM": _col(0.88, 0.95),
        "Prophet": _col(0.86, 0.93),
        "RandomForest": _col(0.84, 0.92),
    })
