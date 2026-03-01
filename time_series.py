"""
time_series.py

Módulo "pythonico" para Series Temporales (solo fórmulas / lógica + utilidades).
Incluye modelos clásicos de pronóstico, métricas, cross-validation temporal,
cohortes (probabilidad por cohorte) y AUC (cuando se convierte a clasificación).

"""

from __future__ import annotations

from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Utils (validación, helpers)
# ---------------------------------------------------------------------

def _require_series(ts: pd.Series) -> None:
    if not isinstance(ts, pd.Series):
        raise TypeError("ts debe ser un pandas.Series.")
    if not isinstance(ts.index, pd.DatetimeIndex):
        raise TypeError("ts debe tener DatetimeIndex.")
    if ts.index.freq is None and ts.index.inferred_freq is None:
        raise ValueError(
            "La serie no tiene frecuencia. Define ts.asfreq('D'), 'B', 'W', etc."
        )

def _series_freq(ts: pd.Series) -> str:
    return ts.index.freqstr or ts.index.inferred_freq  # type: ignore[return-value]

def _future_index(ts: pd.Series, steps: int) -> pd.DatetimeIndex:
    freq = _series_freq(ts)
    start = ts.index[-1]
    idx = pd.date_range(start=start, periods=steps + 1, freq=freq)
    return idx[1:]


# ---------------------------------------------------------------------
# Métricas (errores)
# ---------------------------------------------------------------------

def _align(a: pd.Series, b: pd.Series) -> Tuple[pd.Series, pd.Series]:
    a2, b2 = a.align(b, join="inner")
    if len(a2) == 0:
        raise ValueError("No hay intersección de índices entre y_true y y_pred.")
    return a2, b2

def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.mean(np.abs(y_true.values - y_pred.values)))

def mse(y_true: pd.Series, y_pred: pd.Series) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    err = y_true.values - y_pred.values
    return float(np.mean(err ** 2))

def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))

def mape(y_true: pd.Series, y_pred: pd.Series, eps: float = 1e-12) -> float:
    y_true, y_pred = _align(y_true, y_pred)
    denom = np.maximum(np.abs(y_true.values), eps)
    return float(np.mean(np.abs((y_true.values - y_pred.values) / denom)) * 100.0)


# ---------------------------------------------------------------------
# Base API
# ---------------------------------------------------------------------

class ForecastResult(ABC):
    @abstractmethod
    def forecast(self, steps: int = 1) -> pd.Series:
        raise NotImplementedError

class TimeSeriesModel(ABC):
    def __init__(self, ts: pd.Series):
        _require_series(ts)
        self._ts = ts.astype(float)

    @property
    def ts(self) -> pd.Series:
        return self._ts

    @abstractmethod
    def fit(self, **kwargs: Any) -> ForecastResult:
        raise NotImplementedError


# ---------------------------------------------------------------------
# Modelos base (meanf, naive, snaive, drift)
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class _ConstForecast(ForecastResult):
    ts: pd.Series
    value: float

    def forecast(self, steps: int = 1) -> pd.Series:
        idx = _future_index(self.ts, steps)
        return pd.Series([self.value] * steps, index=idx)

class MeanForecast(TimeSeriesModel):
    def fit(self) -> ForecastResult:
        c = float(np.mean(self.ts.values))
        return _ConstForecast(self.ts, c)

class Naive(TimeSeriesModel):
    def fit(self) -> ForecastResult:
        c = float(self.ts.iloc[-1])
        return _ConstForecast(self.ts, c)

@dataclass(frozen=True)
class _SeasonalNaiveForecast(ForecastResult):
    ts: pd.Series
    last_season: np.ndarray

    def forecast(self, steps: int = 1) -> pd.Series:
        idx = _future_index(self.ts, steps)
        out = []
        pos = 0
        for _ in range(steps):
            out.append(float(self.last_season[pos]))
            pos += 1
            if pos >= len(self.last_season):
                pos = 0
        return pd.Series(out, index=idx)

class SeasonalNaive(TimeSeriesModel):
    """
    Pronóstico estacional naive:
      ŷ_{t+h} = y_{t+h-m}
    """
    def fit(self, m: int) -> ForecastResult:
        if not isinstance(m, int) or m <= 0:
            raise ValueError("m debe ser un entero positivo.")
        if len(self.ts) < m:
            raise ValueError("La serie debe tener al menos m observaciones.")
        last_season = self.ts.values[-m:]
        return _SeasonalNaiveForecast(self.ts, last_season)

@dataclass(frozen=True)
class _DriftForecast(ForecastResult):
    ts: pd.Series
    slope: float

    def forecast(self, steps: int = 1) -> pd.Series:
        idx = _future_index(self.ts, steps)
        last = float(self.ts.iloc[-1])
        out = [last + self.slope * h for h in range(steps)]
        return pd.Series(out, index=idx)

class Drift(TimeSeriesModel):
    """
    Drift (random walk con deriva):
      slope = (y_T - y_1) / (T - 1)
      ŷ_{T+h} = y_T + h * slope
    """
    def fit(self) -> ForecastResult:
        y1 = float(self.ts.iloc[0])
        yT = float(self.ts.iloc[-1])
        T = len(self.ts)
        slope = 0.0 if T <= 1 else (yT - y1) / (T - 1)
        return _DriftForecast(self.ts, slope)


# ---------------------------------------------------------------------
# Suavizamiento Exponencial (SES, Holt, Holt-Winters) - fórmulas
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class _SESForecast(ForecastResult):
    ts: pd.Series
    level: float

    def forecast(self, steps: int = 1) -> pd.Series:
        idx = _future_index(self.ts, steps)
        return pd.Series([self.level] * steps, index=idx)

class SimpleExpSmoothing(TimeSeriesModel):
    """
    SES:
      l_t = α y_t + (1-α) l_{t-1}
      ŷ_{t+h} = l_t
    """
    def fit(self, alpha: float = 0.2, l0: Optional[float] = None) -> ForecastResult:
        alpha = float(alpha)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha debe estar en [0, 1].")

        y = self.ts.values.astype(float)
        level = float(y[0] if l0 is None else l0)

        for t in range(len(y)):
            level = alpha * float(y[t]) + (1.0 - alpha) * level

        return _SESForecast(self.ts, level)


@dataclass(frozen=True)
class _HoltForecast(ForecastResult):
    ts: pd.Series
    level: float
    trend: float

    def forecast(self, steps: int = 1) -> pd.Series:
        idx = _future_index(self.ts, steps)
        out = [self.level + (h + 1) * self.trend for h in range(steps)]
        return pd.Series(out, index=idx)

class HoltLinear(TimeSeriesModel):
    """
    Holt (tendencia aditiva):
      l_t = α y_t + (1-α)(l_{t-1} + b_{t-1})
      b_t = β (l_t - l_{t-1}) + (1-β) b_{t-1}
      ŷ_{t+h} = l_t + h b_t
    """
    def fit(
        self,
        alpha: float = 0.2,
        beta: float = 0.1,
        l0: Optional[float] = None,
        b0: Optional[float] = None,
    ) -> ForecastResult:
        alpha = float(alpha)
        beta = float(beta)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha debe estar en [0, 1].")
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta debe estar en [0, 1].")

        y = self.ts.values.astype(float)
        level = float(y[0] if l0 is None else l0)

        if b0 is None:
            b0 = float(y[1] - y[0]) if len(y) >= 2 else 0.0
        trend = float(b0)

        prev_level = level
        for t in range(len(y)):
            prev_level = level
            level = alpha * float(y[t]) + (1.0 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * trend

        return _HoltForecast(self.ts, level, trend)


@dataclass(frozen=True)
class _HWForecast(ForecastResult):
    ts: pd.Series
    level: float
    trend: float
    seasonals: np.ndarray
    m: int

    def forecast(self, steps: int = 1) -> pd.Series:
        idx = _future_index(self.ts, steps)
        out = []
        for h in range(1, steps + 1):
            s = float(self.seasonals[(h - 1) % self.m])
            out.append(self.level + h * self.trend + s)
        return pd.Series(out, index=idx)

class HoltWintersAdditive(TimeSeriesModel):
    """
    Holt-Winters aditivo:
      l_t = α (y_t - s_{t-m}) + (1-α)(l_{t-1} + b_{t-1})
      b_t = β (l_t - l_{t-1}) + (1-β) b_{t-1}
      s_t = γ (y_t - l_t) + (1-γ) s_{t-m}
      ŷ_{t+h} = l_t + h b_t + s_{t-m+h}
    """
    def fit(
        self,
        m: int,
        alpha: float = 0.2,
        beta: float = 0.1,
        gamma: float = 0.1,
    ) -> ForecastResult:
        if not isinstance(m, int) or m <= 0:
            raise ValueError("m debe ser un entero positivo.")
        alpha, beta, gamma = float(alpha), float(beta), float(gamma)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha debe estar en [0, 1].")
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta debe estar en [0, 1].")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError("gamma debe estar en [0, 1].")

        y = self.ts.values.astype(float)
        n = len(y)
        if n < 2 * m:
            raise ValueError("Para Holt-Winters se recomienda al menos 2 temporadas (2*m).")

        season1 = y[:m]
        season2 = y[m:2*m]
        l = float(np.mean(season1))
        b = float((np.mean(season2) - np.mean(season1)) / m)
        seasonals = (season1 - l).astype(float)

        for t in range(n):
            s_tm = float(seasonals[(t - m) % m]) if t >= m else float(seasonals[t % m])

            prev_l = l
            l = alpha * (float(y[t]) - s_tm) + (1.0 - alpha) * (l + b)
            b = beta * (l - prev_l) + (1.0 - beta) * b
            s_new = gamma * (float(y[t]) - l) + (1.0 - gamma) * s_tm
            seasonals[t % m] = s_new

        return _HWForecast(self.ts, l, b, seasonals.copy(), m)


# ---------------------------------------------------------------------
# Calibración (grid search)
# ---------------------------------------------------------------------

def grid_search_hw_additive(
    train: pd.Series,
    test: pd.Series,
    m: int,
    step: float = 0.1,
    metric: str = "mse",
) -> Dict[str, Any]:
    _require_series(train)
    _require_series(test)

    metric = metric.lower().strip()
    scorer = {"mse": mse, "rmse": rmse, "mae": mae, "mape": mape}.get(metric)
    if scorer is None:
        raise ValueError("metric debe ser: mse, rmse, mae o mape.")

    grid = np.append(np.arange(0.0, 1.0, step), 1.0)

    best = {"alpha": None, "beta": None, "gamma": None, "score": float("inf")}
    best_pred: Optional[pd.Series] = None
    best_model: Optional[ForecastResult] = None

    for a in grid:
        for b in grid:
            for g in grid:
                model = HoltWintersAdditive(train).fit(m=m, alpha=float(a), beta=float(b), gamma=float(g))
                pred = model.forecast(len(test))
                score = scorer(test, pred)
                if score < best["score"]:
                    best = {"alpha": float(a), "beta": float(b), "gamma": float(g), "score": float(score)}
                    best_pred = pred
                    best_model = model

    return {**best, "pred": best_pred, "model": best_model}


# ---------------------------------------------------------------------
# Diferenciación
# ---------------------------------------------------------------------

def difference(ts: pd.Series, lag: int = 1) -> pd.Series:
    _require_series(ts)
    if not isinstance(lag, int) or lag <= 0:
        raise ValueError("lag debe ser un entero positivo.")
    return ts.diff(lag).dropna()

def seasonal_difference(ts: pd.Series, m: int) -> pd.Series:
    return difference(ts, lag=m)


# ---------------------------------------------------------------------
# Cross-Validation temporal (rolling/expanding)
# ---------------------------------------------------------------------

def rolling_origin_splits(
    n: int,
    initial: int,
    horizon: int,
    step: int = 1,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if not all(isinstance(x, int) for x in (n, initial, horizon, step)):
        raise TypeError("n, initial, horizon y step deben ser enteros.")
    if initial <= 0 or horizon <= 0 or step <= 0:
        raise ValueError("initial, horizon y step deben ser > 0.")
    if n <= initial + horizon:
        raise ValueError("n muy pequeño para esos parámetros.")

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    start = initial
    while start + horizon <= n:
        train_idx = np.arange(0, start)
        test_idx = np.arange(start, start + horizon)
        splits.append((train_idx, test_idx))
        start += step
    return splits


def cross_validate_forecaster(
    ts: pd.Series,
    model_cls,
    fit_kwargs: Dict[str, Any],
    initial: int,
    horizon: int,
    step: int = 1,
    metric_fn=mse,
) -> Dict[str, Any]:
    _require_series(ts)
    y = ts.astype(float)
    splits = rolling_origin_splits(len(y), initial=initial, horizon=horizon, step=step)

    scores: List[float] = []
    preds: List[pd.Series] = []
    for train_idx, test_idx in splits:
        train = y.iloc[train_idx]
        test = y.iloc[test_idx]

        model = model_cls(train).fit(**fit_kwargs)
        pred = model.forecast(len(test))

        score = float(metric_fn(test, pred))
        scores.append(score)
        preds.append(pred)

    return {
        "scores": scores,
        "mean_score": float(np.mean(scores)) if scores else np.nan,
        "preds": preds,
        "n_splits": len(scores),
        "initial": initial,
        "horizon": horizon,
        "step": step,
    }


# ---------------------------------------------------------------------
# Cohortes (probabilidad / tasa por cohorte)
# ---------------------------------------------------------------------

def cohort_probability(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    cohort_freq: str = "M",
) -> pd.DataFrame:
    if time_col not in df.columns or event_col not in df.columns:
        raise ValueError("Faltan columnas requeridas en df.")

    d = df.copy()
    d[time_col] = pd.to_datetime(d[time_col])
    d["cohort"] = d[time_col].dt.to_period(cohort_freq).astype(str)

    g = d.groupby("cohort")[event_col]
    out = pd.DataFrame({
        "n": g.size(),
        "p_event": g.mean(),
    }).reset_index()

    return out


def make_event_series(ts: pd.Series, threshold: float, op: str = ">") -> pd.Series:
    _require_series(ts)
    op = op.strip()
    if op not in {">", ">=", "<", "<="}:
        raise ValueError("op debe ser una de: '>', '>=', '<', '<='.")

    if op == ">":
        out = ts > threshold
    elif op == ">=":
        out = ts >= threshold
    elif op == "<":
        out = ts < threshold
    else:
        out = ts <= threshold

    return out.astype(int)


# ---------------------------------------------------------------------
# AUC (cuando el problema es clasificación binaria)
# ---------------------------------------------------------------------

def roc_auc(y_true: pd.Series, y_score: pd.Series) -> float:
    from sklearn.metrics import roc_auc_score  # import local a propósito

    y_true, y_score = _align(y_true.astype(float), y_score.astype(float))
    return float(roc_auc_score(y_true.values, y_score.values))


__all__ = [
    "TimeSeriesModel",
    "ForecastResult",
    "MeanForecast",
    "Naive",
    "SeasonalNaive",
    "Drift",
    "SimpleExpSmoothing",
    "HoltLinear",
    "HoltWintersAdditive",
    "mae",
    "mse",
    "rmse",
    "mape",
    "grid_search_hw_additive",
    "difference",
    "seasonal_difference",
    "rolling_origin_splits",
    "cross_validate_forecaster",
    "cohort_probability",
    "make_event_series",
    "roc_auc",
]