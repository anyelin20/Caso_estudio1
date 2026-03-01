"""
utils/data.py

Carga de datos (CSV) con fallback a mock.
Pensado para que después conectés tu data real y tus módulos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from .mock_data import historical_data


@dataclass(frozen=True)
class SeriesConfig:
    date_col: str = "fecha"
    value_col: str = "valor"
    freq: str = "D"


def load_water_series(
    csv_path: Optional[str] = None,
    cfg: SeriesConfig = SeriesConfig(),
) -> pd.Series:
    """
    Carga una serie temporal desde CSV (fecha + valor).
    Si csv_path es None o no existe, usa mock.

    Retorna: pandas.Series con DatetimeIndex y frecuencia.
    """
    if not csv_path:
        df = historical_data().rename(columns={"date": cfg.date_col, "actual": cfg.value_col})
        s = df.set_index(cfg.date_col)[cfg.value_col].asfreq(cfg.freq)
        s.index = pd.DatetimeIndex(s.index)
        return s

    p = Path(csv_path)
    if not p.exists():
        df = historical_data().rename(columns={"date": cfg.date_col, "actual": cfg.value_col})
        s = df.set_index(cfg.date_col)[cfg.value_col].asfreq(cfg.freq)
        s.index = pd.DatetimeIndex(s.index)
        return s

    # intento flexible: separador ; o ,
    try:
        df = pd.read_csv(p, sep=";")
        if df.shape[1] == 1:
            df = pd.read_csv(p)
    except Exception:
        df = pd.read_csv(p)

    if cfg.date_col not in df.columns or cfg.value_col not in df.columns:
        # fallback: intenta primeras 2 columnas
        df = df.copy()
        df.columns = [cfg.date_col, cfg.value_col] + list(df.columns[2:])

    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
    df = df.sort_values(cfg.date_col)

    s = df.set_index(cfg.date_col)[cfg.value_col].astype(float)
    s.index = pd.DatetimeIndex(s.index)
    s = s.asfreq(cfg.freq)

    return s
