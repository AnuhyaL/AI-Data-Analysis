"""Time-series forecasting with scikit-learn (trend + Fourier seasonality).

Candidate models are compared on a chronological holdout; the best one is
refit on the full history. A seasonal-naive baseline is reported so users can
judge whether the model adds value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from modules.analytics import time_series
from modules.data_loader import is_datetime, is_numeric

MIN_PERIODS = {"D": 60, "W": 26, "M": 12, "Q": 8}
SEASON_LENGTH = {"D": 7.0, "W": 52.18, "M": 12.0, "Q": 4.0}
FREQ = {"D": "D", "W": "W-MON", "M": "MS", "Q": "QS"}


@dataclass
class ForecastResult:
    ok: bool
    message: str
    grain: str = "M"
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    fitted: np.ndarray | None = None
    test: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: dict[str, Any] = field(default_factory=dict)
    model_name: str = ""
    notes: list[str] = field(default_factory=list)


def _features(t: np.ndarray, grain: str, seasonal: bool) -> np.ndarray:
    cols = [t]
    if seasonal:
        m = SEASON_LENGTH[grain]
        for k in range(1, min(3, int(m // 2)) + 1):
            cols += [np.sin(2 * np.pi * k * t / m), np.cos(2 * np.pi * k * t / m)]
        if grain == "D":  # annual cycle for long daily histories
            for k in (1, 2):
                cols += [np.sin(2 * np.pi * k * t / 365.25), np.cos(2 * np.pi * k * t / 365.25)]
    return np.column_stack(cols)


def _make_model(name: str):
    return LinearRegression() if name == "Linear trend" else Ridge(alpha=1.0)


def _seasonal_naive(train: np.ndarray, horizon: int, m: int) -> np.ndarray:
    if m >= 2 and len(train) >= m:
        reps = int(np.ceil(horizon / m))
        return np.tile(train[-m:], reps)[:horizon]
    return np.repeat(train[-1], horizon)


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - pred[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None
    return {
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "MAPE": mape,
        "R2": float(r2_score(actual, pred)) if len(actual) > 1 else None,
    }


def suitability(df: pd.DataFrame, date_col: str | None, value_col: str | None) -> str | None:
    """Return a reason the data cannot be forecast, or None if it can."""
    if not date_col or date_col not in df or not is_datetime(df[date_col]):
        return "No date column was found. Forecasting needs a column of dates or timestamps."
    if value_col is not None and (value_col not in df or not is_numeric(df[value_col])):
        return "Choose a numeric column to forecast."
    if df[date_col].dropna().nunique() < 10:
        return "Fewer than 10 distinct dates - not enough history to forecast."
    return None


def run_forecast(df: pd.DataFrame, date_col: str, value_col: str | None, grain: str = "M",
                 horizon: int = 6, agg: str = "sum") -> ForecastResult:
    reason = suitability(df, date_col, value_col)
    if reason:
        return ForecastResult(False, reason, grain)
    if grain not in MIN_PERIODS:
        return ForecastResult(False, f"Unsupported frequency '{grain}'.", grain)

    notes: list[str] = []
    series = time_series(df, date_col, value_col, grain, agg if value_col else "count")
    series = series.dropna(subset=["value"]).reset_index(drop=True)

    # Drop a trailing partial period so it is not mistaken for a sudden drop
    last_date = df[date_col].max()
    if len(series) and grain != "D":
        period_end = (series["period"].iloc[-1] + pd.tseries.frequencies.to_offset(FREQ[grain])) - pd.Timedelta(days=1)
        if last_date.normalize() < period_end - pd.Timedelta(days=1):
            notes.append(f"The last period ({series['period'].iloc[-1]:%d %b %Y}) is incomplete and was excluded.")
            series = series.iloc[:-1]

    n = len(series)
    need = MIN_PERIODS[grain]
    if n < need:
        return ForecastResult(False, f"Only {n} {grain_name(grain)} periods of history are available; at least {need} "
                                     "are required for a reliable forecast. Try a finer frequency or upload more history.",
                              grain, history=series, notes=notes)

    y = series["value"].to_numpy(dtype=float)
    t = np.arange(n, dtype=float)
    m = int(round(SEASON_LENGTH[grain]))
    seasonal_ok = n >= 2 * m
    if not seasonal_ok:
        notes.append(f"Less than two full seasonal cycles ({2 * m} periods) - seasonality was not modelled.")

    n_test = int(max(3, min(horizon, round(n * 0.2))))
    train_y, test_y = y[:-n_test], y[-n_test:]
    candidates = ["Linear trend"] + (["Trend + seasonality (Ridge)"] if seasonal_ok else [])
    evals: dict[str, tuple[dict, np.ndarray]] = {}
    for name in candidates:
        seasonal = name != "Linear trend"
        model = _make_model(name).fit(_features(t[:-n_test], grain, seasonal), train_y)
        pred = model.predict(_features(t[-n_test:], grain, seasonal))
        evals[name] = (_metrics(test_y, pred), pred)
    best = min(evals, key=lambda k: evals[k][0]["MAE"])
    metrics, test_pred = evals[best]
    baseline = _seasonal_naive(train_y, n_test, m if seasonal_ok else 1)
    base_metrics = _metrics(test_y, baseline)
    metrics = {**metrics, "Baseline MAE": base_metrics["MAE"],
               "Improvement vs baseline %": (1 - metrics["MAE"] / base_metrics["MAE"]) * 100 if base_metrics["MAE"] else None,
               "Holdout periods": n_test, "Training periods": n - n_test}

    seasonal = best != "Linear trend"
    final = _make_model(best).fit(_features(t, grain, seasonal), y)
    fitted = final.predict(_features(t, grain, seasonal))
    t_future = np.arange(n, n + horizon, dtype=float)
    future = final.predict(_features(t_future, grain, seasonal))
    rmse = metrics["RMSE"]
    widen = np.sqrt(1 + np.arange(1, horizon + 1) / n)
    lower, upper = future - 1.96 * rmse * widen, future + 1.96 * rmse * widen
    if (y >= 0).all():
        future, lower = np.clip(future, 0, None), np.clip(lower, 0, None)
    future_periods = pd.date_range(series["period"].iloc[-1], periods=horizon + 1, freq=FREQ[grain])[1:]

    test_df = pd.DataFrame({"period": series["period"].iloc[-n_test:].values, "actual": test_y, "predicted": test_pred})
    fc = pd.DataFrame({"period": future_periods, "forecast": future, "lower": lower, "upper": upper})
    msg = f"{best} selected (lowest holdout MAE across {len(candidates)} candidate model(s))."
    return ForecastResult(True, msg, grain, series, fitted, test_df, fc, metrics, best, notes)


def grain_name(grain: str) -> str:
    return {"D": "daily", "W": "weekly", "M": "monthly", "Q": "quarterly", "Y": "yearly"}[grain]
