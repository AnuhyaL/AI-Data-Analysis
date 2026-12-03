"""Anomaly detection with Isolation Forest (record-level and time-series)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from modules.analytics import time_series
from modules.data_loader import is_numeric

MIN_ROWS = 30


@dataclass
class AnomalyResult:
    ok: bool
    message: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)   # input rows + is_anomaly + anomaly_score
    features: list[str] = field(default_factory=list)
    n_anomalies: int = 0
    drivers: pd.DataFrame = field(default_factory=pd.DataFrame)
    stats: dict[str, Any] = field(default_factory=dict)


def detect_anomalies(df: pd.DataFrame, features: list[str], contamination: float | str = 0.02,
                     random_state: int = 42) -> AnomalyResult:
    """Fit an Isolation Forest on the chosen numeric features.

    Higher ``anomaly_score`` = more unusual. Missing values are imputed with the
    median and features are robust-scaled so no single column dominates.
    """
    features = [f for f in features if f in df.columns and is_numeric(df[f])]
    if not features:
        return AnomalyResult(False, "Select at least one numeric column for anomaly detection.")
    data = df.dropna(subset=features, how="all")
    if len(data) < MIN_ROWS:
        return AnomalyResult(False, f"At least {MIN_ROWS} rows are needed for anomaly detection (found {len(data)}).")

    X = data[features].astype(float)
    X = X.fillna(X.median())
    Xs = RobustScaler().fit_transform(X)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state, n_jobs=-1)
    labels = model.fit_predict(Xs)
    scores = -model.score_samples(Xs)

    out = data.copy()
    out["is_anomaly"] = labels == -1
    out["anomaly_score"] = scores
    n_anom = int(out["is_anomaly"].sum())

    # How far (in robust z-units) anomalies sit from normal rows on each feature
    scaled = pd.DataFrame(Xs, columns=features, index=data.index)
    drivers = pd.DataFrame({
        "feature": features,
        "anomaly_median": [float(data.loc[out["is_anomaly"], f].median()) if n_anom else np.nan for f in features],
        "normal_median": [float(data.loc[~out["is_anomaly"], f].median()) for f in features],
        "separation": [float(scaled.loc[out["is_anomaly"], f].abs().mean() - scaled.loc[~out["is_anomaly"], f].abs().mean())
                       if n_anom else 0.0 for f in features],
    }).sort_values("separation", ascending=False)

    stats = {
        "rows_scored": len(out),
        "anomaly_pct": 100 * n_anom / len(out),
        "contamination": contamination,
        "score_threshold": float(out.loc[out["is_anomaly"], "anomaly_score"].min()) if n_anom else None,
        "mean_score_anomalies": float(out.loc[out["is_anomaly"], "anomaly_score"].mean()) if n_anom else None,
        "mean_score_normal": float(out.loc[~out["is_anomaly"], "anomaly_score"].mean()),
    }
    msg = f"Flagged {n_anom:,} of {len(out):,} rows ({stats['anomaly_pct']:.2f}%) as anomalous."
    return AnomalyResult(True, msg, out, features, n_anom, drivers, stats)


def time_series_anomalies(df: pd.DataFrame, date_col: str, value_col: str | None, grain: str = "D",
                          contamination: float = 0.03) -> AnomalyResult:
    """Flag unusual periods using the value and its deviation from a rolling baseline."""
    ts = time_series(df, date_col, value_col, grain, "sum" if value_col else "count")
    if len(ts) < MIN_ROWS:
        return AnomalyResult(False, f"At least {MIN_ROWS} periods are needed (found {len(ts)}). Try a finer frequency.")
    window = 7 if grain == "D" else 4 if grain == "W" else 3
    ts["baseline"] = ts["value"].rolling(window, center=True, min_periods=1).median()
    ts["deviation"] = ts["value"] - ts["baseline"]
    X = RobustScaler().fit_transform(ts[["value", "deviation"]].fillna(0))
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    ts["is_anomaly"] = model.fit_predict(X) == -1
    ts["anomaly_score"] = -model.score_samples(X)
    ts["direction"] = np.where(ts["deviation"] >= 0, "Spike", "Drop")
    n = int(ts["is_anomaly"].sum())
    return AnomalyResult(True, f"Flagged {n} of {len(ts)} periods as unusual.", ts, ["value", "deviation"], n)


def anomaly_summary_for_ai(result: AnomalyResult, show_cols: list[str], top: int = 5) -> dict[str, Any]:
    """Compact, aggregated summary (a handful of rows) suitable for the LLM or a report."""
    if not result.ok:
        return {"available": False, "reason": result.message}
    top_rows = result.data[result.data["is_anomaly"]].nlargest(top, "anomaly_score")
    cols = [c for c in show_cols if c in top_rows.columns]
    rows = top_rows[cols + ["anomaly_score"]].copy()
    for c in rows.columns:
        if pd.api.types.is_datetime64_any_dtype(rows[c]):
            rows[c] = rows[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(rows[c]):
            rows[c] = rows[c].round(2)
    return {
        "available": True,
        "features": result.features,
        "anomalies": result.n_anomalies,
        "anomaly_pct": round(result.stats.get("anomaly_pct", 0), 2),
        "main_drivers": result.drivers.head(3)[["feature", "anomaly_median", "normal_median"]].round(2).to_dict("records"),
        "top_anomalies": rows.astype(object).to_dict("records"),
    }
