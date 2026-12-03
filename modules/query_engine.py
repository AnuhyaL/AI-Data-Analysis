"""Controlled analytical query layer.

The LLM never writes SQL or Python. It produces a small JSON *query spec*
(operation + columns + aggregation + filters). This module validates every
field against the real dataset and a whitelist, then builds parameterised
DuckDB SQL itself. Identifiers are whitelisted column names (quoted), values
are bound as parameters, and only the operations below exist.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from modules import analytics
from modules.anomaly_detection import anomaly_summary_for_ai, detect_anomalies
from modules.data_loader import is_datetime, is_numeric
from modules.data_profiler import measure_columns
from modules.forecasting import run_forecast

OPERATIONS = ("aggregate", "describe", "correlation", "trend", "anomalies", "forecast", "overview")
AGGS = {"sum": "SUM", "mean": "AVG", "median": "MEDIAN", "min": "MIN", "max": "MAX", "count": "COUNT",
        "count_distinct": "COUNT"}
AGG_LABEL = {"sum": "Total", "mean": "Average", "median": "Median", "min": "Minimum", "max": "Maximum",
             "count": "Count of", "count_distinct": "Distinct"}
GRAINS = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
FILTER_OPS = {"=", "!=", ">", ">=", "<", "<=", "in", "not in", "contains", "between"}
CHARTS = {"bar", "line", "pie", "table", "none"}
MAX_QUERIES = 4
MAX_LIMIT = 50
MAX_GROUP_BY = 2


class QueryError(ValueError):
    """A query spec failed validation. The message is safe to show to users and to the LLM."""


@dataclass
class QueryResult:
    spec: dict[str, Any]
    title: str
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict[str, Any] = field(default_factory=dict)
    sql: str | None = None
    chart: str = "none"
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


# --------------------------------------------------------------------------- validation helpers

def quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def resolve_column(name: Any, df: pd.DataFrame) -> str:
    if not isinstance(name, str) or not name.strip():
        raise QueryError("A column name is missing.")
    if name in df.columns:
        return name
    for col in df.columns:
        if col.lower() == name.lower() or _norm(col) == _norm(name):
            return col
    raise QueryError(f"Column '{name}' does not exist in the dataset.")


def _coerce_value(value: Any, s: pd.Series, col: str, warnings: list[str]) -> Any:
    if value is None:
        raise QueryError(f"Filter on '{col}' has no value.")
    if is_datetime(s):
        try:
            return pd.Timestamp(str(value)).to_pydatetime()
        except (ValueError, TypeError) as exc:
            raise QueryError(f"'{value}' is not a valid date for '{col}'.") from exc
    if is_numeric(s):
        try:
            return float(value)
        except (ValueError, TypeError) as exc:
            raise QueryError(f"'{value}' is not a number, but '{col}' is numeric.") from exc
    value = str(value)
    uniques = s.dropna().astype(str).unique()
    if value in uniques:
        return value
    lower = {u.lower(): u for u in uniques[:50000]}
    if value.lower() in lower:
        return lower[value.lower()]
    warnings.append(f"Value '{value}' was not found in column '{col}'.")
    return value


def _validate_filters(filters: Any, df: pd.DataFrame, warnings: list[str]) -> list[dict[str, Any]]:
    if not filters:
        return []
    if not isinstance(filters, list) or len(filters) > 6:
        raise QueryError("Filters must be a list of at most 6 conditions.")
    out = []
    for f in filters:
        if not isinstance(f, dict):
            raise QueryError("Each filter must be an object.")
        col = resolve_column(f.get("column"), df)
        op = str(f.get("op", "=")).lower().strip()
        op = {"==": "=", "<>": "!=", "not_in": "not in", "like": "contains"}.get(op, op)
        if op not in FILTER_OPS:
            raise QueryError(f"Filter operator '{op}' is not supported.")
        s, raw = df[col], f.get("value")
        if op in ("in", "not in"):
            values = raw if isinstance(raw, list) else [raw]
            if not values or len(values) > 50:
                raise QueryError("'in' filters need between 1 and 50 values.")
            value: Any = [_coerce_value(v, s, col, warnings) for v in values]
        elif op == "between":
            if not (isinstance(raw, list) and len(raw) == 2):
                raise QueryError("'between' filters need a [low, high] pair.")
            value = [_coerce_value(v, s, col, warnings) for v in raw]
        elif op == "contains":
            if is_numeric(s) or is_datetime(s):
                raise QueryError(f"'contains' only works on text columns ('{col}' is not text).")
            value = str(raw)
        else:
            value = _coerce_value(raw, s, col, warnings)
        out.append({"column": col, "op": op, "value": value})
    return out


def _where_sql(filters: list[dict[str, Any]]) -> tuple[str, list[Any]]:
    clauses, params = [], []
    for f in filters:
        col, op, v = quote_ident(f["column"]), f["op"], f["value"]
        if op in ("in", "not in"):
            clauses.append(f"{col} {'IN' if op == 'in' else 'NOT IN'} ({', '.join('?' * len(v))})")
            params += v
        elif op == "between":
            clauses.append(f"{col} BETWEEN ? AND ?")
            params += v
        elif op == "contains":
            clauses.append(f"CAST({col} AS VARCHAR) ILIKE ?")
            params.append(f"%{v}%")
        else:
            clauses.append(f"{col} {op} ?")
            params.append(v)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _limit(v: Any, default: int = 10) -> int:
    try:
        return max(1, min(MAX_LIMIT, int(v)))
    except (TypeError, ValueError):
        return default


def validate_spec(spec: Any, df: pd.DataFrame, roles: dict[str, str | None]) -> tuple[dict[str, Any], list[str]]:
    """Return a normalised, safe spec (or raise QueryError)."""
    if not isinstance(spec, dict):
        raise QueryError("Each query must be a JSON object.")
    warnings: list[str] = []
    op = str(spec.get("operation", "")).lower().strip()
    if op not in OPERATIONS:
        raise QueryError(f"Unknown operation '{op}'. Allowed: {', '.join(OPERATIONS)}.")
    chart = str(spec.get("chart") or "none").lower()
    out: dict[str, Any] = {"operation": op, "chart": chart if chart in CHARTS else "none",
                           "filters": _validate_filters(spec.get("filters"), df, warnings)}
    date_role = roles.get("date") if roles.get("date") in df.columns else None

    def metric_or_none(key: str = "metric") -> str | None:
        m = spec.get(key)
        return resolve_column(m, df) if m not in (None, "", "*", "rows", "records") else None

    if op == "aggregate":
        agg = str(spec.get("agg", "sum")).lower().replace("avg", "mean").replace("average", "mean")
        agg = {"nunique": "count_distinct", "distinct": "count_distinct", "total": "sum"}.get(agg, agg)
        if agg not in AGGS:
            raise QueryError(f"Aggregation '{agg}' is not supported.")
        metric = metric_or_none()
        if metric is None and agg not in ("count",):
            raise QueryError(f"Aggregation '{agg}' needs a metric column.")
        if metric and agg not in ("count", "count_distinct") and not is_numeric(df[metric]):
            raise QueryError(f"Cannot compute {agg} of '{metric}' because it is not numeric.")
        group_by = spec.get("group_by") or []
        group_by = [group_by] if isinstance(group_by, str) else group_by
        if len(group_by) > MAX_GROUP_BY:
            raise QueryError(f"Group by at most {MAX_GROUP_BY} columns.")
        group_by = [resolve_column(g, df) for g in group_by]
        grain = spec.get("time_grain")
        if grain:
            grain = str(grain).lower()
            if grain not in GRAINS:
                raise QueryError(f"Time grain '{grain}' is not supported.")
            date_col = resolve_column(spec.get("date_column"), df) if spec.get("date_column") else date_role
            if not date_col or not is_datetime(df[date_col]):
                raise QueryError("This dataset has no date column, so time-based grouping is not possible.")
            out["date_column"] = date_col
            group_by = [g for g in group_by if g != date_col]
        order = "asc" if str(spec.get("order", "desc")).lower() == "asc" else "desc"
        out.update(agg=agg, metric=metric, group_by=group_by, time_grain=grain or None, order=order,
                   limit=500 if grain else _limit(spec.get("limit"), 10))
    elif op == "describe":
        out["column"] = resolve_column(spec.get("column") or spec.get("metric"), df)
    elif op == "correlation":
        cols = spec.get("columns") or []
        cols = [resolve_column(c, df) for c in cols][:8] if cols else measure_columns(df)[:8]
        cols = [c for c in cols if is_numeric(df[c])]
        if len(cols) < 2:
            raise QueryError("Correlation needs at least two numeric columns.")
        out["columns"] = cols
    elif op in ("trend", "forecast"):
        if not date_role:
            raise QueryError("This dataset has no date column, so trends and forecasts are not possible.")
        metric = metric_or_none()
        if metric and not is_numeric(df[metric]):
            raise QueryError(f"'{metric}' is not numeric.")
        grain = str(spec.get("time_grain") or "").lower()
        out.update(metric=metric, date_column=date_role,
                   time_grain=grain if grain in GRAINS else None,
                   agg="mean" if str(spec.get("agg", "")).lower() in ("mean", "avg", "average") else "sum")
        if op == "forecast":
            out["horizon"] = max(1, min(24, int(spec.get("horizon") or 6)))
    elif op == "anomalies":
        cols = spec.get("columns") or []
        cols = [resolve_column(c, df) for c in cols][:6] if cols else measure_columns(df)[:5]
        out["columns"] = [c for c in cols if is_numeric(df[c])]
        if not out["columns"]:
            raise QueryError("Anomaly detection needs numeric columns.")
    return out, warnings


# --------------------------------------------------------------------------- execution

def _records(df: pd.DataFrame, max_rows: int = 50) -> list[dict[str, Any]]:
    out = df.head(max_rows).copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(4)
    return out.astype(object).where(out.notna(), None).to_dict("records")


def _round(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


class QueryEngine:
    """Runs validated specs against one in-memory DuckDB connection per dataset."""

    def __init__(self, df: pd.DataFrame, roles: dict[str, str | None]):
        self.df = df
        self.roles = roles
        self.con = duckdb.connect(database=":memory:")
        self.con.register("dataset", df)

    def close(self) -> None:
        self.con.close()

    def _filtered(self, filters: list[dict[str, Any]]) -> pd.DataFrame:
        if not filters:
            return self.df
        where, params = _where_sql(filters)
        return self.con.execute(f"SELECT * FROM dataset{where}", params).df()

    def run(self, raw_spec: dict[str, Any]) -> QueryResult:
        try:
            spec, warnings = validate_spec(raw_spec, self.df, self.roles)
        except QueryError as exc:
            return QueryResult(spec=raw_spec if isinstance(raw_spec, dict) else {}, title="Invalid query", error=str(exc))
        try:
            handler = getattr(self, f"_run_{spec['operation']}")
            result: QueryResult = handler(spec)
        except QueryError as exc:
            return QueryResult(spec=spec, title="Query failed", error=str(exc))
        except duckdb.Error as exc:
            return QueryResult(spec=spec, title="Query failed", error=f"The query could not be executed: {exc}")
        result.warnings = warnings + result.warnings
        if spec["filters"]:
            result.summary["filters"] = [{**f, "value": _round(f["value"]) if not isinstance(f["value"], list)
                                          else [_round(v) for v in f["value"]]} for f in spec["filters"]]
        return result

    # -- operations ---------------------------------------------------------
    def _run_aggregate(self, spec: dict[str, Any]) -> QueryResult:
        agg, metric, group_by, grain = spec["agg"], spec["metric"], spec["group_by"], spec["time_grain"]
        if metric is None:
            expr, value_name = "COUNT(*)", "Record count"
        elif agg == "count_distinct":
            expr, value_name = f"COUNT(DISTINCT {quote_ident(metric)})", f"Distinct {metric}"
        elif agg == "count":
            expr, value_name = f"COUNT({quote_ident(metric)})", f"Count of {metric}"
        else:
            expr, value_name = f"{AGGS[agg]}({quote_ident(metric)})", f"{AGG_LABEL[agg]} {metric}"
        select, groups = [], []
        if grain:
            select.append(f"date_trunc('{grain}', {quote_ident(spec['date_column'])}) AS \"Period\"")
            groups.append('"Period"')
        for g in group_by:
            select.append(quote_ident(g))
            groups.append(quote_ident(g))
        select.append(f"{expr} AS {quote_ident(value_name)}")
        where, params = _where_sql(spec["filters"])
        sql = f"SELECT {', '.join(select)} FROM dataset{where}"
        if groups:
            sql += " GROUP BY ALL"
            if grain:
                sql += ' ORDER BY "Period" ASC' + (f", {quote_ident(value_name)} DESC" if group_by else "")
            else:
                sql += f" ORDER BY {quote_ident(value_name)} {spec['order'].upper()} NULLS LAST"
            sql += f" LIMIT {spec['limit']}"
        data = self.con.execute(sql, params).df()

        summary: dict[str, Any] = {"value_column": value_name}
        if groups:
            n_groups = self.con.execute(
                f"SELECT COUNT(*) FROM (SELECT DISTINCT {', '.join(select[:-1])} FROM dataset{where})", params).fetchone()[0]
            overall = self.con.execute(f"SELECT {expr} FROM dataset{where}", params).fetchone()[0]
            summary.update(total_groups=int(n_groups), overall_value=_round(overall),
                           rows_returned=len(data), truncated=len(data) < n_groups)
            if agg in ("sum", "count") and overall and not grain:
                data_share = data.copy()
                data_share["share_of_total_pct"] = data_share[value_name] / overall * 100
                summary["rows"] = _records(data_share)
            else:
                summary["rows"] = _records(data)
        else:
            summary["value"] = _round(data.iloc[0, 0]) if not data.empty else None
            summary["rows_matched"] = int(self.con.execute(f"SELECT COUNT(*) FROM dataset{where}", params).fetchone()[0])
        title = value_name + (f" by {', '.join(([spec['time_grain']] if grain else []) + group_by)}" if groups else "")
        chart = spec["chart"]
        if chart == "none" and groups:
            chart = "line" if grain else "bar"
        return QueryResult(spec, title, data, summary, sql, chart)

    def _run_describe(self, spec: dict[str, Any]) -> QueryResult:
        col = spec["column"]
        s = self._filtered(spec["filters"])[col]
        summary: dict[str, Any] = {"column": col, "count": int(s.notna().sum()), "missing": int(s.isna().sum())}
        data = pd.DataFrame()
        if is_numeric(s):
            d = s.describe(percentiles=[0.25, 0.5, 0.75])
            summary.update({k: _round(v) for k, v in d.items() if k != "count"})
            summary["sum"] = _round(s.sum())
        elif is_datetime(s):
            summary.update(min=_round(s.min()), max=_round(s.max()), span_days=int((s.max() - s.min()).days))
        else:
            vc = s.value_counts().head(15)
            data = pd.DataFrame({col: vc.index.astype(str), "Count": vc.values})
            summary.update(distinct=int(s.nunique()),
                           top_values=[{"value": k, "count": int(v), "pct": round(100 * v / max(s.notna().sum(), 1), 2)}
                                       for k, v in vc.items()])
        return QueryResult(spec, f"Summary of {col}", data, summary, None, "bar" if not data.empty else "none")

    def _run_correlation(self, spec: dict[str, Any]) -> QueryResult:
        frame = self._filtered(spec["filters"])[spec["columns"]]
        corr = frame.corr()
        pairs = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append({"a": cols[i], "b": cols[j], "r": _round(corr.iloc[i, j])})
        pairs.sort(key=lambda p: -abs(p["r"] or 0))
        return QueryResult(spec, "Correlation between numeric columns", corr, {"pairs": pairs[:15]}, None, "none")

    def _series_args(self, spec: dict[str, Any], frame: pd.DataFrame) -> tuple[str, str | None, str]:
        grain = GRAINS[spec["time_grain"]] if spec.get("time_grain") else analytics.auto_grain(frame[spec["date_column"]])
        return spec["date_column"], spec["metric"], grain

    def _run_trend(self, spec: dict[str, Any]) -> QueryResult:
        frame = self._filtered(spec["filters"])
        date_col, metric, grain = self._series_args(spec, frame)
        agg = spec["agg"] if metric else "count"
        ts = analytics.time_series(frame, date_col, metric, grain, agg)
        tr = analytics.trend_analysis(ts, grain)
        if tr is None:
            raise QueryError("Not enough periods to analyse a trend (need at least 3).")
        summary = {k: _round(v) for k, v in tr.items() if k not in ("fitted", "pop_growth")}
        summary.update(metric=metric or "record count", aggregation=agg, frequency=analytics.GRAIN_LABELS[grain],
                       series=_records(ts.rename(columns={"period": "Period", "value": "Value"}), 60))
        data = ts.rename(columns={"period": "Period", "value": metric or "Records"})
        return QueryResult(spec, f"{analytics.GRAIN_LABELS[grain]} trend of {metric or 'records'}", data, summary,
                           None, "line")

    def _run_forecast(self, spec: dict[str, Any]) -> QueryResult:
        frame = self._filtered(spec["filters"])
        date_col, metric, grain = self._series_args(spec, frame)
        if grain == "Y":
            grain = "Q"
        res = run_forecast(frame, date_col, metric, grain, spec["horizon"], spec["agg"])
        if not res.ok:
            raise QueryError(res.message)
        summary = {"model": res.model_name, "frequency": analytics.GRAIN_LABELS[grain],
                   "holdout_metrics": {k: _round(v) for k, v in res.metrics.items()},
                   "forecast": _records(res.forecast), "notes": res.notes,
                   "last_actual_periods": _records(res.history.tail(6))}
        data = pd.concat([res.history.assign(type="Actual").rename(columns={"value": "Value"}),
                          res.forecast.rename(columns={"forecast": "Value"})[["period", "Value"]].assign(type="Forecast")])
        data = data.rename(columns={"period": "Period"})[["Period", "type", "Value"]]
        return QueryResult(spec, f"{spec['horizon']}-period forecast of {metric or 'records'}", data, summary, None, "line")

    def _run_anomalies(self, spec: dict[str, Any]) -> QueryResult:
        frame = self._filtered(spec["filters"])
        res = detect_anomalies(frame, spec["columns"])
        if not res.ok:
            raise QueryError(res.message)
        context_cols = [c for c in (self.roles.get("date"), self.roles.get("order_id"), self.roles.get("product"),
                                    self.roles.get("category"), self.roles.get("region")) if c] + spec["columns"]
        summary = anomaly_summary_for_ai(res, context_cols)
        top = res.data[res.data["is_anomaly"]].nlargest(15, "anomaly_score")
        return QueryResult(spec, "Unusual records (Isolation Forest)", top[[c for c in context_cols if c in top] + ["anomaly_score"]],
                           summary, None, "none")

    def _run_overview(self, spec: dict[str, Any]) -> QueryResult:
        frame = self._filtered(spec["filters"])
        kpis = analytics.compute_kpis(frame, self.roles)
        summary = {
            "rows": len(frame),
            "kpis": [{"name": k.label, "value": _round(k.value), "change_pct": _round(k.delta_pct),
                      "change_period": k.delta_label} for k in kpis],
            "computed_insights": [i.replace("**", "") for i in analytics.generate_insights(frame, self.roles)],
        }
        return QueryResult(spec, "Dataset overview", pd.DataFrame(), summary, None, "none")


def run_queries(df: pd.DataFrame, roles: dict[str, str | None], specs: list[dict[str, Any]]) -> list[QueryResult]:
    engine = QueryEngine(df, roles)
    try:
        return [engine.run(s) for s in specs[:MAX_QUERIES]]
    finally:
        engine.close()
