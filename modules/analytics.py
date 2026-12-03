"""KPIs, filtering, aggregation, trend analysis and rule-based insights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from modules.data_loader import is_datetime, is_numeric
from modules.data_profiler import measure_columns

GRAIN_LABELS = {"D": "Daily", "W": "Weekly", "M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}


@dataclass
class KPI:
    key: str
    label: str
    value: float
    fmt: str = "number"          # currency | number | percent | integer
    delta_pct: float | None = None
    delta_label: str | None = None
    help: str | None = None


# --------------------------------------------------------------------------- formatting

def format_value(value: float | None, fmt: str = "number", currency: str = "$") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if fmt == "percent":
        return f"{value:.1f}%"
    sign = "-" if value < 0 else ""
    v = abs(value)
    prefix = currency if fmt == "currency" else ""
    if fmt == "integer" and v < 10_000:
        return f"{sign}{prefix}{v:,.0f}"
    for div, suffix, threshold in ((1e9, "B", 1e9), (1e6, "M", 1e6), (1e3, "K", 1e4)):
        if v >= threshold:
            return f"{sign}{prefix}{v / div:,.2f}{suffix}"
    if fmt == "integer":
        return f"{sign}{prefix}{v:,.0f}"
    return f"{sign}{prefix}{v:,.2f}"


def pick_metric(df: pd.DataFrame, roles: dict[str, str | None]) -> str | None:
    if roles.get("revenue") in df.columns:
        return roles["revenue"]
    measures = measure_columns(df)
    return measures[0] if measures else None


# --------------------------------------------------------------------------- filtering

def apply_filters(df: pd.DataFrame, date_col: str | None = None, date_range: tuple | None = None,
                  selections: dict[str, list[Any]] | None = None) -> pd.DataFrame:
    out = df
    if date_col and date_range and date_col in df and is_datetime(df[date_col]):
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        out = out[(out[date_col] >= start) & (out[date_col] < end)]
    for col, values in (selections or {}).items():
        if values and col in out:
            out = out[out[col].isin(values)]
    return out


# --------------------------------------------------------------------------- KPIs

def _latest_month_pair(df: pd.DataFrame, date_col: str) -> tuple[pd.DataFrame, pd.DataFrame, str] | None:
    """Latest *complete* month vs the month before it."""
    d = df[date_col].dropna()
    if d.empty:
        return None
    periods = d.dt.to_period("M")
    last = periods.max()
    if d.max() < last.end_time.normalize() - pd.Timedelta(days=3):   # partial month - step back
        last = last - 1
    prev = last - 1
    if prev < periods.min():
        return None
    cur_df, prev_df = df[periods.reindex(df.index) == last], df[periods.reindex(df.index) == prev]
    if cur_df.empty or prev_df.empty:
        return None
    return cur_df, prev_df, f"{last.strftime('%b %Y')} vs {prev.strftime('%b %Y')}"


def _pct_change(cur: float, prev: float) -> float | None:
    if prev in (0, None) or pd.isna(prev) or pd.isna(cur):
        return None
    return float((cur - prev) / abs(prev) * 100)


def compute_kpis(df: pd.DataFrame, roles: dict[str, str | None], metric: str | None = None) -> list[KPI]:
    """KPIs adapted to whichever columns exist. Deltas compare the latest full month to the prior one."""
    rev, profit, qty, order = (roles.get(k) for k in ("revenue", "profit", "quantity", "order_id"))
    rev = rev if rev in df.columns else None
    metric = metric or rev
    date_col = roles.get("date") if roles.get("date") in df.columns else None
    pair = _latest_month_pair(df, date_col) if date_col else None

    def calc(frame: pd.DataFrame) -> dict[str, float]:
        vals: dict[str, float] = {}
        if metric:
            vals["metric"] = float(frame[metric].sum())
        if profit in frame.columns:
            vals["profit"] = float(frame[profit].sum())
            if metric:
                vals["margin"] = vals["profit"] / vals["metric"] * 100 if vals["metric"] else np.nan
        vals["orders"] = float(frame[order].nunique()) if order in frame.columns else float(len(frame))
        if metric:
            vals["aov"] = vals["metric"] / vals["orders"] if vals["orders"] else np.nan
        if qty in frame.columns:
            vals["units"] = float(frame[qty].sum())
        return vals

    now = calc(df)
    cur, prev = (calc(pair[0]), calc(pair[1])) if pair else ({}, {})
    label = pair[2] if pair else None

    def delta(key: str) -> float | None:
        if not pair or key not in cur or key == "margin":
            return None
        return _pct_change(cur[key], prev[key])

    metric_name = "Revenue" if metric and metric == rev else (metric or "")
    kpis: list[KPI] = []
    if metric:
        kpis.append(KPI("metric", f"Total {metric_name}", now["metric"], "currency" if metric == rev else "number",
                        delta("metric"), label, f"Sum of '{metric}'"))
    if "profit" in now:
        kpis.append(KPI("profit", "Total Profit", now["profit"], "currency", delta("profit"), label,
                        f"Sum of '{profit}'"))
    order_label = "Total Orders" if order in df.columns else "Total Records"
    kpis.append(KPI("orders", order_label, now["orders"], "integer", delta("orders"), label,
                    f"Distinct '{order}'" if order in df.columns else "Number of rows"))
    if metric:
        avg_label = "Avg. Order Value" if (metric == rev and order in df.columns) else f"Avg. {metric_name} per Record"
        kpis.append(KPI("aov", avg_label, now["aov"], "currency" if metric == rev else "number", delta("aov"), label))
    if "margin" in now:
        kpis.append(KPI("margin", "Profit Margin", now["margin"], "percent", None, None, "Profit ÷ revenue"))
    if "units" in now:
        kpis.append(KPI("units", "Units Sold", now["units"], "integer", delta("units"), label, f"Sum of '{qty}'"))
    for key, title in (("product", "Products"), ("category", "Categories"), ("customer", "Customers")):
        col = roles.get(key)
        if col in df.columns:
            kpis.append(KPI(key, title, float(df[col].nunique()), "integer", None, None, f"Distinct '{col}'"))
    return kpis


# --------------------------------------------------------------------------- aggregation

def auto_grain(dates: pd.Series) -> str:
    d = dates.dropna()
    if d.empty:
        return "M"
    span = (d.max() - d.min()).days
    return "M" if span >= 540 else "W" if span >= 90 else "D"


def period_start(dates: pd.Series, grain: str) -> pd.Series:
    if grain == "D":
        return dates.dt.normalize()
    return dates.dt.to_period(grain).dt.start_time


def time_series(df: pd.DataFrame, date_col: str, value_col: str | None, grain: str = "M",
                agg: str = "sum", fill_gaps: bool = True) -> pd.DataFrame:
    """Aggregate a metric per period. Returns columns ['period', 'value']."""
    data = df[[date_col] + ([value_col] if value_col else [])].dropna(subset=[date_col])
    if data.empty:
        return pd.DataFrame(columns=["period", "value"])
    periods = period_start(data[date_col], grain)
    if value_col is None or agg == "count":
        s = data.groupby(periods).size()
    else:
        s = data.groupby(periods)[value_col].agg(agg)
    if fill_gaps and len(s) > 1:
        freq = {"D": "D", "W": "W-MON", "M": "MS", "Q": "QS", "Y": "YS"}[grain]
        full = pd.date_range(s.index.min(), s.index.max(), freq=freq)
        s = s.reindex(full, fill_value=0 if agg in ("sum", "count") else np.nan)
    return pd.DataFrame({"period": s.index, "value": s.values})


def group_summary(df: pd.DataFrame, by: str, value_col: str | None, profit_col: str | None = None,
                  top_n: int | None = None, agg: str = "sum") -> pd.DataFrame:
    """Totals per group with share of total and (optionally) profit margin."""
    if value_col is None:
        g = df.groupby(by, dropna=False).size().rename("value").to_frame()
    else:
        g = df.groupby(by, dropna=False).agg(value=(value_col, agg), records=(value_col, "size"))
        g["average"] = df.groupby(by, dropna=False)[value_col].mean()
    if profit_col and profit_col in df and profit_col != value_col:
        g["profit"] = df.groupby(by, dropna=False)[profit_col].sum()
        g["margin_pct"] = np.where(g["value"] != 0, g["profit"] / g["value"] * 100, np.nan)
    total = g["value"].sum()
    g["share_pct"] = g["value"] / total * 100 if total else np.nan
    g = g.sort_values("value", ascending=False).reset_index().rename(columns={by: "group"})
    g["group"] = g["group"].astype(str)
    return g.head(top_n) if top_n else g


def fold_other(summary: pd.DataFrame, max_groups: int = 7) -> pd.DataFrame:
    """Keep the top groups, fold the rest into 'Other' (categorical palettes have 8 slots)."""
    if len(summary) <= max_groups + 1:
        return summary
    head, tail = summary.head(max_groups).copy(), summary.iloc[max_groups:]
    other = {"group": f"Other ({len(tail)})", "value": tail["value"].sum()}
    if "share_pct" in summary:
        other["share_pct"] = tail["share_pct"].sum()
    return pd.concat([head, pd.DataFrame([other])], ignore_index=True)


def cross_tab(df: pd.DataFrame, rows: str, cols: str, value_col: str | None) -> pd.DataFrame:
    if value_col:
        return pd.pivot_table(df, index=rows, columns=cols, values=value_col, aggfunc="sum", fill_value=0)
    return pd.crosstab(df[rows], df[cols])


# --------------------------------------------------------------------------- trend analysis

def trend_analysis(series: pd.DataFrame, grain: str = "M") -> dict[str, Any] | None:
    """Linear trend, growth and best/worst periods for a ['period', 'value'] series."""
    s = series.dropna(subset=["value"])
    if len(s) < 3:
        return None
    y = s["value"].to_numpy(dtype=float)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res, ss_tot = float(((y - fitted) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    k = max(1, min(3, len(y) // 4))
    first, last = y[:k].mean(), y[-k:].mean()
    growth = _pct_change(last, first)
    pop = pd.Series(y).pct_change().replace([np.inf, -np.inf], np.nan) * 100
    mean = y.mean()
    rel_slope = slope / mean * 100 if mean else 0
    direction = "upward" if rel_slope > 0.5 and r2 > 0.1 else "downward" if rel_slope < -0.5 and r2 > 0.1 else "flat"
    best, worst = int(np.argmax(y)), int(np.argmin(y))
    result = {
        "periods": len(y), "grain": grain, "slope": float(slope), "slope_pct_of_mean": float(rel_slope),
        "r2": float(r2), "direction": direction, "growth_pct": growth, "window": k,
        "first_avg": float(first), "last_avg": float(last),
        "best_period": s["period"].iloc[best], "best_value": float(y[best]),
        "worst_period": s["period"].iloc[worst], "worst_value": float(y[worst]),
        "avg_pop_growth_pct": float(pop.mean()) if pop.notna().any() else None,
        "volatility_pct": float(y.std() / mean * 100) if mean else None,
        "fitted": fitted, "pop_growth": pop.to_numpy(),
    }
    return result


def seasonality_profile(df: pd.DataFrame, date_col: str, value_col: str | None) -> dict[str, pd.DataFrame]:
    """Average value by month-of-year and day-of-week (only when enough history exists)."""
    out: dict[str, pd.DataFrame] = {}
    d = df.dropna(subset=[date_col])
    if d.empty:
        return out
    span_days = (d[date_col].max() - d[date_col].min()).days
    monthly = time_series(d, date_col, value_col, "M")
    if span_days >= 365 and len(monthly) >= 12:
        monthly["month"] = monthly["period"].dt.month
        m = monthly.groupby("month")["value"].mean()
        out["month"] = pd.DataFrame({"label": pd.to_datetime(m.index, format="%m").strftime("%b"), "value": m.values})
    daily = time_series(d, date_col, value_col, "D")
    if len(daily) >= 28:
        daily["dow"] = daily["period"].dt.day_of_week
        w = daily.groupby("dow")["value"].mean()
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        out["weekday"] = pd.DataFrame({"label": [names[i] for i in w.index], "value": w.values})
    return out


def correlation_matrix(df: pd.DataFrame, max_cols: int = 12) -> pd.DataFrame:
    cols = measure_columns(df)[:max_cols]
    return df[cols].corr(numeric_only=True) if len(cols) >= 2 else pd.DataFrame()


# --------------------------------------------------------------------------- insights

def generate_insights(df: pd.DataFrame, roles: dict[str, str | None], metric: str | None = None,
                      currency: str = "$") -> list[str]:
    """Plain-language findings computed directly from the data (no LLM involved)."""
    insights: list[str] = []
    if df.empty:
        return ["No rows match the current filters."]
    metric = metric or pick_metric(df, roles)
    rev = roles.get("revenue")
    fmt = "currency" if metric and metric == rev else "number"
    f = lambda v: format_value(v, fmt, currency)  # noqa: E731
    profit = roles.get("profit") if roles.get("profit") in df.columns else None

    if metric and profit and df[metric].sum():
        margin = df[profit].sum() / df[metric].sum() * 100
        insights.append(f"Overall profit margin is **{margin:.1f}%** "
                        f"({format_value(df[profit].sum(), 'currency', currency)} profit on {f(df[metric].sum())}).")

    for role in ("category", "region", "segment"):
        col = roles.get(role)
        if not (col in df.columns and metric):
            continue
        g = group_summary(df, col, metric, profit)
        if len(g) < 2:
            continue
        top, bottom = g.iloc[0], g.iloc[-1]
        insights.append(f"**{top['group']}** leads {col} with {f(top['value'])} "
                        f"({top['share_pct']:.1f}% of total); **{bottom['group']}** is lowest at {bottom['share_pct']:.1f}%.")
        if "margin_pct" in g and g["margin_pct"].notna().any():
            worst = g.loc[g["margin_pct"].idxmin()]
            best = g.loc[g["margin_pct"].idxmax()]
            if worst["group"] != best["group"]:
                insights.append(f"By {col}, margin ranges from **{worst['margin_pct']:.1f}%** ({worst['group']}) "
                                f"to **{best['margin_pct']:.1f}%** ({best['group']}).")

    sub = roles.get("subcategory")
    if sub in df.columns and profit:
        p = df.groupby(sub)[profit].sum()
        losing = p[p < 0].sort_values()
        if not losing.empty:
            names = ", ".join(f"{k} ({format_value(v, 'currency', currency)})" for k, v in losing.head(3).items())
            insights.append(f"Loss-making {sub} groups: {names}.")

    prod = roles.get("product")
    if prod in df.columns and metric:
        g = group_summary(df, prod, metric)
        if not g.empty:
            insights.append(f"Top {prod}: **{g.iloc[0]['group']}** with {f(g.iloc[0]['value'])} "
                            f"({g.iloc[0]['share_pct']:.1f}% of total).")

    date_col = roles.get("date")
    if date_col in df.columns and is_datetime(df[date_col]):
        grain = auto_grain(df[date_col])
        ts = time_series(df, date_col, metric, grain, "sum" if metric else "count")
        tr = trend_analysis(ts, grain)
        if tr:
            label = GRAIN_LABELS[grain].lower()
            fmt_period = (lambda p: p.strftime("%b %Y")) if grain in ("M", "Q", "Y") else (lambda p: p.strftime("%d %b %Y"))
            if tr["growth_pct"] is not None:
                insights.append(
                    f"The {label} trend is **{tr['direction']}**: the average of the last {tr['window']} periods is "
                    f"{tr['growth_pct']:+.1f}% versus the first {tr['window']} (R² of linear fit {tr['r2']:.2f}).")
            unit = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}[grain]
            insights.append(f"Best {unit}: **{fmt_period(tr['best_period'])}** "
                            f"({f(tr['best_value'])}); weakest: {fmt_period(tr['worst_period'])} ({f(tr['worst_value'])}).")

    disc = roles.get("discount")
    if disc in df.columns and profit and df[disc].nunique() > 1:
        corr = df[[disc, profit]].corr().iloc[0, 1]
        if abs(corr) >= 0.2:
            insights.append(f"{disc} and {profit} are {'negatively' if corr < 0 else 'positively'} correlated "
                            f"(r = {corr:.2f}) - {'higher discounts tend to reduce profit' if corr < 0 else 'they tend to rise together'}.")
    if not insights and metric:
        s = df[metric]
        insights.append(f"'{metric}' totals {f(s.sum())} across {len(df):,} records (mean {f(s.mean())}, median {f(s.median())}).")
    return insights


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_numeric(df[c])]
