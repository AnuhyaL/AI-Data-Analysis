"""Dataset profiling: column roles, data types, quality metrics and outliers."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from modules.data_loader import datetime_parse_rate, is_datetime, is_numeric, numeric_parse_rate

# Semantic roles the app understands. Order of keywords = priority.
ROLE_LABELS = {
    "date": "Date",
    "revenue": "Revenue / Sales",
    "profit": "Profit",
    "quantity": "Quantity",
    "discount": "Discount",
    "order_id": "Order ID",
    "customer": "Customer",
    "product": "Product",
    "category": "Category",
    "subcategory": "Sub-category",
    "region": "Region",
    "segment": "Segment",
}

_ROLE_RULES: dict[str, dict[str, Any]] = {
    "date": {"kw": ["order date", "transaction date", "invoice date", "sale date", "date", "timestamp",
                    "datetime", "created at", "time", "period", "month"], "kind": "datetime"},
    "revenue": {"kw": ["sales", "revenue", "total sales", "net sales", "gross sales", "sales amount", "turnover",
                       "amount", "total amount", "income", "total", "value"], "kind": "numeric",
                "exclude": ["profit", "discount", "cost", "id", "tax", "quantity"]},
    "profit": {"kw": ["profit", "net profit", "gross profit", "margin", "earnings", "net income"], "kind": "numeric",
               "exclude": ["%", "pct", "percent", "ratio"]},
    "quantity": {"kw": ["quantity", "qty", "units", "units sold", "volume", "count"], "kind": "numeric"},
    "discount": {"kw": ["discount", "discount rate", "markdown"], "kind": "numeric"},
    "order_id": {"kw": ["order id", "order no", "order number", "invoice id", "invoice no", "invoice",
                        "transaction id", "receipt id", "order"], "kind": "any",
                 "exclude": ["date", "priority", "quantity", "status"]},
    "customer": {"kw": ["customer id", "customer name", "customer", "client", "client name", "buyer"],
                 "kind": "any", "exclude": ["segment", "type"]},
    "product": {"kw": ["product name", "product", "item name", "item", "sku", "product id", "description"],
                "kind": "text", "exclude": ["category", "type"]},
    "category": {"kw": ["category", "product category", "department", "product line", "group", "class", "type"],
                 "kind": "categorical", "exclude": ["sub"]},
    "subcategory": {"kw": ["sub category", "subcategory", "sub type", "sub group"], "kind": "categorical"},
    "region": {"kw": ["region", "territory", "zone", "area", "market", "country", "state", "city", "location",
                      "branch", "store"], "kind": "categorical"},
    "segment": {"kw": ["segment", "customer segment", "channel", "customer type", "sales channel"],
                "kind": "categorical"},
}
_ROLE_PRIORITY = ["date", "order_id", "profit", "discount", "quantity", "revenue", "subcategory", "category",
                  "region", "segment", "customer", "product"]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9%]+", " ", str(name).lower()).strip()


def _kind_ok(s: pd.Series, kind: str) -> bool:
    if kind == "numeric":
        return is_numeric(s)
    if kind == "datetime":
        return is_datetime(s)
    if kind in ("categorical", "text"):
        if is_numeric(s) or is_datetime(s):
            return False
        if kind == "categorical":
            n = s.nunique(dropna=True)
            return 1 < n <= max(60, int(len(s) * 0.05)) and n < len(s)
        return True
    return True


def _score(col: str, rule: dict[str, Any]) -> int:
    name = _norm(col)
    if any(ex in name for ex in rule.get("exclude", [])):
        return 0
    best, kws = 0, rule["kw"]
    for rank, kw in enumerate(kws):
        weight = len(kws) - rank
        if name == kw:
            best = max(best, 200 + weight)
        elif re.search(rf"(^|\s){re.escape(kw)}(\s|$)", name):
            best = max(best, 100 + weight)
    return best


def detect_column_roles(df: pd.DataFrame) -> dict[str, str | None]:
    """Map semantic roles to column names using names + dtypes. Each column is used once."""
    roles: dict[str, str | None] = {r: None for r in ROLE_LABELS}
    used: set[str] = set()
    for role in _ROLE_PRIORITY:
        rule = _ROLE_RULES[role]
        candidates = []
        for col in df.columns:
            if col in used:
                continue
            score = _score(col, rule)
            if score and _kind_ok(df[col], rule["kind"]):
                candidates.append((score, -list(df.columns).index(col), col))
        if candidates:
            roles[role] = max(candidates)[2]
            used.add(roles[role])
    # Fallback: if no name matched for date, use the first datetime column
    if roles["date"] is None:
        dt_cols = [c for c in df.columns if is_datetime(df[c]) and c not in used]
        roles["date"] = dt_cols[0] if dt_cols else None
    return roles


def semantic_type(s: pd.Series) -> str:
    if is_datetime(s):
        return "datetime"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    n_unique = s.nunique(dropna=True)
    n = s.notna().sum()
    if is_numeric(s):
        if n_unique <= 2:
            return "boolean"
        if pd.api.types.is_integer_dtype(s) and n > 20 and n_unique == n and _looks_like_id_name(s.name):
            return "identifier"
        return "numeric"
    if n and n_unique == n and n > 20:
        return "identifier"
    avg_len = s.dropna().astype(str).str.len().mean() if n else 0
    if n_unique <= max(50, n * 0.05):
        return "categorical"
    return "text" if avg_len > 30 else "categorical-high"


def _looks_like_id_name(name: Any) -> bool:
    return bool(re.search(r"(^|[^a-z])(id|no|number|key|index|code)([^a-z]|$)", str(name).lower()))


def is_measure_column(df: pd.DataFrame, col: str) -> bool:
    """Numeric column that represents a quantity (not an ID / code / boolean flag)."""
    s = df[col]
    return is_numeric(s) and semantic_type(s) == "numeric" and not _looks_like_id_name(col)


def measure_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_measure_column(df, c)]


def dimension_columns(df: pd.DataFrame, max_unique: int = 60) -> list[str]:
    out = []
    for c in df.columns:
        s = df[c]
        if is_numeric(s) or is_datetime(s):
            continue
        n = s.nunique(dropna=True)
        if 1 < n <= max_unique:
            out.append(c)
    return out


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    s = s.dropna()
    if s.empty:
        return (np.nan, np.nan)
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def iqr_outlier_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    lo, hi = iqr_bounds(s, k)
    if np.isnan(lo) or lo == hi:
        return pd.Series(False, index=s.index)
    return (s < lo) | (s > hi)


def zscore_outlier_mask(s: pd.Series, threshold: float = 3.0) -> pd.Series:
    std = s.std()
    if not std or np.isnan(std):
        return pd.Series(False, index=s.index)
    return ((s - s.mean()).abs() / std) > threshold


def outlier_summary(df: pd.DataFrame, method: str = "iqr", k: float = 1.5, z: float = 3.0) -> pd.DataFrame:
    rows = []
    for col in measure_columns(df):
        s = df[col]
        mask = iqr_outlier_mask(s, k) if method == "iqr" else zscore_outlier_mask(s, z)
        lo, hi = iqr_bounds(s, k) if method == "iqr" else (s.mean() - z * s.std(), s.mean() + z * s.std())
        rows.append({
            "Column": col, "Outliers": int(mask.sum()), "Outlier %": round(100 * mask.mean(), 2),
            "Lower bound": round(lo, 2), "Upper bound": round(hi, 2),
            "Min": round(float(s.min()), 2) if s.notna().any() else np.nan,
            "Max": round(float(s.max()), 2) if s.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def format_issues(df: pd.DataFrame, roles: dict[str, str | None] | None = None) -> list[dict[str, str]]:
    """Data-format validation: values that do not match the column's apparent type."""
    issues: list[dict[str, str]] = []
    for col in df.columns:
        s = df[col]
        if is_numeric(s) or is_datetime(s):
            if s.notna().sum() and s.nunique(dropna=True) == 1:
                issues.append({"column": col, "severity": "low", "issue": "Column has a single constant value."})
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        num_rate = numeric_parse_rate(s)
        if 0.8 <= num_rate < 1.0:
            bad = int(round((1 - num_rate) * len(non_null)))
            issues.append({"column": col, "severity": "high",
                           "issue": f"Mostly numeric but {bad} value(s) are not valid numbers."})
            continue
        dt_rate = datetime_parse_rate(s)
        if 0.8 <= dt_rate < 1.0:
            issues.append({"column": col, "severity": "high",
                           "issue": f"Looks like a date column but ~{100 * (1 - dt_rate):.1f}% of values are not valid dates."})
            continue
        as_str = non_null.astype(str)
        ws = int((as_str != as_str.str.strip()).sum())
        if ws:
            issues.append({"column": col, "severity": "medium", "issue": f"{ws} value(s) have leading/trailing spaces."})
        if as_str.nunique() <= 1000:
            canon = as_str.str.strip().str.lower()
            variants = as_str.str.strip().groupby(canon).nunique()
            n_bad = int((variants > 1).sum())
            if n_bad:
                issues.append({"column": col, "severity": "medium",
                               "issue": f"{n_bad} value(s) appear with inconsistent capitalisation."})
    if roles:
        q = roles.get("quantity")
        if q and q in df and (df[q] < 0).any():
            issues.append({"column": q, "severity": "medium",
                           "issue": f"{int((df[q] < 0).sum())} negative quantity value(s)."})
        d = roles.get("date")
        if d and d in df and is_datetime(df[d]):
            future = int((df[d] > pd.Timestamp.now() + pd.Timedelta(days=1)).sum())
            if future:
                issues.append({"column": d, "severity": "low", "issue": f"{future} date(s) are in the future."})
    return issues


def profile_dataset(df: pd.DataFrame, roles: dict[str, str | None] | None = None) -> dict[str, Any]:
    roles = roles or detect_column_roles(df)
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())

    columns = []
    for col in df.columns:
        s = df[col]
        info: dict[str, Any] = {
            "Column": col,
            "Data type": str(s.dtype),
            "Semantic type": semantic_type(s),
            "Missing": int(s.isna().sum()),
            "Missing %": round(100 * s.isna().mean(), 2),
            "Unique": int(s.nunique(dropna=True)),
            "Sample values": ", ".join(map(str, s.dropna().unique()[:3]))[:80],
        }
        role = next((ROLE_LABELS[r] for r, c in roles.items() if c == col), "")
        info["Detected role"] = role
        columns.append(info)

    outliers = outlier_summary(df)
    outlier_cells = int(outliers["Outliers"].sum()) if not outliers.empty else 0
    measure_cells = max(len(measure_columns(df)) * n_rows, 1)
    issues = format_issues(df, roles)

    missing_pct = 100 * missing_cells / total_cells
    dup_pct = 100 * dup_rows / max(n_rows, 1)
    outlier_pct = 100 * outlier_cells / measure_cells
    penalty = (min(missing_pct * 1.5, 40) + min(dup_pct * 3, 20)
               + min(sum(3 if i["severity"] == "high" else 1.5 if i["severity"] == "medium" else 0.5 for i in issues), 20)
               + min(outlier_pct * 0.5, 10))
    return {
        "rows": n_rows,
        "columns": n_cols,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 ** 2, 2),
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 2),
        "duplicate_rows": dup_rows,
        "duplicate_pct": round(dup_pct, 2),
        "outlier_cells": outlier_cells,
        "outlier_pct": round(outlier_pct, 2),
        "column_table": pd.DataFrame(columns),
        "outliers": outliers,
        "issues": issues,
        "quality_score": round(max(0.0, 100 - penalty), 1),
        "type_counts": pd.Series([c["Semantic type"] for c in columns]).value_counts().to_dict(),
        "roles": roles,
    }


def schema_summary(df: pd.DataFrame, roles: dict[str, str | None], top_n: int = 12) -> list[dict[str, Any]]:
    """Compact, aggregated description of every column - safe to share with the LLM."""
    out = []
    for col in df.columns:
        s = df[col]
        entry: dict[str, Any] = {"name": col, "type": semantic_type(s), "missing_pct": round(100 * s.isna().mean(), 1)}
        role = next((r for r, c in roles.items() if c == col), None)
        if role:
            entry["role"] = role
        if is_datetime(s) and s.notna().any():
            entry["min"], entry["max"] = str(s.min().date()), str(s.max().date())
        elif is_numeric(s) and s.notna().any():
            entry.update({"min": _r(s.min()), "max": _r(s.max()), "mean": _r(s.mean()), "sum": _r(s.sum())})
        else:
            entry["distinct"] = int(s.nunique(dropna=True))
            if entry["distinct"] <= 200:
                entry["top_values"] = [str(v) for v in s.value_counts().head(top_n).index]
        out.append(entry)
    return out


def _r(v: Any) -> float:
    return round(float(v), 2)
