"""Cleaning recommendations and user-approved cleaning operations.

Every operation is a pure function: it receives a DataFrame and returns a new
one plus a human-readable log message. Nothing is applied until the user
approves it in the UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from modules.data_loader import (datetime_parse_rate, is_datetime, is_numeric, numeric_parse_rate,
                                 try_parse_datetime, try_parse_numeric)
from modules.data_profiler import iqr_bounds, iqr_outlier_mask, measure_columns

DROP_COLUMN_MISSING_PCT = 60.0


@dataclass
class CleaningOperation:
    kind: str
    column: str | None
    title: str
    description: str
    affected: int
    severity: str = "medium"           # high | medium | low
    recommended: bool = True
    strategy: str | None = None
    strategies: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return f"{self.kind}::{self.column or '*'}"


# --------------------------------------------------------------------------- recommendations

def recommend_operations(df: pd.DataFrame, roles: dict[str, str | None] | None = None) -> list[CleaningOperation]:
    roles = roles or {}
    ops: list[CleaningOperation] = []
    n = len(df)

    dups = int(df.duplicated().sum())
    if dups:
        ops.append(CleaningOperation(
            "drop_duplicates", None, "Remove duplicate rows",
            f"{dups} row(s) are exact copies of another row. The first occurrence is kept.", dups, "high"))

    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        missing_pct = 100 * missing / max(n, 1)

        if missing_pct >= DROP_COLUMN_MISSING_PCT:
            ops.append(CleaningOperation(
                "drop_column", col, f"Drop column '{col}'",
                f"{missing_pct:.1f}% of values are missing, so the column has little analytical value.",
                missing, "high"))
            continue

        if not (is_numeric(s) or is_datetime(s)) and s.notna().any():
            num_rate = numeric_parse_rate(s)
            dt_rate = datetime_parse_rate(s) if num_rate < 0.8 else 0.0
            if 0.8 <= num_rate < 1.0:
                bad = int(s.notna().sum() - try_parse_numeric(s).notna().sum())
                ops.append(CleaningOperation(
                    "to_numeric", col, f"Convert '{col}' to numbers",
                    f"{100 * num_rate:.1f}% of values are numeric. {bad} invalid value(s) will become missing.",
                    bad, "high"))
                continue
            if 0.8 <= dt_rate < 1.0:
                bad = int(s.notna().sum() - try_parse_datetime(s).notna().sum())
                ops.append(CleaningOperation(
                    "to_datetime", col, f"Convert '{col}' to dates",
                    f"Most values are dates. {bad} invalid value(s) will become missing.", bad, "high"))
                continue
            changed = _text_changes(s)
            if changed:
                ops.append(CleaningOperation(
                    "standardize_text", col, f"Standardise text in '{col}'",
                    f"{changed} value(s) have extra spaces or inconsistent capitalisation "
                    "(e.g. 'west' vs 'West'). They will be trimmed and mapped to the most common spelling.",
                    changed, "medium"))

        if missing:
            if is_numeric(s):
                strategies = ["median", "mean", "zero", "drop rows"]
                default = "median"
            elif is_datetime(s):
                strategies = ["drop rows", "forward fill"]
                default = "drop rows"
            else:
                strategies = ["'Unknown'", "most frequent", "drop rows"]
                default = "'Unknown'"
            ops.append(CleaningOperation(
                "fill_missing", col, f"Handle missing values in '{col}'",
                f"{missing} missing value(s) ({missing_pct:.1f}%).", missing,
                "high" if missing_pct > 10 else "medium", True, default, strategies))

    q = roles.get("quantity")
    if q and q in df and is_numeric(df[q]):
        neg = int((df[q] < 0).sum())
        if neg:
            ops.append(CleaningOperation(
                "drop_negative", q, f"Remove negative values in '{q}'",
                f"{neg} row(s) have a negative quantity. Keep them if they represent returns.", neg, "medium", False))

    for col in measure_columns(df):
        n_out = int(iqr_outlier_mask(df[col]).sum())
        if n_out:
            lo, hi = iqr_bounds(df[col])
            ops.append(CleaningOperation(
                "cap_outliers", col, f"Cap outliers in '{col}'",
                f"{n_out} value(s) fall outside the IQR range [{lo:,.2f}, {hi:,.2f}] and would be clipped to it. "
                "Not recommended by default - large values are often genuine business events.",
                n_out, "low", False))
    return ops


def _text_changes(s: pd.Series) -> int:
    mapped = _standardize_text(s)
    a, b = s.dropna().astype(str), mapped.dropna().astype(str)
    return int((a != b.loc[a.index]).sum())


def _standardize_text(s: pd.Series) -> pd.Series:
    out = s.copy()
    mask = out.notna()
    stripped = out[mask].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    if stripped.nunique() <= 5000:
        canon = stripped.str.lower()
        most_common = stripped.groupby(canon).agg(lambda x: x.value_counts().index[0])
        stripped = canon.map(most_common)
    out.loc[mask] = stripped
    return out


# --------------------------------------------------------------------------- operations

def _op_drop_duplicates(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out = df.drop_duplicates().reset_index(drop=True)
    return out, f"Removed {len(df) - len(out)} duplicate row(s)."


def _op_drop_column(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    return df.drop(columns=[op.column]), f"Dropped column '{op.column}'."


def _op_to_numeric(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    before = out[op.column].isna().sum()
    out[op.column] = try_parse_numeric(out[op.column])
    return out, f"Converted '{op.column}' to numeric ({int(out[op.column].isna().sum() - before)} invalid → missing)."


def _op_to_datetime(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    before = out[op.column].isna().sum()
    out[op.column] = try_parse_datetime(out[op.column])
    return out, f"Converted '{op.column}' to dates ({int(out[op.column].isna().sum() - before)} invalid → missing)."


def _op_standardize_text(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    changed = _text_changes(out[op.column])
    out[op.column] = _standardize_text(out[op.column])
    return out, f"Standardised {changed} text value(s) in '{op.column}'."


def _op_fill_missing(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out, col, strategy = df.copy(), op.column, op.strategy or (op.strategies[0] if op.strategies else "drop rows")
    n_missing = int(out[col].isna().sum())
    if strategy == "drop rows":
        out = out[out[col].notna()].reset_index(drop=True)
        return out, f"Dropped {n_missing} row(s) with missing '{col}'."
    if strategy == "median":
        value = out[col].median()
    elif strategy == "mean":
        value = out[col].mean()
    elif strategy == "zero":
        value = 0
    elif strategy == "forward fill":
        out[col] = out[col].ffill().bfill()
        return out, f"Forward-filled {n_missing} missing value(s) in '{col}'."
    elif strategy == "most frequent":
        mode = out[col].mode(dropna=True)
        value = mode.iloc[0] if not mode.empty else "Unknown"
    else:
        value = "Unknown"
    out[col] = out[col].fillna(value)
    if strategy in ("median", "mean"):
        how = f"the {strategy} ({value:,.2f})"
    elif strategy == "most frequent":
        how = f"the most frequent value ('{value}')"
    else:
        how = f"'{value}'" if isinstance(value, str) else f"{value}"
    return out, f"Filled {n_missing} missing value(s) in '{col}' with {how}."


def _op_drop_negative(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out = df[~(df[op.column] < 0)].reset_index(drop=True)
    return out, f"Removed {len(df) - len(out)} row(s) with negative '{op.column}'."


def _op_cap_outliers(df: pd.DataFrame, op: CleaningOperation) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    lo, hi = iqr_bounds(out[op.column])
    n = int(iqr_outlier_mask(out[op.column]).sum())
    out[op.column] = out[op.column].clip(lo, hi)
    return out, f"Capped {n} outlier(s) in '{op.column}' to [{lo:,.2f}, {hi:,.2f}]."


OPERATIONS: dict[str, Callable[[pd.DataFrame, CleaningOperation], tuple[pd.DataFrame, str]]] = {
    "drop_duplicates": _op_drop_duplicates,
    "drop_column": _op_drop_column,
    "to_numeric": _op_to_numeric,
    "to_datetime": _op_to_datetime,
    "standardize_text": _op_standardize_text,
    "fill_missing": _op_fill_missing,
    "drop_negative": _op_drop_negative,
    "cap_outliers": _op_cap_outliers,
}
# Structural fixes first, then type fixes, then value fixes, then row removal.
_ORDER = ["drop_column", "drop_duplicates", "to_numeric", "to_datetime", "standardize_text",
          "fill_missing", "drop_negative", "cap_outliers"]


def apply_operations(df: pd.DataFrame, ops: list[CleaningOperation]) -> tuple[pd.DataFrame, list[str]]:
    out, log = df.copy(), []
    for op in sorted(ops, key=lambda o: _ORDER.index(o.kind)):
        if op.column is not None and op.column not in out.columns:
            log.append(f"Skipped '{op.title}' - column no longer exists.")
            continue
        out, message = OPERATIONS[op.kind](out, op)
        log.append(message)
    return out, log


def preview_operation(df: pd.DataFrame, op: CleaningOperation, n: int = 6) -> dict[str, Any]:
    """Before/after sample of the rows an operation touches."""
    after, message = OPERATIONS[op.kind](df, op)
    col = op.column
    if op.kind == "drop_duplicates":
        before = df[df.duplicated(keep="first")].head(n)
        return {"message": message, "before": before, "after": None, "note": "These rows will be removed."}
    if op.kind == "drop_column":
        return {"message": message, "before": df[[col]].head(n), "after": None, "note": "This column will be removed."}
    if op.kind == "drop_negative" or (op.kind == "fill_missing" and op.strategy == "drop rows"):
        removed = df[df[col] < 0] if op.kind == "drop_negative" else df[df[col].isna()]
        return {"message": message, "before": removed.head(n), "after": None, "note": "These rows will be removed."}
    if op.kind == "fill_missing":
        idx = df.index[df[col].isna()][:n]
    elif op.kind == "cap_outliers":
        idx = df.index[iqr_outlier_mask(df[col])][:n]
    else:
        changed = df[col].astype(str) != after[col].astype(str)
        idx = df.index[changed][:n]
    before_s, after_s = df.loc[idx, col], after.loc[idx, col]
    table = pd.DataFrame({"Row": idx, "Before": before_s.astype(str).values, "After": after_s.astype(str).values})
    return {"message": message, "before": table, "after": None, "note": None}
