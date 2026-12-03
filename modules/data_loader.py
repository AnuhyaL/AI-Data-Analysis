"""File loading, validation and lossless type inference."""
from __future__ import annotations

import csv
import io
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from modules.config import ALLOWED_EXTENSIONS, MAX_FILE_MB, MAX_ROWS


class DataLoadError(Exception):
    """Raised with a user-facing message when a file cannot be loaded."""


@dataclass
class LoadResult:
    df: pd.DataFrame
    name: str
    notes: list[str] = field(default_factory=list)


_CURRENCY_RE = re.compile(r"[,\s$€£¥₹]")
_ID_HINT_RE = re.compile(r"(^|[^a-z])(id|zip|postal|code|phone|sku)([^a-z]|$)")
_DATE_HINT_RE = re.compile(r"date|time|day|month|period|timestamp|year")


def validate_upload(filename: str, size_bytes: int) -> str:
    """Return the lower-case extension, or raise DataLoadError."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DataLoadError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a CSV or Excel (.xlsx, .xls) file."
        )
    if size_bytes == 0:
        raise DataLoadError("The uploaded file is empty.")
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        raise DataLoadError(f"File is larger than the {MAX_FILE_MB} MB limit.")
    return ext


def list_excel_sheets(data: bytes, ext: str) -> list[str]:
    try:
        engine = "xlrd" if ext == ".xls" else "openpyxl"
        return pd.ExcelFile(io.BytesIO(data), engine=engine).sheet_names
    except Exception as exc:
        raise DataLoadError(f"Could not read the Excel workbook: {exc}") from exc


def _read_csv(data: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        sample = text[:20000]
        try:
            sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
        try:
            return pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError("The CSV file contains no data.") from exc
        except Exception as exc:  # malformed rows etc.
            last_error = exc
    raise DataLoadError(f"Could not parse the CSV file: {last_error}")


def read_bytes(data: bytes, filename: str, sheet: str | int | None = 0) -> LoadResult:
    """Parse raw file bytes into a tidy DataFrame."""
    ext = validate_upload(filename, len(data))
    if ext == ".csv":
        df = _read_csv(data)
    else:
        try:
            engine = "xlrd" if ext == ".xls" else "openpyxl"
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0, engine=engine)
        except Exception as exc:
            raise DataLoadError(f"Could not read the Excel file: {exc}") from exc
    return prepare_dataframe(df, Path(filename).name)


def load_file(file_obj: BinaryIO, filename: str, sheet: str | int | None = 0) -> LoadResult:
    return read_bytes(file_obj.read(), filename, sheet)


def load_path(path: str | Path) -> LoadResult:
    path = Path(path)
    return read_bytes(path.read_bytes(), path.name)


def _clean_column_names(columns: pd.Index) -> list[str]:
    names, seen = [], {}
    for i, col in enumerate(columns):
        name = re.sub(r"\s+", " ", str(col)).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"Column {i + 1}"
        base, n = name, seen.get(name.lower(), 0)
        while name.lower() in seen:
            n += 1
            name = f"{base} ({n})"
        seen[base.lower()] = n
        seen[name.lower()] = 0
        names.append(name)
    return names


def prepare_dataframe(df: pd.DataFrame, name: str) -> LoadResult:
    """Validate shape, tidy headers, drop fully-empty rows/cols and infer types."""
    notes: list[str] = []
    if df is None or df.shape[1] == 0:
        raise DataLoadError("No columns were found in the file.")
    df = df.copy()
    df.columns = _clean_column_names(df.columns)

    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        notes.append(f"Dropped {len(empty_cols)} completely empty column(s): {', '.join(empty_cols[:5])}")
    before = len(df)
    df = df.dropna(how="all")
    if len(df) < before:
        notes.append(f"Dropped {before - len(df)} completely empty row(s).")
    if df.empty or df.shape[1] == 0:
        raise DataLoadError("The file does not contain any data rows.")
    if len(df) > MAX_ROWS:
        raise DataLoadError(f"The dataset has {len(df):,} rows; the limit is {MAX_ROWS:,}.")

    df = df.reset_index(drop=True)
    df, converted = infer_types(df)
    if converted:
        notes.append("Detected types: " + ", ".join(f"{c} → {t}" for c, t in converted.items()))
    return LoadResult(df=df, name=name, notes=notes)


def try_parse_numeric(s: pd.Series) -> pd.Series:
    """Parse text such as '$1,234.50' to numbers; failures become NaN."""
    cleaned = s.astype("string").str.replace(_CURRENCY_RE, "", regex=True)
    cleaned = cleaned.str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # (123) accounting negatives
    return pd.to_numeric(cleaned, errors="coerce")


def try_parse_datetime(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s, errors="coerce")
        if parsed.notna().sum() < s.notna().sum():
            try:
                parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                pass
    return parsed


def numeric_parse_rate(s: pd.Series) -> float:
    non_null = s.dropna()
    if non_null.empty:
        return 0.0
    return float(try_parse_numeric(non_null).notna().mean())


def datetime_parse_rate(s: pd.Series) -> float:
    non_null = s.dropna().astype(str)
    if non_null.empty:
        return 0.0
    # Pure numbers ("12", "2023") are not treated as dates
    if non_null.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:
        return 0.0
    sample = non_null.sample(min(len(non_null), 2000), random_state=0)
    return float(try_parse_datetime(sample).notna().mean())


def infer_types(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Convert text columns to numeric/datetime only when *every* value parses (lossless)."""
    converted: dict[str, str] = {}
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        lname = col.lower()
        has_leading_zeros = non_null.astype(str).str.match(r"^\s*0\d").any()  # e.g. zip codes, "007"
        if not _ID_HINT_RE.search(lname) and not has_leading_zeros and numeric_parse_rate(s) == 1.0:
            out[col] = try_parse_numeric(s)
            converted[col] = "number"
            continue
        if (_DATE_HINT_RE.search(lname) or non_null.astype(str).str.contains(r"[-/:]").mean() > 0.9):
            if datetime_parse_rate(s) == 1.0:
                parsed = try_parse_datetime(s)
                if parsed.notna().sum() == non_null.shape[0]:
                    out[col] = parsed
                    converted[col] = "date"
                    continue
        # Normalise mixed object columns to plain strings for consistent downstream handling
        if non_null.map(type).nunique() > 1:
            out[col] = s.where(s.isna(), s.astype(str))
    for col in out.select_dtypes(include="bool").columns:
        out[col] = out[col].astype(int)
    return out, converted


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    out = df.copy()
    for col in out.select_dtypes(include=["datetimetz"]).columns:
        out[col] = out[col].dt.tz_localize(None)
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        out.to_excel(writer, index=False, sheet_name="Cleaned Data")
    return buf.getvalue()


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def is_datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)

