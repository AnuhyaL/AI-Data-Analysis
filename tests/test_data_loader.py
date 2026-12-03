import io

import pandas as pd
import pytest

from modules.data_loader import DataLoadError, infer_types, load_path, read_bytes, to_excel_bytes, validate_upload
from modules.data_profiler import detect_column_roles, profile_dataset


def test_rejects_unsupported_extension():
    with pytest.raises(DataLoadError, match="Unsupported file type"):
        validate_upload("data.json", 100)


def test_rejects_empty_file():
    with pytest.raises(DataLoadError, match="empty"):
        read_bytes(b"", "empty.csv")


def test_header_only_csv_has_no_rows():
    with pytest.raises(DataLoadError, match="does not contain any data rows"):
        read_bytes(b"a,b,c\n", "header.csv")


def test_semicolon_csv_and_currency_parsing():
    data = "Date;Amount;Region\n2024-01-01;$1,200.50;West\n2024-01-02;$80;East\n".encode()
    result = read_bytes(data, "semi.csv")
    df = result.df
    assert list(df.columns) == ["Date", "Amount", "Region"]
    assert pd.api.types.is_datetime64_any_dtype(df["Date"])
    assert df["Amount"].tolist() == [1200.5, 80.0]


def test_latin1_encoding_is_supported():
    data = "City,Value\nMünchen,1\nSão Paulo,2\n".encode("latin-1")
    df = read_bytes(data, "latin.csv").df
    assert df["City"].tolist() == ["München", "São Paulo"]


def test_drops_empty_rows_columns_and_dedupes_headers():
    raw = pd.DataFrame({"a": [1, None, 3], "a ": [4, None, 6], "empty": [None, None, None]})
    df = read_bytes(raw.to_csv(index=False).encode(), "x.csv").df
    assert len(df) == 2
    assert "empty" not in df.columns
    assert len(set(df.columns)) == df.shape[1]


def test_type_inference_is_lossless():
    df = pd.DataFrame({"mixed": ["1", "2", "abc"], "ids": ["001", "002", "003"], "num": ["1.5", "2", "3"]})
    out, converted = infer_types(df)
    assert out["mixed"].dtype == object or pd.api.types.is_string_dtype(out["mixed"])  # not coerced - 'abc' would be lost
    assert "num" in converted and out["num"].tolist() == [1.5, 2.0, 3.0]
    assert "ids" not in converted  # ID-like names keep leading zeros


def test_excel_roundtrip(sales_df):
    data = to_excel_bytes(sales_df)
    df = read_bytes(data, "sales.xlsx").df
    assert len(df) == len(sales_df)
    assert pd.api.types.is_datetime64_any_dtype(df["Order Date"])


def test_sample_dataset_roles(sample_path):
    df = load_path(sample_path).df
    roles = detect_column_roles(df)
    assert roles["date"] == "Order Date"
    assert roles["revenue"] == "Sales"
    assert roles["profit"] == "Profit"
    assert roles["category"] == "Category"
    assert roles["subcategory"] == "Sub-Category"
    assert roles["region"] == "Region"


def test_roles_for_non_sales_data():
    df = pd.DataFrame({"patient": range(50), "age": range(20, 70), "ward": ["A", "B"] * 25})
    roles = detect_column_roles(df)
    assert roles["revenue"] is None and roles["date"] is None


def test_profile_counts(sample_path):
    df = load_path(sample_path).df
    p = profile_dataset(df)
    assert p["duplicate_rows"] == 18
    assert p["missing_cells"] == 60
    assert 0 <= p["quality_score"] <= 100
    assert any(i["column"] == "Region" for i in p["issues"])
