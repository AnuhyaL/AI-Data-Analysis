import numpy as np
import pandas as pd

from modules.data_cleaner import CleaningOperation, apply_operations, preview_operation, recommend_operations


def _df():
    return pd.DataFrame({
        "Region": ["West", "west ", "East", "East", None, "West"],
        "Sales": [10.0, 20.0, np.nan, 40.0, 50.0, 10.0],
        "Amount": ["1", "2", "3", "4", "x", "6"],
    })


def test_recommendations_cover_issues():
    df = pd.concat([_df(), _df().iloc[[0]]], ignore_index=True)
    kinds = {(o.kind, o.column) for o in recommend_operations(df)}
    assert ("drop_duplicates", None) in kinds
    assert ("standardize_text", "Region") in kinds
    assert ("fill_missing", "Sales") in kinds
    assert ("fill_missing", "Region") in kinds
    assert ("to_numeric", "Amount") in kinds


def test_nothing_changes_without_approval():
    df = _df()
    original = df.copy()
    recommend_operations(df)
    for op in recommend_operations(df):
        preview_operation(df, op)
    pd.testing.assert_frame_equal(df, original)


def test_standardize_text_maps_to_most_common_spelling():
    df = _df()
    out, log = apply_operations(df, [CleaningOperation("standardize_text", "Region", "", "", 1)])
    assert set(out["Region"].dropna()) == {"West", "East"}
    assert "Standardised" in log[0]


def test_fill_missing_strategies():
    df = _df()
    med, _ = apply_operations(df, [CleaningOperation("fill_missing", "Sales", "", "", 1, strategy="median")])
    assert med["Sales"].isna().sum() == 0 and med.loc[2, "Sales"] == df["Sales"].median()
    dropped, _ = apply_operations(df, [CleaningOperation("fill_missing", "Sales", "", "", 1, strategy="drop rows")])
    assert len(dropped) == len(df) - 1
    unk, _ = apply_operations(df, [CleaningOperation("fill_missing", "Region", "", "", 1, strategy="'Unknown'")])
    assert (unk["Region"] == "Unknown").sum() == 1


def test_to_numeric_converts_invalid_to_missing():
    out, log = apply_operations(_df(), [CleaningOperation("to_numeric", "Amount", "", "", 1)])
    assert pd.api.types.is_numeric_dtype(out["Amount"])
    assert out["Amount"].isna().sum() == 1
    assert "1 invalid" in log[0]


def test_drop_duplicates_and_cap_outliers():
    df = pd.DataFrame({"v": [1.0] * 20 + [1000.0], "k": list(range(20)) + [20]})
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    out, _ = apply_operations(df, [CleaningOperation("drop_duplicates", None, "", "", 1),
                                   CleaningOperation("cap_outliers", "v", "", "", 1)])
    assert len(out) == 21
    assert out["v"].max() < 1000


def test_operations_skip_missing_columns():
    out, log = apply_operations(_df(), [CleaningOperation("drop_column", "Sales", "", "", 1),
                                        CleaningOperation("fill_missing", "Sales", "", "", 1, strategy="median")])
    assert "Sales" not in out.columns
    assert any("Skipped" in line for line in log)
