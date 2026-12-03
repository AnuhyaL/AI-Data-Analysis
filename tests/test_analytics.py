import pandas as pd
import pytest

from modules import analytics
from modules.anomaly_detection import detect_anomalies
from modules.data_profiler import detect_column_roles
from modules.forecasting import run_forecast
from modules.query_engine import QueryEngine
from modules.report_generator import collect_report_data, render_pdf
from modules.data_profiler import profile_dataset


def test_kpis_match_pandas(sales_df):
    roles = detect_column_roles(sales_df)
    kpis = {k.key: k for k in analytics.compute_kpis(sales_df, roles)}
    assert kpis["metric"].value == pytest.approx(sales_df["Sales"].sum())
    assert kpis["profit"].value == pytest.approx(sales_df["Profit"].sum())
    assert kpis["orders"].value == sales_df["Order ID"].nunique()
    assert kpis["aov"].value == pytest.approx(sales_df["Sales"].sum() / sales_df["Order ID"].nunique())


def test_kpis_without_sales_columns():
    df = pd.DataFrame({"score": [1.0, 2.0, 3.0], "team": ["a", "b", "a"]})
    kpis = analytics.compute_kpis(df, detect_column_roles(df), metric="score")
    labels = [k.label for k in kpis]
    assert "Total Profit" not in labels and "Total Records" in labels


def test_filters(sales_df):
    out = analytics.apply_filters(sales_df, "Order Date", ("2023-01-01", "2023-01-31"), {"Region": ["West"]})
    assert out["Order Date"].max() <= pd.Timestamp("2023-01-31 23:59")
    assert set(out["Region"]) <= {"West"}


def test_time_series_fills_gaps():
    df = pd.DataFrame({"d": pd.to_datetime(["2024-01-05", "2024-03-10"]), "v": [5.0, 7.0]})
    ts = analytics.time_series(df, "d", "v", "M")
    assert ts["value"].tolist() == [5.0, 0.0, 7.0]


def test_group_summary_shares_sum_to_100(sales_df):
    g = analytics.group_summary(sales_df, "Region", "Sales", "Profit")
    assert g["share_pct"].sum() == pytest.approx(100)
    assert g["value"].is_monotonic_decreasing


def test_trend_detects_growth():
    ts = pd.DataFrame({"period": pd.date_range("2024-01-01", periods=12, freq="MS"), "value": [100 + 10 * i for i in range(12)]})
    tr = analytics.trend_analysis(ts, "M")
    assert tr["direction"] == "upward" and tr["r2"] == pytest.approx(1.0)


def test_forecast_requires_history(sales_df):
    short = sales_df.head(40)
    res = run_forecast(short, "Order Date", "Sales", "M", 3)
    assert not res.ok and "at least" in res.message


def test_forecast_runs_with_metrics(sales_df):
    res = run_forecast(sales_df, "Order Date", "Sales", "W", 4)
    assert res.ok and len(res.forecast) == 4
    assert {"MAE", "RMSE", "Baseline MAE"} <= set(res.metrics)
    assert (res.forecast["upper"] >= res.forecast["lower"]).all()


def test_isolation_forest_flags_injected_outliers(sales_df):
    df = sales_df.copy()
    df.loc[[5, 50], "Sales"] = 1e6
    res = detect_anomalies(df, ["Sales", "Profit", "Quantity"], contamination=0.01)
    assert res.ok and res.data.loc[[5, 50], "is_anomaly"].all()


def test_query_engine_matches_pandas(sales_df):
    roles = detect_column_roles(sales_df)
    eng = QueryEngine(sales_df, roles)
    r = eng.run({"operation": "aggregate", "metric": "Sales", "agg": "sum", "group_by": ["Region"]})
    expected = sales_df.groupby("Region")["Sales"].sum()
    got = r.data.set_index("Region")["Total Sales"]
    assert got.to_dict() == pytest.approx(expected.to_dict())
    r = eng.run({"operation": "aggregate", "metric": "sales", "agg": "mean",
                 "filters": [{"column": "region", "op": "=", "value": "west"}]})
    assert r.summary["value"] == pytest.approx(sales_df.loc[sales_df.Region == "West", "Sales"].mean(), rel=1e-4)


@pytest.mark.parametrize("spec", [
    {"operation": "aggregate", "metric": 'Sales"; DROP TABLE dataset; --', "agg": "sum"},
    {"operation": "aggregate", "metric": "Sales", "agg": "sum); DELETE FROM dataset; --"},
    {"operation": "aggregate", "metric": "Sales", "agg": "sum", "time_grain": "month'); --"},
    {"operation": "aggregate", "metric": "Sales", "agg": "sum", "filters": [{"column": "Region", "op": "OR 1=1 --", "value": 1}]},
    {"operation": "python", "code": "__import__('os').system('dir')"},
    {"operation": "aggregate", "metric": "Region", "agg": "sum"},
])
def test_query_engine_rejects_unsafe_specs(sales_df, spec):
    eng = QueryEngine(sales_df, detect_column_roles(sales_df))
    r = eng.run(spec)
    assert r.error is not None and r.sql is None
    assert len(eng.con.execute("SELECT COUNT(*) FROM dataset").fetchone()) == 1


def test_injection_in_filter_value_is_bound_as_data(sales_df):
    eng = QueryEngine(sales_df, detect_column_roles(sales_df))
    r = eng.run({"operation": "aggregate", "metric": "Sales", "agg": "sum",
                 "filters": [{"column": "Region", "op": "=", "value": "x' OR '1'='1"}]})
    assert r.error is None and r.summary["rows_matched"] == 0 and r.warnings


def test_pdf_report_is_generated(sales_df):
    roles = detect_column_roles(sales_df)
    data = collect_report_data(sales_df, "test.csv", roles, profile_dataset(sales_df, roles))
    pdf = render_pdf(data, recommendations_note="No key")
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
