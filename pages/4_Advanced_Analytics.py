"""Page 4 - Advanced analytics & machine learning."""
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import analytics, state, ui
from modules import visualization as viz
from modules.analytics import GRAIN_LABELS, format_value
from modules.anomaly_detection import detect_anomalies, time_series_anomalies
from modules.data_loader import is_datetime
from modules.data_profiler import dimension_columns, iqr_bounds, measure_columns, outlier_summary
from modules.forecasting import MIN_PERIODS, run_forecast, suitability

ui.page_header("Advanced Analytics", "Forecasting, anomaly detection, trends, outliers and performance comparisons.",
               "Machine learning", "brain", ui.dataset_chip())
ui.require_data("Advanced Analytics")

df = state.get_df()
roles = state.get_roles()
cur = ui.currency()
measures = measure_columns(df)
date_col = roles.get("date") if roles.get("date") in df.columns and is_datetime(df[roles["date"]]) else None
default_metric = analytics.pick_metric(df, roles)


def cached(name: str, params: tuple, fn: Callable[[], Any]) -> Any:
    """Per-session memo keyed by data version, so models only re-run when inputs change."""
    store = st.session_state.setdefault("_calc_cache", {})
    key = (name, st.session_state["data_version"], params)
    if key not in store:
        if len(store) > 30:
            store.clear()
        store[key] = fn()
    return store[key]


def fmt_for(metric: str | None) -> tuple[str, str]:
    is_rev = metric is not None and metric == roles.get("revenue")
    return ("currency" if is_rev else "number"), (cur if is_rev else "")


def stat_cards(items: list[tuple[str, str, str | None]]) -> None:
    cards = "".join(f'<div class="di-kpi"><div class="di-kpi-label">{label}</div><div class="di-kpi-value" '
                    f'style="font-size:1.3rem">{value}</div>{f"<div class=di-kpi-delta>{sub}</div>" if sub else ""}</div>'
                    for label, value, sub in items)
    st.html(f'<div class="di-kpi-grid" style="--cols:{len(items)}">{cards}</div>')


if not measures:
    st.warning("This dataset has no numeric measure columns, so the machine-learning features are unavailable. "
               "Convert numeric text columns on the Data Upload & Cleaning page.")
    st.stop()

tabs = st.tabs(["Forecasting", "Anomaly detection", "Trend analysis", "Outliers", "Performance comparison"])

# =========================================================================== forecasting
with tabs[0]:
    reason = suitability(df, date_col, default_metric)
    if reason:
        st.info(f"Forecasting is not available: {reason}", icon=":material/info:")
    else:
        with ui.card("fc_controls"):
            c = st.columns(4)
            metric = c[0].selectbox("Metric to forecast", measures, index=measures.index(default_metric), key="fc_metric")
            agg = c[1].selectbox("Aggregation", ["sum", "mean"], format_func=str.title, key="fc_agg")
            span = (df[date_col].max() - df[date_col].min()).days
            grains = ["M", "W", "D", "Q"]
            grain = c[2].selectbox("Frequency", grains, index=0 if span >= 450 else 1 if span >= 200 else 2,
                                   format_func=lambda g: f"{GRAIN_LABELS[g]} (min {MIN_PERIODS[g]} periods)", key="fc_grain")
            horizon = c[3].slider("Periods to forecast", 1, 24 if grain != "D" else 90, 6 if grain != "D" else 30, key="fc_h")
        with st.spinner("Training and evaluating forecasting models..."):
            res = cached("forecast", (metric, agg, grain, horizon),
                         lambda: run_forecast(df, date_col, metric, grain, horizon, agg))
        fmt, prefix = fmt_for(metric)
        if not res.ok:
            st.warning(res.message, icon=":material/warning:")
            for n in res.notes:
                st.caption(n)
        else:
            m = res.metrics
            stat_cards([
                ("Selected model", res.model_name, "Lowest holdout error"),
                ("MAE (holdout)", format_value(m["MAE"], fmt, cur), f"{m['Holdout periods']} held-out periods"),
                ("RMSE (holdout)", format_value(m["RMSE"], fmt, cur), None),
                ("MAPE (holdout)", f"{m['MAPE']:.1f}%" if m["MAPE"] is not None else "n/a", "Mean absolute % error"),
                ("vs. naive baseline", f"{m['Improvement vs baseline %']:+.1f}%" if m["Improvement vs baseline %"] is not None
                 else "n/a", f"Baseline MAE {format_value(m['Baseline MAE'], fmt, cur)}"),
            ])
            with ui.card("fc_chart"):
                ui.card_title(f"{GRAIN_LABELS[grain]} {metric} forecast",
                              "Actual history, model fit, forecast and 95% prediction interval. The shaded band marks the holdout used for evaluation.")
                ui.plot(viz.forecast_chart(res, prefix), key="fc_fig")
                for n in res.notes:
                    st.caption(f"ℹ️ {n}")
            c1, c2 = st.columns(2)
            with c1, ui.card("fc_table"):
                ui.card_title("Forecast values")
                tbl = res.forecast.copy()
                tbl["period"] = tbl["period"].dt.date
                st.dataframe(tbl.rename(columns={"period": "Period", "forecast": "Forecast", "lower": "Lower 95%",
                                                 "upper": "Upper 95%"}).round(2), hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="localized")
                                            for c in ("Forecast", "Lower 95%", "Upper 95%")})
                st.download_button("Download forecast CSV", tbl.to_csv(index=False).encode(), "forecast.csv", "text/csv",
                                   icon=":material/download:")
            with c2, ui.card("fc_holdout"):
                ui.card_title("Holdout evaluation", f"R² on holdout: {m['R2']:.2f}" if m.get("R2") is not None else None)
                ht = res.test.copy()
                ht["period"] = ht["period"].dt.date
                ht["error"] = ht["predicted"] - ht["actual"]
                st.dataframe(ht.rename(columns={"period": "Period", "actual": "Actual", "predicted": "Predicted",
                                                "error": "Error"}).round(2), hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="localized")
                                            for c in ("Actual", "Predicted", "Error")})
                st.caption("Models were trained on earlier periods only and scored on these unseen periods. "
                           "A positive 'vs. naive baseline' means the model beats repeating last season's values.")

# =========================================================================== anomalies
with tabs[1]:
    with ui.card("an_controls"):
        c = st.columns([2, 1])
        feats = c[0].multiselect("Features for Isolation Forest", measures, default=measures[:4], key="an_feats")
        contamination = c[1].slider("Expected share of anomalies", 0.005, 0.15, 0.02, 0.005, format="%.3f", key="an_cont",
                                    help="Isolation Forest 'contamination' - the fraction of rows to flag.")
    if feats:
        with st.spinner("Fitting Isolation Forest..."):
            res = cached("anomaly", (tuple(feats), contamination), lambda: detect_anomalies(df, feats, contamination))
        if not res.ok:
            st.warning(res.message)
        else:
            s = res.stats
            stat_cards([
                ("Rows scored", f"{s['rows_scored']:,}", None),
                ("Anomalies flagged", f"{res.n_anomalies:,}", f"{s['anomaly_pct']:.2f}% of rows"),
                ("Mean score · anomalies", f"{s['mean_score_anomalies']:.3f}" if s["mean_score_anomalies"] else "—", "Higher = more unusual"),
                ("Mean score · normal", f"{s['mean_score_normal']:.3f}", "Isolation Forest path-length score"),
            ])
            c1, c2 = st.columns([1.6, 1])
            with c1, ui.card("an_scatter"):
                ui.card_title("Anomalies in feature space", "Red diamonds are flagged records")
                a1, a2 = st.columns(2)
                x = a1.selectbox("X axis", feats, index=0, key="an_x")
                y = a2.selectbox("Y axis", feats, index=min(1, len(feats) - 1), key="an_y")
                hover = [c for c in (roles.get("order_id"), roles.get("product"), roles.get("category"), roles.get("region")) if c]
                ui.plot(viz.anomaly_scatter(res.data, x, y, hover), key="an_fig")
            with c2, ui.card("an_drivers"):
                ui.card_title("What makes them unusual", "Median of each feature: anomalies vs normal rows")
                d = res.drivers.rename(columns={"feature": "Feature", "anomaly_median": "Anomalies (median)",
                                                "normal_median": "Normal (median)", "separation": "Separation"})
                st.dataframe(d.round(2), hide_index=True, width="stretch")
                st.caption("Isolation Forest is unsupervised: there are no true labels, so accuracy cannot be measured. "
                           "Review flagged records before acting on them.")
            with ui.card("an_table"):
                ui.card_title("Most unusual records", "Top 50 by anomaly score")
                top = res.data[res.data["is_anomaly"]].sort_values("anomaly_score", ascending=False)
                st.dataframe(top.drop(columns=["is_anomaly"]).head(50), hide_index=True, width="stretch")
                st.download_button("Download all anomalies (CSV)", top.to_csv(index=False).encode(), "anomalies.csv",
                                   "text/csv", icon=":material/download:")
    else:
        st.info("Select at least one numeric feature.")

    if date_col:
        with ui.card("an_ts"):
            ui.card_title("Unusual periods", "Spikes and drops relative to a rolling baseline")
            c = st.columns(3)
            ts_metric = c[0].selectbox("Metric", measures, index=measures.index(default_metric), key="ants_metric")
            ts_grain = c[1].selectbox("Frequency", ["D", "W", "M"], format_func=GRAIN_LABELS.get, key="ants_grain")
            ts_cont = c[2].slider("Share of periods to flag", 0.01, 0.15, 0.03, 0.01, key="ants_cont")
            tsr = cached("ts_anomaly", (ts_metric, ts_grain, ts_cont),
                         lambda: time_series_anomalies(df, date_col, ts_metric, ts_grain, ts_cont))
            if tsr.ok:
                _, prefix = fmt_for(ts_metric)
                ui.plot(viz.ts_anomaly_chart(tsr.data, prefix), key="ants_fig")
                flagged = tsr.data[tsr.data["is_anomaly"]][["period", "value", "baseline", "direction", "anomaly_score"]]
                flagged["period"] = flagged["period"].dt.date
                st.dataframe(flagged.round(2), hide_index=True, width="stretch")
            else:
                st.info(tsr.message)

# =========================================================================== trend analysis
with tabs[2]:
    if not date_col:
        st.info("Trend analysis needs a date column. Map one under Data Upload & Cleaning → Column mapping.",
                icon=":material/info:")
    else:
        with ui.card("tr_controls"):
            c = st.columns(3)
            t_metric = c[0].selectbox("Metric", measures, index=measures.index(default_metric), key="tr_metric")
            t_grain = c[1].selectbox("Frequency", ["M", "W", "Q", "D", "Y"], format_func=GRAIN_LABELS.get, key="tr_grain")
            t_agg = c[2].selectbox("Aggregation", ["sum", "mean"], format_func=str.title, key="tr_agg")
        ts = analytics.time_series(df, date_col, t_metric, t_grain, t_agg)
        tr = analytics.trend_analysis(ts, t_grain)
        fmt, prefix = fmt_for(t_metric)
        if tr is None:
            st.warning("At least 3 periods are needed for trend analysis. Try a finer frequency.")
        else:
            fp = (lambda p: p.strftime("%b %Y")) if t_grain in ("M", "Q", "Y") else (lambda p: p.strftime("%d %b %Y"))
            stat_cards([
                ("Direction", tr["direction"].title(), f"R² of linear fit: {tr['r2']:.2f}"),
                (f"Last {tr['window']} vs first {tr['window']} periods",
                 f"{tr['growth_pct']:+.1f}%" if tr["growth_pct"] is not None else "n/a", "Average-to-average change"),
                ("Trend per period", format_value(tr["slope"], fmt, cur), f"{tr['slope_pct_of_mean']:+.2f}% of the mean"),
                ("Best period", fp(tr["best_period"]), format_value(tr["best_value"], fmt, cur)),
                ("Weakest period", fp(tr["worst_period"]), format_value(tr["worst_value"], fmt, cur)),
            ])
            with ui.card("tr_chart"):
                ui.card_title(f"{GRAIN_LABELS[t_grain]} {t_metric} with rolling average and linear trend")
                ui.plot(viz.trend_chart(ts, tr["fitted"], prefix, rolling=3), key="tr_fig")
            season = analytics.seasonality_profile(df, date_col, t_metric)
            c1, c2 = st.columns(2)
            with c1, ui.card("tr_growth"):
                ui.card_title("Period-over-period change", "Percentage change versus the previous period")
                ui.plot(viz.growth_bars(ts["period"], tr["pop_growth"]), key="tr_growth_fig")
            with c2, ui.card("tr_season"):
                if "month" in season:
                    ui.card_title("Seasonality: average by month", "Average monthly total across all years")
                    ui.plot(viz.simple_bars(season["month"]["label"].tolist(), season["month"]["value"].tolist(), prefix),
                            key="tr_month")
                elif "weekday" in season:
                    ui.card_title("Average by day of week")
                    ui.plot(viz.simple_bars(season["weekday"]["label"].tolist(), season["weekday"]["value"].tolist(), prefix),
                            key="tr_dow")
                else:
                    ui.card_title("Seasonality")
                    st.info("Not enough history to estimate seasonality (needs 12+ months or 4+ weeks of daily data).")
            if "weekday" in season and "month" in season:
                with ui.card("tr_dow_card"):
                    ui.card_title("Average by day of week", "Average daily total")
                    ui.plot(viz.simple_bars(season["weekday"]["label"].tolist(), season["weekday"]["value"].tolist(), prefix),
                            key="tr_dow2")

# =========================================================================== outliers
with tabs[3]:
    with ui.card("out_controls"):
        c = st.columns(3)
        method = c[0].segmented_control("Method", ["iqr", "zscore"], default="iqr",
                                        format_func=lambda m: "IQR rule" if m == "iqr" else "Z-score", key="out_method") or "iqr"
        k = c[1].slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1, key="out_k", disabled=method != "iqr")
        z = c[2].slider("Z-score threshold", 2.0, 5.0, 3.0, 0.1, key="out_z", disabled=method != "zscore")
    summary = outlier_summary(df, method, k, z)
    with ui.card("out_table"):
        ui.card_title("Outliers per numeric column")
        st.dataframe(summary, hide_index=True, width="stretch",
                     column_config={"Outlier %": st.column_config.ProgressColumn("Outlier %", min_value=0, max_value=100,
                                                                                 format="%.2f%%")})
    c1, c2 = st.columns(2)
    o_col = c1.selectbox("Column", measures, index=measures.index(default_metric), key="out_col")
    group_opts = [None] + [c for c in (roles.get("category"), roles.get("region"), roles.get("segment")) if c]
    o_group = c2.selectbox("Compare by", group_opts, format_func=lambda g: g or "— none —", key="out_group")
    s = df[o_col]
    lo, hi = iqr_bounds(s, k) if method == "iqr" else (s.mean() - z * s.std(), s.mean() + z * s.std())
    c1, c2 = st.columns(2)
    with c1, ui.card("out_hist"):
        ui.card_title(f"Distribution of {o_col}", "Dashed lines mark the outlier bounds")
        ui.plot(viz.distribution_chart(s, lo, hi), key="out_hist_fig")
    with c2, ui.card("out_box"):
        ui.card_title(f"{o_col} box plot" + (f" by {o_group}" if o_group else ""))
        ui.plot(viz.box_chart(df, o_col, o_group), key="out_box_fig")

# =========================================================================== comparison
with tabs[4]:
    dims = [c for c in (roles.get("category"), roles.get("region"), roles.get("segment"), roles.get("subcategory")) if c]
    dims += [c for c in dimension_columns(df) if c not in dims]
    if not dims:
        st.info("No categorical columns with a manageable number of groups were found for comparison.")
    else:
        with ui.card("cmp_controls"):
            c = st.columns(3)
            dim = c[0].selectbox("Compare by", dims, key="cmp_dim")
            c_metric = c[1].selectbox("Metric", measures, index=measures.index(default_metric), key="cmp_metric")
            dim2 = c[2].selectbox("Cross with (heatmap)", [None] + [d for d in dims if d != dim],
                                  format_func=lambda d: d or "— none —", key="cmp_dim2")
        profit = roles.get("profit") if roles.get("profit") != c_metric else None
        g = analytics.group_summary(df, dim, c_metric, profit)
        fmt, prefix = fmt_for(c_metric)
        top, bottom = g.iloc[0], g.iloc[-1]
        cards = [("Groups", f"{len(g):,}", None),
                 ("Top performer", str(top["group"]), f"{format_value(top['value'], fmt, cur)} · {top['share_pct']:.1f}% share"),
                 ("Lowest performer", str(bottom["group"]), f"{format_value(bottom['value'], fmt, cur)} · {bottom['share_pct']:.1f}% share")]
        if len(g) > 1 and bottom["value"]:
            cards.append(("Top vs lowest", f"{top['value'] / bottom['value']:.1f}×", "Ratio of totals"))
        stat_cards(cards)
        c1, c2 = st.columns([1.4, 1])
        with c1, ui.card("cmp_bar"):
            ui.card_title(f"{c_metric} by {dim}")
            ui.plot(viz.bar_chart(g, c_metric, prefix, horizontal=len(g) > 6, height=360, max_bars=20), key="cmp_bar_fig")
        with c2, ui.card("cmp_donut"):
            ui.card_title("Share of total")
            ui.plot(viz.donut_chart(g, prefix, height=360), key="cmp_donut_fig")
        with ui.card("cmp_table"):
            ui.card_title("Comparison table")
            tbl = g.rename(columns={"group": dim, "value": f"Total {c_metric}", "records": "Records",
                                    "average": f"Avg {c_metric}", "profit": f"Total {profit}" if profit else "profit",
                                    "margin_pct": "Margin %", "share_pct": "Share %"})
            st.dataframe(tbl.round(2), hide_index=True, width="stretch")
        if dim2:
            with ui.card("cmp_heat"):
                ui.card_title(f"{c_metric}: {dim} × {dim2}")
                pivot = analytics.cross_tab(df, dim, dim2, c_metric)
                if pivot.shape[0] > 25 or pivot.shape[1] > 25:
                    st.info("Too many combinations for a readable heatmap - showing the top 25 of each.")
                    pivot = pivot.loc[pivot.sum(axis=1).nlargest(25).index, pivot.sum().nlargest(25).index]
                ui.plot(viz.heatmap(pivot, prefix, height=max(300, 34 * len(pivot) + 80)), key="cmp_heat_fig")
        if date_col:
            with ui.card("cmp_time"):
                ui.card_title(f"{c_metric} over time by {dim}", "Top groups (up to 8); others omitted")
                grain = analytics.auto_grain(df[date_col])
                top_groups = sorted(g["group"].head(8).tolist())  # colour follows the group name, not its rank
                sub = df[df[dim].astype(str).isin(top_groups)]
                frames = {grp: analytics.time_series(sub[sub[dim].astype(str) == grp], date_col, c_metric, grain)
                          .set_index("period")["value"] for grp in top_groups}
                wide = pd.DataFrame(frames).fillna(0).reset_index().rename(columns={"index": "period"})
                fig = viz.grouped_bars(wide, "period", top_groups, prefix=prefix) if len(wide) <= 12 else None
                if fig is None:
                    fig = go.Figure()
                    for i, grp in enumerate(top_groups):
                        fig.add_trace(go.Scatter(x=wide["period"], y=wide[grp], name=grp, mode="lines",
                                                 line=dict(color=viz.CATEGORICAL[i], width=2),
                                                 hovertemplate=f"{grp}: {prefix}%{{y:,.2f}}<extra></extra>"))
                    fig.update_layout(height=380, hovermode="x unified", yaxis=dict(tickprefix=prefix))
                ui.plot(fig, key="cmp_time_fig")
