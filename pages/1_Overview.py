"""Page 1 - Overview dashboard."""
import pandas as pd
import streamlit as st

from modules import analytics, state, ui
from modules import visualization as viz
from modules.data_loader import is_datetime
from modules.data_profiler import ROLE_LABELS, dimension_columns, measure_columns

# --------------------------------------------------------------------------- landing (no data)
if not state.has_data():
    st.html(f"""<div class="di-landing">
      <div class="di-pill">{ui.icon('spark', 14, 'white')} AI-powered analytics platform</div>
      <h1>Turn Raw Data Into<br>Intelligent Decisions.</h1>
      <p>Upload a CSV or Excel file and DataInsight AI profiles it, cleans it, builds interactive dashboards,
      answers questions in plain English and writes a PDF business report.</p></div>""")
    features = [
        ("upload", "Upload & clean", "CSV/Excel profiling, missing values, duplicates, outliers - approve every fix."),
        ("metric", "Live dashboards", "KPIs and interactive charts that adapt to the columns in your data."),
        ("chat", "Ask your data", "A Groq-powered analyst that answers from calculated results - never guesses."),
        ("brain", "Machine learning", "Forecasting, Isolation Forest anomaly detection and trend analysis."),
        ("report", "PDF reports", "One-click business report with KPIs, charts, insights and recommendations."),
    ]
    st.html('<div class="di-feature-grid">' + "".join(
        f'<div class="di-feature"><div class="di-feature-icon">{ui.icon(i, 18)}</div><h4>{t}</h4><p>{d}</p></div>'
        for i, t, d in features) + "</div>")
    c1, c2, _ = st.columns([1, 1, 2.2])
    with c1:
        if st.button("Explore sample dataset", type="primary", icon=":material/rocket_launch:", width="stretch"):
            ui.load_sample_dataset()
            st.rerun()
    with c2:
        st.page_link("pages/2_Data_Cleaning.py", label="Upload your own data", icon=":material/upload_file:")
    st.stop()

# --------------------------------------------------------------------------- dashboard
df = state.get_df()
roles = state.get_roles()
cur = ui.currency()
ui.page_header("Overview Dashboard", "Key metrics and performance across your dataset.", "Dashboard",
               "metric", ui.dataset_chip())

measures = measure_columns(df)
if not measures and not roles.get("date"):
    st.warning("This dataset has no numeric measures or dates, so only record counts can be shown. "
               "Check column types on the Data Upload & Cleaning page.")

date_col = roles.get("date")
dims = [roles[r] for r in ("category", "region", "segment") if roles.get(r)]
if not dims:
    dims = dimension_columns(df, max_unique=30)[:3]

with ui.card("filters"):
    n_filters = 1 + (1 if date_col else 0) + len(dims)
    cols = st.columns([1.25] * (1 if date_col else 0) + [1] * len(dims) + [1])
    i = 0
    date_range = None
    if date_col:
        dmin, dmax = df[date_col].min(), df[date_col].max()
        if pd.notna(dmin):
            picked = cols[0].date_input("Date range", value=(dmin.date(), dmax.date()), min_value=dmin.date(),
                                        max_value=dmax.date(), key=f"ov_dates_{st.session_state['data_version']}")
            date_range = picked if isinstance(picked, (tuple, list)) and len(picked) == 2 else None
        i = 1
    selections = {}
    for col in dims:
        options = sorted(df[col].dropna().astype(str).unique().tolist())
        selections[col] = cols[i].multiselect(col, options, placeholder="All", key=f"ov_f_{col}")
        i += 1
    default_metric = analytics.pick_metric(df, roles)
    metric_options = measures or [None]
    metric = cols[i].selectbox("Primary metric", metric_options,
                               index=metric_options.index(default_metric) if default_metric in metric_options else 0,
                               format_func=lambda m: m or "Record count", key="ov_metric")

str_df = df.copy()
for col in selections:
    str_df[col] = str_df[col].astype(str).where(df[col].notna())
fdf = analytics.apply_filters(str_df, date_col, date_range, selections)
fdf = df.loc[fdf.index]
if fdf.empty:
    st.warning("No rows match the selected filters. Widen the date range or clear some filters.")
    st.stop()

is_rev = metric is not None and metric == roles.get("revenue")
prefix = cur if is_rev else ""
metric_label = "Revenue" if is_rev else (metric or "Records")

ui.kpi_cards(analytics.compute_kpis(fdf, roles, metric), cur)

# Row 1: trend + share by category ---------------------------------------------------------
share_dim = roles.get("category") or (dims[0] if dims else None)
left, right = st.columns([1.75, 1])
with left, ui.card("trend"):
    if date_col and is_datetime(df[date_col]):
        h1, h2 = st.columns([1.6, 1.4])
        with h1:
            ui.card_title(f"{metric_label} over time", f"Aggregated by {date_col}")
        with h2:
            grain = st.segmented_control("Granularity", ["Auto", "D", "W", "M", "Q"], default="Auto",
                                         format_func=lambda g: {"Auto": "Auto", "D": "Day", "W": "Week", "M": "Month",
                                                                "Q": "Quarter"}[g],
                                         key="ov_grain", label_visibility="collapsed") or "Auto"
        g = analytics.auto_grain(fdf[date_col]) if grain == "Auto" else grain
        ts = analytics.time_series(fdf, date_col, metric, g, "sum" if metric else "count")
        ui.plot(viz.line_chart(ts, metric_label, prefix, height=330), key="ov_trend")
    else:
        ui.card_title(f"Distribution of {metric_label}", "No date column detected - showing the value distribution")
        if metric:
            ui.plot(viz.distribution_chart(fdf[metric], height=330), key="ov_dist")
        else:
            st.info("Add a numeric or date column to see a chart here.")
with right, ui.card("share"):
    if share_dim:
        ui.card_title(f"{metric_label} by {share_dim}", "Share of total")
        ui.plot(viz.donut_chart(analytics.group_summary(fdf, share_dim, metric), prefix, height=330), key="ov_donut")
    else:
        ui.card_title("Share by group")
        st.info("No categorical column with a manageable number of groups was found.")

# Row 2: region + top products -------------------------------------------------------------
region_dim = roles.get("region") or (dims[1] if len(dims) > 1 else None)
product_dim = roles.get("product") or roles.get("subcategory") or roles.get("customer")
c1, c2 = st.columns(2)
with c1, ui.card("region"):
    if region_dim:
        ui.card_title(f"{metric_label} by {region_dim}", "Ranked, highest first")
        summary = analytics.group_summary(fdf, region_dim, metric)
        ui.plot(viz.bar_chart(summary, metric_label, prefix, horizontal=len(summary) > 6, height=320, max_bars=12),
                key="ov_region")
    else:
        ui.card_title("Breakdown")
        st.info("No region-like column detected. You can map one under Data Upload & Cleaning → Column mapping.")
with c2, ui.card("products"):
    if product_dim:
        ui.card_title(f"Top 10 {product_dim}", f"By {metric_label.lower()}")
        ui.plot(viz.bar_chart(analytics.group_summary(fdf, product_dim, metric, top_n=10), metric_label, prefix,
                              height=320), key="ov_products")
    elif len(dims) > 2:
        ui.card_title(f"{metric_label} by {dims[2]}")
        ui.plot(viz.bar_chart(analytics.group_summary(fdf, dims[2], metric, top_n=10), metric_label, prefix,
                              height=320), key="ov_dim3")
    else:
        ui.card_title("Top items")
        st.info("No product or item column detected.")

# Row 3: insights + profit view -------------------------------------------------------------
c1, c2 = st.columns([1.1, 1])
with c1, ui.card("insights"):
    ui.card_title("Key insights", "Computed directly from the filtered data")
    ui.insights_list(analytics.generate_insights(fdf, roles, metric, cur)[:7])
with c2, ui.card("profit"):
    profit = roles.get("profit")
    sub = roles.get("subcategory") or roles.get("category")
    cat, reg = roles.get("category"), roles.get("region")
    if profit and sub and profit != metric:
        ui.card_title(f"{profit} by {sub}", "Negative bars are loss-making groups")
        s = analytics.group_summary(fdf, sub, profit).sort_values("value", ascending=False)
        colors = ["#4F46E5" if v >= 0 else "#E34948" for v in s["value"]]
        fig = viz.bar_chart(s, profit, cur, horizontal=True, height=340, max_bars=15)
        fig.update_traces(marker_color=colors[:15][::-1])
        ui.plot(fig, key="ov_profit")
    elif cat and reg:
        ui.card_title(f"{metric_label}: {cat} × {reg}")
        ui.plot(viz.heatmap(analytics.cross_tab(fdf, cat, reg, metric), prefix, height=340), key="ov_heat")
    else:
        ui.card_title("Column roles detected")
        mapped = {ROLE_LABELS[k]: v for k, v in roles.items() if v}
        st.dataframe(pd.DataFrame(mapped.items(), columns=["Role", "Column"]), hide_index=True, width="stretch")

st.caption(f"Showing {len(fdf):,} of {len(df):,} rows. KPI changes compare the latest complete month with the month before it.")
