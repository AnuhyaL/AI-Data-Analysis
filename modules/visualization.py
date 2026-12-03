"""Plotly chart builders sharing one DataInsight AI design system."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from modules.analytics import fold_other, format_value
from modules.config import ANOMALY, CATEGORICAL, MUTED, PRIMARY, SEQUENTIAL, TEXT

FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"
GRID = "#EEEDF7"
AXIS = "#D9D6EC"
DIVERGING = [[0.0, "#E34948"], [0.5, "#F0EFEC"], [1.0, PRIMARY]]   # red <-> grey midpoint <-> indigo


def register_theme() -> None:
    template = go.layout.Template()
    template.layout = go.Layout(
        font=dict(family=FONT, size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CATEGORICAL,
        margin=dict(l=8, r=8, t=24, b=8),
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, size=12, color=TEXT)),
        xaxis=dict(showgrid=False, linecolor=AXIS, ticks="", tickfont=dict(color=MUTED), title=dict(font=dict(color=MUTED))),
        yaxis=dict(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(color=MUTED),
                   title=dict(font=dict(color=MUTED))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=TEXT),
                    bgcolor="rgba(0,0,0,0)"),
        barcornerradius=4,
        bargap=0.28,
    )
    pio.templates["datainsight"] = template
    pio.templates.default = "plotly_white+datainsight"


register_theme()


def _hover_fmt(prefix: str = "", decimals: int = 2) -> str:
    return f"{prefix}%{{y:,.{decimals}f}}"


def empty_figure(message: str, height: int = 260) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=MUTED, size=13), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_layout(height=height, xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def line_chart(ts: pd.DataFrame, y_label: str = "Value", prefix: str = "", height: int = 320,
               area: bool = True, title: str | None = None) -> go.Figure:
    if ts.empty:
        return empty_figure("No data for the selected filters", height)
    fig = go.Figure(go.Scatter(
        x=ts["period"], y=ts["value"], mode="lines+markers" if len(ts) <= 40 else "lines", name=y_label,
        line=dict(color=PRIMARY, width=2, shape="spline", smoothing=0.6),
        marker=dict(size=8, color=PRIMARY, line=dict(color="white", width=2)),
        fill="tozeroy" if area else None, fillcolor="rgba(79,70,229,0.08)",
        hovertemplate=f"%{{x|%d %b %Y}}<br><b>{prefix}%{{y:,.2f}}</b><extra></extra>",
    ))
    fig.update_layout(height=height, hovermode="x", showlegend=False, title=title,
                      yaxis=dict(tickprefix=prefix, title=None), xaxis=dict(title=None))
    return fig


def bar_chart(summary: pd.DataFrame, value_label: str = "Value", prefix: str = "", horizontal: bool = True,
              height: int = 320, color: str = PRIMARY, title: str | None = None, max_bars: int = 15) -> go.Figure:
    """Single-series ranked bar chart (one colour - identity is carried by the axis labels)."""
    if summary.empty:
        return empty_figure("No data for the selected filters", height)
    data = summary.head(max_bars)
    share = data["share_pct"] if "share_pct" in data else pd.Series([np.nan] * len(data))
    custom = np.column_stack([share.fillna(0)])
    fmt = "currency" if prefix else "number"
    labels = [format_value(float(v), fmt, prefix) for v in data["value"]]
    # Negative bars carry their label inside so it never collides with the category axis
    positions = ["outside" if v >= 0 else "inside" for v in data["value"]]
    if horizontal:
        data = data.iloc[::-1]
        custom = custom[::-1]
        trace = go.Bar(y=data["group"], x=data["value"], orientation="h", marker_color=color, customdata=custom,
                       hovertemplate=f"<b>%{{y}}</b><br>{value_label}: {prefix}%{{x:,.2f}}<br>Share: %{{customdata[0]:.1f}}%<extra></extra>",
                       text=labels[::-1], textposition=positions[::-1], insidetextanchor="end", insidetextfont=dict(color="white", size=11), cliponaxis=False,
                       textfont=dict(color=MUTED, size=11))
    else:
        trace = go.Bar(x=data["group"], y=data["value"], marker_color=color, customdata=custom,
                       hovertemplate=f"<b>%{{x}}</b><br>{value_label}: {prefix}%{{y:,.2f}}<br>Share: %{{customdata[0]:.1f}}%<extra></extra>",
                       text=labels, textposition=positions, cliponaxis=False,
                       textfont=dict(color=MUTED, size=11))
    fig = go.Figure(trace)
    fig.update_layout(height=height, showlegend=False, title=title)
    if horizontal:
        fig.update_layout(xaxis=dict(showgrid=True, gridcolor=GRID, tickprefix=prefix, title=None, showticklabels=False),
                          yaxis=dict(showgrid=False, title=None, automargin=True), margin=dict(r=48))
    else:
        fig.update_layout(yaxis=dict(tickprefix=prefix, title=None), xaxis=dict(title=None))
    return fig


def donut_chart(summary: pd.DataFrame, prefix: str = "", height: int = 320, title: str | None = None) -> go.Figure:
    if summary.empty or summary["value"].sum() <= 0:
        return empty_figure("No positive values to show as shares", height)
    data = fold_other(summary[summary["value"] > 0], max_groups=7)
    fig = go.Figure(go.Pie(
        labels=data["group"], values=data["value"], hole=0.62, sort=False, direction="clockwise",
        marker=dict(colors=CATEGORICAL[: len(data)], line=dict(color="white", width=2)),
        textinfo="percent", textposition="outside", textfont=dict(color=TEXT, size=12),
        hovertemplate=f"<b>%{{label}}</b><br>{prefix}%{{value:,.2f}}<br>%{{percent}}<extra></extra>",
    ))
    fig.update_layout(height=height, title=title, showlegend=True,
                      legend=dict(orientation="v", x=1.02, y=0.5, yanchor="middle", xanchor="left"),
                      margin=dict(l=24, r=8, t=24, b=24))
    return fig


def forecast_chart(result, prefix: str = "", height: int = 400) -> go.Figure:
    h, fc = result.history, result.forecast
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["period"], y=h["value"], name="Actual", mode="lines+markers" if len(h) <= 60 else "lines",
                             line=dict(color=PRIMARY, width=2), marker=dict(size=6, color=PRIMARY),
                             hovertemplate=f"Actual: {prefix}%{{y:,.2f}}<extra></extra>"))
    if result.fitted is not None:
        fig.add_trace(go.Scatter(x=h["period"], y=result.fitted, name="Model fit", mode="lines",
                                 line=dict(color=MUTED, width=1.5, dash="dot"),
                                 hovertemplate=f"Fit: {prefix}%{{y:,.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(fc["period"]) + list(fc["period"][::-1]), y=list(fc["upper"]) + list(fc["lower"][::-1]),
                             fill="toself", fillcolor="rgba(235,104,52,0.12)", line=dict(width=0), mode="lines", name="95% interval",
                             hoverinfo="skip"))
    bridge_x = [h["period"].iloc[-1]] + list(fc["period"])
    bridge_y = [h["value"].iloc[-1]] + list(fc["forecast"])
    fig.add_trace(go.Scatter(x=bridge_x, y=bridge_y, name="Forecast", mode="lines+markers",
                             line=dict(color=CATEGORICAL[1], width=2, dash="dash"), marker=dict(size=8, color=CATEGORICAL[1]),
                             hovertemplate=f"Forecast: {prefix}%{{y:,.2f}}<extra></extra>"))
    if not result.test.empty:
        fig.add_vrect(x0=result.test["period"].iloc[0], x1=result.test["period"].iloc[-1], fillcolor="#EEF2FF",
                      opacity=0.6, line_width=0, annotation_text="Holdout", annotation_position="top left",
                      annotation_font=dict(color=MUTED, size=11), layer="below")
    fig.update_layout(height=height, hovermode="x unified", yaxis=dict(tickprefix=prefix, title=None))
    return fig


def trend_chart(ts: pd.DataFrame, fitted: np.ndarray | None, prefix: str = "", rolling: int = 3,
                height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["period"], y=ts["value"], name="Actual", mode="lines",
                             line=dict(color=PRIMARY, width=2), hovertemplate=f"Actual: {prefix}%{{y:,.2f}}<extra></extra>"))
    if rolling and len(ts) > rolling:
        fig.add_trace(go.Scatter(x=ts["period"], y=ts["value"].rolling(rolling).mean(), name=f"{rolling}-period average",
                                 mode="lines", line=dict(color=CATEGORICAL[1], width=2),
                                 hovertemplate=f"Rolling avg: {prefix}%{{y:,.2f}}<extra></extra>"))
    if fitted is not None:
        fig.add_trace(go.Scatter(x=ts["period"], y=fitted, name="Linear trend", mode="lines",
                                 line=dict(color=MUTED, width=1.5, dash="dot"),
                                 hovertemplate=f"Trend: {prefix}%{{y:,.2f}}<extra></extra>"))
    fig.update_layout(height=height, hovermode="x unified", yaxis=dict(tickprefix=prefix, title=None))
    return fig


def growth_bars(periods: pd.Series, growth_pct: np.ndarray, height: int = 280) -> go.Figure:
    colors = [PRIMARY if (g or 0) >= 0 else "#E34948" for g in np.nan_to_num(growth_pct)]
    fig = go.Figure(go.Bar(x=periods, y=growth_pct, marker_color=colors,
                           hovertemplate="%{x|%b %Y}<br>Change: %{y:+.1f}%<extra></extra>"))
    fig.update_layout(height=height, showlegend=False, yaxis=dict(ticksuffix="%", title=None, zeroline=True,
                                                                   zerolinecolor=AXIS))
    return fig


def simple_bars(labels: list[str], values: list[float], prefix: str = "", height: int = 260) -> go.Figure:
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=PRIMARY,
                           hovertemplate=f"%{{x}}: {prefix}%{{y:,.2f}}<extra></extra>"))
    fig.update_layout(height=height, showlegend=False, yaxis=dict(tickprefix=prefix, title=None))
    return fig


def anomaly_scatter(data: pd.DataFrame, x: str, y: str, hover_cols: list[str], height: int = 420) -> go.Figure:
    fig = go.Figure()
    hover_cols = [c for c in hover_cols if c in data.columns and c not in (x, y)][:4]
    for flag, name, color, size in ((False, "Normal", "#A5B4FC", 6), (True, "Anomaly", ANOMALY, 9)):
        part = data[data["is_anomaly"] == flag]
        custom = part[hover_cols].astype(str).to_numpy() if hover_cols else None
        extra = "".join(f"<br>{c}: %{{customdata[{i}]}}" for i, c in enumerate(hover_cols))
        fig.add_trace(go.Scattergl(
            x=part[x], y=part[y], mode="markers", name=f"{name} ({len(part):,})", customdata=custom,
            marker=dict(color=color, size=size, opacity=0.55 if not flag else 0.9,
                        line=dict(color="white", width=1 if flag else 0),
                        symbol="diamond" if flag else "circle"),
            hovertemplate=f"{x}: %{{x:,.2f}}<br>{y}: %{{y:,.2f}}{extra}<extra>{name}</extra>"))
    fig.update_layout(height=height, xaxis=dict(title=x, showgrid=True, gridcolor=GRID), yaxis=dict(title=y))
    return fig


def ts_anomaly_chart(ts: pd.DataFrame, prefix: str = "", height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["period"], y=ts["value"], name="Value", mode="lines", line=dict(color=PRIMARY, width=2),
                             hovertemplate=f"%{{x|%d %b %Y}}: {prefix}%{{y:,.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=ts["period"], y=ts["baseline"], name="Rolling baseline", mode="lines",
                             line=dict(color=MUTED, width=1.5, dash="dot"), hoverinfo="skip"))
    a = ts[ts["is_anomaly"]]
    fig.add_trace(go.Scatter(x=a["period"], y=a["value"], name=f"Unusual period ({len(a)})", mode="markers",
                             marker=dict(color=ANOMALY, size=10, symbol="diamond", line=dict(color="white", width=1.5)),
                             customdata=a[["direction"]].to_numpy(),
                             hovertemplate=f"%{{x|%d %b %Y}}<br>%{{customdata[0]}}: {prefix}%{{y:,.2f}}<extra></extra>"))
    fig.update_layout(height=height, hovermode="closest", yaxis=dict(tickprefix=prefix, title=None))
    return fig


def distribution_chart(s: pd.Series, lo: float | None = None, hi: float | None = None, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Histogram(x=s.dropna(), nbinsx=50, marker_color=PRIMARY, marker_line=dict(color="white", width=1),
                                 hovertemplate="Range: %{x}<br>Count: %{y:,}<extra></extra>"))
    for bound, label in ((lo, "Lower bound"), (hi, "Upper bound")):
        if bound is not None and not np.isnan(bound):
            fig.add_vline(x=bound, line=dict(color=ANOMALY, width=1.5, dash="dash"),
                          annotation_text=label, annotation_font=dict(color=MUTED, size=11))
    fig.update_layout(height=height, showlegend=False, bargap=0.02, xaxis=dict(title=s.name), yaxis=dict(title="Count"))
    return fig


def box_chart(df: pd.DataFrame, value_col: str, group_col: str | None = None, height: int = 340) -> go.Figure:
    fig = go.Figure()
    if group_col:
        groups = df[group_col].value_counts().head(8).index
        for i, g in enumerate(groups):
            fig.add_trace(go.Box(y=df.loc[df[group_col] == g, value_col], name=str(g), marker_color=CATEGORICAL[i],
                                 boxpoints="outliers", line=dict(width=1.5)))
    else:
        fig.add_trace(go.Box(y=df[value_col], name=value_col, marker_color=PRIMARY, boxpoints="outliers", line=dict(width=1.5)))
    fig.update_layout(height=height, showlegend=False, yaxis=dict(title=value_col))
    return fig


def heatmap(pivot: pd.DataFrame, prefix: str = "", height: int = 360, diverging: bool = False) -> go.Figure:
    if pivot.empty:
        return empty_figure("Not enough data for a heatmap", height)
    if diverging:
        colorscale, zmid, fmt = DIVERGING, 0, "%{z:.2f}"
    else:
        colorscale = [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]
        zmid, fmt = None, f"{prefix}%{{z:,.3s}}"
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(c) for c in pivot.columns], y=[str(i) for i in pivot.index], colorscale=colorscale,
        zmid=zmid, zmin=-1 if diverging else None, zmax=1 if diverging else None, texttemplate=fmt,
        textfont=dict(size=11), xgap=2, ygap=2,
        hovertemplate=f"%{{y}} × %{{x}}<br>{'r = %{z:.2f}' if diverging else prefix + '%{z:,.2f}'}<extra></extra>",
        colorbar=dict(thickness=10, outlinewidth=0)))
    fig.update_layout(height=height, xaxis=dict(side="bottom", title=None), yaxis=dict(title=None, autorange="reversed"))
    return fig


def missing_chart(column_table: pd.DataFrame, height: int = 300) -> go.Figure:
    data = column_table[column_table["Missing"] > 0].sort_values("Missing %")
    if data.empty:
        return empty_figure("No missing values - nice!", 160)
    fig = go.Figure(go.Bar(x=data["Missing %"], y=data["Column"], orientation="h", marker_color=PRIMARY,
                           customdata=data[["Missing"]].to_numpy(),
                           hovertemplate="<b>%{y}</b><br>%{customdata[0]:,} missing (%{x:.2f}%)<extra></extra>"))
    fig.update_layout(height=max(160, min(height, 40 + 28 * len(data))), showlegend=False,
                      xaxis=dict(ticksuffix="%", showgrid=True, gridcolor=GRID, title=None), yaxis=dict(title=None))
    return fig


def grouped_bars(df: pd.DataFrame, x: str, series: list[str], height: int = 340, prefix: str = "") -> go.Figure:
    """Up to 8 series side by side; colour follows the series name, never its rank."""
    fig = go.Figure()
    for i, col in enumerate(series[:8]):
        fig.add_trace(go.Bar(x=df[x], y=df[col], name=str(col), marker_color=CATEGORICAL[i],
                             hovertemplate=f"{col}: {prefix}%{{y:,.2f}}<extra></extra>"))
    fig.update_layout(height=height, barmode="group", hovermode="x unified", bargroupgap=0.08,
                      yaxis=dict(tickprefix=prefix, title=None))
    return fig


def chart_for_result(result: pd.DataFrame, chart: str, title: str | None = None) -> go.Figure | None:
    """Build a chart for a query-engine result (first column = label/period, last column = value)."""
    if result is None or result.empty or chart in (None, "none", "table") or result.shape[1] < 2:
        return None
    value_col = result.columns[-1]
    if not pd.api.types.is_numeric_dtype(result[value_col]):
        return None
    label_cols = list(result.columns[:-1])
    if chart == "line" and pd.api.types.is_datetime64_any_dtype(result[label_cols[0]]):
        if len(label_cols) == 1:
            ts = result.rename(columns={label_cols[0]: "period", value_col: "value"})
            return line_chart(ts.sort_values("period"), value_col, title=title, area=False)
        fig = go.Figure()
        for i, (name, part) in enumerate(result.groupby(label_cols[1], sort=False)):
            if i >= 8:
                break
            part = part.sort_values(label_cols[0])
            fig.add_trace(go.Scatter(x=part[label_cols[0]], y=part[value_col], name=str(name), mode="lines",
                                     line=dict(color=CATEGORICAL[i], width=2)))
        fig.update_layout(title=title, hovermode="x unified", height=360)
        return fig
    labels = result[label_cols].astype(str).agg(" · ".join, axis=1)
    summary = pd.DataFrame({"group": labels, "value": result[value_col]})
    total = summary["value"].sum()
    summary["share_pct"] = summary["value"] / total * 100 if total else np.nan
    if chart == "pie":
        return donut_chart(summary, title=title)
    return bar_chart(summary, value_label=str(value_col), horizontal=len(summary) > 6 or labels.str.len().max() > 12,
                     title=title, height=max(300, min(560, 40 + 30 * len(summary))))
