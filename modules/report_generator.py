"""PDF business report generation with ReportLab.

Charts are drawn with ReportLab's native graphics so the report needs no
headless browser and works the same locally and on Streamlit Cloud.
"""
from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from modules import analytics
from modules.anomaly_detection import detect_anomalies
from modules.config import APP_NAME, CATEGORICAL, PRIMARY, TAGLINE
from modules.data_profiler import measure_columns
from modules.forecasting import run_forecast

INDIGO = colors.HexColor(PRIMARY)
INK = colors.HexColor("#1E1B4B")
MUTED = colors.HexColor("#6B7280")
LAVENDER = colors.HexColor("#F5F3FF")
BORDER = colors.HexColor("#E4E1F5")
ORANGE = colors.HexColor(CATEGORICAL[1])
PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 36 * mm

SECTIONS = {
    "overview": "Dataset overview",
    "kpis": "Key performance indicators",
    "quality": "Data quality summary",
    "charts": "Analysis charts",
    "insights": "Key business insights",
    "anomalies": "Identified anomalies",
    "forecast": "Forecast",
    "recommendations": "AI recommendations",
}


# --------------------------------------------------------------------------- data collection

def collect_report_data(df: pd.DataFrame, dataset_name: str, roles: dict[str, str | None], profile: dict[str, Any],
                        currency: str = "$", horizon: int = 6, cleaning_log: list[str] | None = None) -> dict[str, Any]:
    """Compute everything the report needs (deterministic, no LLM)."""
    metric = analytics.pick_metric(df, roles)
    date_col = roles.get("date") if roles.get("date") in df.columns else None
    profit = roles.get("profit") if roles.get("profit") in df.columns else None
    data: dict[str, Any] = {
        "dataset_name": dataset_name, "generated": datetime.now(), "currency": currency, "metric": metric,
        "rows": len(df), "columns": df.shape[1], "profile": profile, "cleaning_log": cleaning_log or [],
        "roles": {k: v for k, v in roles.items() if v},
        "kpis": analytics.compute_kpis(df, roles, metric),
        "insights": analytics.generate_insights(df, roles, metric, currency),
        "metric_is_currency": metric is not None and metric == roles.get("revenue"),
    }
    if date_col:
        d = df[date_col].dropna()
        data["date_range"] = (d.min(), d.max()) if not d.empty else None
        grain = analytics.auto_grain(df[date_col])
        data["trend_grain"] = grain
        data["trend"] = analytics.time_series(df, date_col, metric, grain, "sum" if metric else "count")
    groups = {}
    for role in ("category", "region", "segment", "product"):
        col = roles.get(role)
        if col in df.columns:
            groups[role] = (col, analytics.group_summary(df, col, metric, profit))
    data["groups"] = groups

    measures = measure_columns(df)[:5]
    if measures and len(df) >= 30:
        res = detect_anomalies(df, measures)
        if res.ok:
            ctx = [c for c in (date_col, roles.get("order_id"), roles.get("product"), roles.get("region")) if c in df.columns]
            top = res.data[res.data["is_anomaly"]].nlargest(10, "anomaly_score")
            data["anomalies"] = {"message": res.message, "count": res.n_anomalies, "pct": res.stats["anomaly_pct"],
                                 "table": top[ctx + measures[:3]], "drivers": res.drivers}
    if date_col and metric:
        fc = None
        for grain in ("M", "W"):
            fc = run_forecast(df, date_col, metric, grain, horizon if grain == "M" else horizon * 4)
            if fc.ok:
                break
        data["forecast"] = fc
    return data


def ai_context(data: dict[str, Any]) -> dict[str, Any]:
    """Aggregated facts passed to the LLM for recommendations (no raw rows)."""
    def r(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)
    ctx: dict[str, Any] = {
        "dataset": data["dataset_name"], "rows": data["rows"], "currency": data["currency"],
        "kpis": [{"name": k.label, "value": r(k.value), "change_pct": r(k.delta_pct), "period": k.delta_label}
                 for k in data["kpis"]],
        "insights": [i.replace("**", "") for i in data["insights"]],
        "data_quality_score": data["profile"].get("quality_score"),
    }
    for role, (col, g) in data["groups"].items():
        ctx[f"by_{role}"] = g.head(8)[[c for c in ("group", "value", "share_pct", "margin_pct") if c in g]].round(2).to_dict("records")
    if data.get("anomalies"):
        ctx["anomalies"] = {"count": data["anomalies"]["count"], "pct": round(data["anomalies"]["pct"], 2)}
    fc = data.get("forecast")
    if fc is not None and fc.ok:
        ctx["forecast"] = {"model": fc.model_name, "next_periods": fc.forecast[["period", "forecast"]]
                           .assign(period=lambda x: x["period"].dt.strftime("%Y-%m-%d")).round(2).to_dict("records"),
                           "MAPE": r(fc.metrics.get("MAPE"))}
    return ctx


# --------------------------------------------------------------------------- rendering helpers

_SAFE = {"→": "->", "₹": "Rs.", "≥": ">=", "≤": "<=", "×": "x", "÷": "/", "·": "-", "²": "2", "−": "-", "–": "-", "—": "-"}


def _text(s: Any) -> str:
    s = str(s)
    for k, v in _SAFE.items():
        s = s.replace(k, v)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return s.encode("latin-1", "replace").decode("latin-1")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=24, leading=28,
                                textColor=INK, alignment=TA_LEFT, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=11, textColor=MUTED, leading=15),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=14, textColor=INDIGO,
                             spaceBefore=14, spaceAfter=8),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontName="Helvetica-Bold", fontSize=11, textColor=INK,
                             spaceBefore=6, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9.5, leading=13.5, textColor=INK),
        "small": ParagraphStyle("small", parent=base["Normal"], fontSize=8, leading=11, textColor=MUTED),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontSize=9.5, leading=13.5, textColor=INK,
                                 leftIndent=12, bulletIndent=2, spaceAfter=3),
        "kpi_label": ParagraphStyle("kpi_label", parent=base["Normal"], fontSize=8, textColor=MUTED, leading=10),
        "kpi_value": ParagraphStyle("kpi_value", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=15,
                                    textColor=INDIGO, leading=19),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontSize=8, leading=10, textColor=INK),
    }


def _table(df: pd.DataFrame, st: dict, col_widths: list[float] | None = None) -> Table:
    rows = [[Paragraph(f"<b>{_text(c)}</b>", st["cell"]) for c in df.columns]]
    for _, r in df.iterrows():
        rows.append([Paragraph(_text(v), st["cell"]) for v in r.values])
    t = Table(rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LAVENDER),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INDIGO),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FBFAFF")]),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _short(v: float) -> str:
    a = abs(v)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{v / div:.1f}{suf}"
    return f"{v:.0f}" if a >= 10 else f"{v:.2f}"


def _line_drawing(labels: list[str], series: list[list[float | None]], series_colors: list, title: str,
                  width: float = CONTENT_W, height: float = 180) -> Drawing:
    d = Drawing(width, height)
    d.add(String(0, height - 12, title, fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    lc = HorizontalLineChart()
    lc.x, lc.y, lc.width, lc.height = 40, 28, width - 50, height - 52
    lc.data = [[None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v) for v in s] for s in series]
    step = max(1, len(labels) // 10)
    lc.categoryAxis.categoryNames = [lab if i % step == 0 else "" for i, lab in enumerate(labels)]
    lc.categoryAxis.labels.fontSize = 7
    lc.categoryAxis.labels.fillColor = MUTED
    lc.categoryAxis.strokeColor = BORDER
    lc.valueAxis.labels.fontSize = 7
    lc.valueAxis.labels.fillColor = MUTED
    lc.valueAxis.strokeColor = colors.transparent
    lc.valueAxis.gridStrokeColor = colors.HexColor("#EEEDF7")
    lc.valueAxis.visibleGrid = True
    lc.valueAxis.labelTextFormat = _short
    vals = [v for s in lc.data for v in s if v is not None]
    if vals:
        lc.valueAxis.valueMin = min(0, min(vals))
    for i, c in enumerate(series_colors):
        lc.lines[i].strokeColor = c
        lc.lines[i].strokeWidth = 2
    d.add(lc)
    return d


def _hbar_drawing(labels: list[str], values: list[float], title: str, width: float = CONTENT_W / 2 - 6,
                  height: float = 190) -> Drawing:
    labels, values = labels[::-1], values[::-1]
    d = Drawing(width, height)
    d.add(String(0, height - 12, title, fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    bc = HorizontalBarChart()
    bc.x, bc.y, bc.width, bc.height = 85, 12, width - 100, height - 34
    bc.data = [values]
    bc.categoryAxis.categoryNames = [lab[:16] for lab in labels]
    bc.categoryAxis.labels.fontSize = 7
    bc.categoryAxis.labels.fillColor = INK
    bc.categoryAxis.strokeColor = BORDER
    bc.valueAxis.labels.fontSize = 6.5
    bc.valueAxis.labels.fillColor = MUTED
    bc.valueAxis.labelTextFormat = _short
    bc.valueAxis.valueMin = min(0, min(values)) if values else 0
    bc.valueAxis.visibleGrid = True
    bc.valueAxis.gridStrokeColor = colors.HexColor("#EEEDF7")
    bc.valueAxis.strokeColor = colors.transparent
    bc.bars[0].fillColor = INDIGO
    bc.bars[0].strokeColor = None
    bc.barSpacing = 2
    d.add(bc)
    return d


def _vbar_drawing(labels: list[str], values: list[float], title: str, width: float = CONTENT_W / 2 - 6,
                  height: float = 190) -> Drawing:
    d = Drawing(width, height)
    d.add(String(0, height - 12, title, fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
    bc = VerticalBarChart()
    bc.x, bc.y, bc.width, bc.height = 36, 26, width - 46, height - 50
    bc.data = [values]
    bc.categoryAxis.categoryNames = [lab[:16] for lab in labels]
    bc.categoryAxis.labels.fontSize = 7
    bc.categoryAxis.labels.fillColor = INK
    bc.categoryAxis.strokeColor = BORDER
    bc.valueAxis.labels.fontSize = 6.5
    bc.valueAxis.labels.fillColor = MUTED
    bc.valueAxis.labelTextFormat = _short
    bc.valueAxis.valueMin = min(0, min(values)) if values else 0
    bc.valueAxis.visibleGrid = True
    bc.valueAxis.gridStrokeColor = colors.HexColor("#EEEDF7")
    bc.valueAxis.strokeColor = colors.transparent
    bc.bars[0].fillColor = INDIGO
    bc.bars[0].strokeColor = None
    d.add(bc)
    return d


def _period_label(p: pd.Timestamp, grain: str) -> str:
    return p.strftime("%b %y") if grain in ("M", "Q", "Y") else p.strftime("%d %b")


# --------------------------------------------------------------------------- PDF assembly

def render_pdf(data: dict[str, Any], sections: list[str] | None = None,
               recommendations: list[dict[str, str]] | None = None, recommendations_note: str | None = None,
               title: str = "Business Insight Report") -> bytes:
    sections = sections or list(SECTIONS)
    st = _styles()
    cur = data["currency"]
    fmt_metric = "currency" if data["metric_is_currency"] else "number"
    buf = io.BytesIO()
    generated = data["generated"].strftime("%d %B %Y, %H:%M")

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(INDIGO)
        canvas.rect(0, PAGE_H - 6 * mm, PAGE_W, 6 * mm, stroke=0, fill=1)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.setFillColor(INK)
        canvas.drawString(18 * mm, 10 * mm, APP_NAME)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawCentredString(PAGE_W / 2, 10 * mm, _text(f"{data['dataset_name']}  |  Generated {generated}"))
        canvas.drawRightString(PAGE_W - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title=title, author=APP_NAME,
                            subject=f"Report for {data['dataset_name']}")
    story: list[Any] = []

    # Cover block
    story += [Paragraph(f"<font color='{PRIMARY}'>{APP_NAME}</font>", st["subtitle"]),
              Paragraph(_text(title), st["title"]),
              Paragraph(_text(f"Dataset: **{data['dataset_name']}**"), st["body"]),
              Paragraph(_text(f"Report generated: {generated}"), st["body"]),
              Paragraph(_text(TAGLINE), st["small"]), Spacer(1, 8)]

    if "overview" in sections:
        p = data["profile"]
        rows = [["Rows", f"{data['rows']:,}"], ["Columns", f"{data['columns']:,}"],
                ["Primary metric", data["metric"] or "—"]]
        if data.get("date_range"):
            a, b = data["date_range"]
            rows.append(["Date range", f"{a:%d %b %Y} – {b:%d %b %Y}"])
        role_txt = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in data["roles"].items())
        rows.append(["Detected columns", role_txt or "—"])
        rows.append(["Column types", ", ".join(f"{k}: {v}" for k, v in p.get("type_counts", {}).items())])
        story += [Paragraph(SECTIONS["overview"], st["h2"]),
                  _table(pd.DataFrame(rows, columns=["Item", "Value"]), st, [40 * mm, CONTENT_W - 40 * mm])]

    if "kpis" in sections and data["kpis"]:
        cells = []
        for k in data["kpis"]:
            delta = ""
            if k.delta_pct is not None:
                color = "#15803D" if k.delta_pct >= 0 else "#B91C1C"
                arrow = "+" if k.delta_pct >= 0 else ""
                delta = f"<br/><font size='7' color='{color}'>{arrow}{k.delta_pct:.1f}%</font><font size='7' color='#6B7280'> {_text(k.delta_label)}</font>"
            cells.append([Paragraph(_text(k.label), st["kpi_label"]),
                          Paragraph(_text(analytics.format_value(k.value, k.fmt, cur)) + delta, st["kpi_value"])])
        grid, ncol = [], 3
        for i in range(0, len(cells), ncol):
            row = cells[i:i + ncol] + [""] * (ncol - len(cells[i:i + ncol]))
            grid.append(row)
        t = Table(grid, colWidths=[CONTENT_W / ncol] * ncol, hAlign="LEFT")
        t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, BORDER), ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                               ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FBFAFF")),
                               ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                               ("LEFTPADDING", (0, 0), (-1, -1), 10), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story += [KeepTogether([Paragraph(SECTIONS["kpis"], st["h2"]), t])]
        if any(k.delta_pct is not None for k in data["kpis"]):
            story.append(Paragraph("Changes compare the latest complete month with the month before it.", st["small"]))

    if "quality" in sections:
        p = data["profile"]
        rows = [["Quality score", f"{p['quality_score']:.1f} / 100"],
                ["Missing cells", f"{p['missing_cells']:,} ({p['missing_pct']:.2f}%)"],
                ["Duplicate rows", f"{p['duplicate_rows']:,} ({p['duplicate_pct']:.2f}%)"],
                ["Statistical outliers (IQR)", f"{p['outlier_cells']:,} values ({p['outlier_pct']:.2f}% of numeric cells)"],
                ["Format issues", str(len(p["issues"]))]]
        story += [Paragraph(SECTIONS["quality"], st["h2"]),
                  _table(pd.DataFrame(rows, columns=["Check", "Result"]), st, [55 * mm, CONTENT_W - 55 * mm])]
        if p["issues"]:
            story.append(Paragraph("Open issues", st["h3"]))
            for i in p["issues"][:8]:
                story.append(Paragraph(_text(f"**{i['column']}**: {i['issue']}"), st["bullet"], bulletText="•"))
        if data["cleaning_log"]:
            story.append(Paragraph("Cleaning steps applied", st["h3"]))
            for line in data["cleaning_log"][:12]:
                story.append(Paragraph(_text(line), st["bullet"], bulletText="•"))

    if "charts" in sections:
        story.append(Paragraph(SECTIONS["charts"], st["h2"]))
        ts = data.get("trend")
        if ts is not None and len(ts) >= 2:
            grain = data["trend_grain"]
            story.append(_line_drawing([_period_label(p, grain) for p in ts["period"]], [ts["value"].tolist()], [INDIGO],
                                       f"{analytics.GRAIN_LABELS[grain]} {data['metric'] or 'record count'}"))
            story.append(Spacer(1, 6))
        pair = []
        for role, title in (("category", "by category"), ("region", "by region"), ("segment", "by segment"),
                            ("product", "Top products")):
            if role in data["groups"]:
                col, g = data["groups"][role]
                g = g.head(8)
                name = title if role == "product" else f"{data['metric'] or 'Records'} {title}"
                draw = _hbar_drawing if role == "product" or len(g) > 5 else _vbar_drawing
                pair.append(draw(g["group"].tolist(), g["value"].astype(float).tolist(), name))
        for i in range(0, len(pair), 2):
            row = pair[i:i + 2] + ([""] if len(pair[i:i + 2]) == 1 else [])
            t = Table([row], colWidths=[CONTENT_W / 2] * 2, hAlign="LEFT")
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
            story += [t, Spacer(1, 8)]
        if "category" in data["groups"]:
            col, g = data["groups"]["category"]
            cols = [c for c in ("group", "value", "share_pct", "profit", "margin_pct") if c in g]
            tbl = g[cols].head(10).copy()
            tbl["value"] = tbl["value"].map(lambda v: analytics.format_value(v, fmt_metric, cur))
            if "profit" in tbl:
                tbl["profit"] = tbl["profit"].map(lambda v: analytics.format_value(v, "currency", cur))
            for c in ("share_pct", "margin_pct"):
                if c in tbl:
                    tbl[c] = tbl[c].map(lambda v: f"{v:.1f}%" if pd.notna(v) else "—")
            tbl.columns = [{"group": col, "value": data["metric"] or "Records", "share_pct": "Share", "profit": "Profit",
                            "margin_pct": "Margin"}[c] for c in cols]
            story += [Paragraph(f"Performance by {_text(col)}", st["h3"]), _table(tbl, st)]

    if "insights" in sections and data["insights"]:
        story.append(Paragraph(SECTIONS["insights"], st["h2"]))
        for i in data["insights"]:
            story.append(Paragraph(_text(i), st["bullet"], bulletText="•"))

    if "anomalies" in sections:
        story.append(Paragraph(SECTIONS["anomalies"], st["h2"]))
        an = data.get("anomalies")
        if an:
            story.append(Paragraph(_text(f"Isolation Forest (2% contamination) on the numeric measures. {an['message']} "
                                         "The table lists the 10 most unusual records."), st["body"]))
            tbl = an["table"].copy()
            for c in tbl.columns:
                if pd.api.types.is_datetime64_any_dtype(tbl[c]):
                    tbl[c] = tbl[c].dt.strftime("%Y-%m-%d")
                elif pd.api.types.is_float_dtype(tbl[c]):
                    tbl[c] = tbl[c].map(lambda v: f"{v:,.2f}")
            story += [Spacer(1, 4), _table(tbl, st)]
            drv = an["drivers"].head(3)
            if not drv.empty:
                story.append(Spacer(1, 4))
                for _, r in drv.iterrows():
                    story.append(Paragraph(_text(f"**{r['feature']}**: anomalies median {r['anomaly_median']:,.2f} "
                                                 f"vs normal median {r['normal_median']:,.2f}"),
                                           st["bullet"], bulletText="•"))
        else:
            story.append(Paragraph("Anomaly detection was not run: the dataset needs numeric columns and at least 30 rows.",
                                   st["body"]))

    if "forecast" in sections:
        heading = Paragraph(SECTIONS["forecast"], st["h2"])
        fc = data.get("forecast")
        if fc is not None and fc.ok:
            h, f = fc.history.tail(36), fc.forecast
            labels = [_period_label(p, fc.grain) for p in list(h["period"]) + list(f["period"])]
            actual = h["value"].tolist() + [None] * len(f)
            fcast = [None] * (len(h) - 1) + [h["value"].iloc[-1]] + f["forecast"].tolist()
            story.append(KeepTogether([heading, _line_drawing(labels, [actual, fcast], [INDIGO, ORANGE],
                                                              f"{data['metric']}: actual (indigo) and forecast (orange)")]))
            m = fc.metrics
            story.append(Paragraph(_text(
                f"Model: **{fc.model_name}**. Holdout accuracy over {m['Holdout periods']} periods - "
                f"MAE {analytics.format_value(m['MAE'], fmt_metric, cur)}, "
                f"RMSE {analytics.format_value(m['RMSE'], fmt_metric, cur)}"
                + (f", MAPE {m['MAPE']:.1f}%" if m.get("MAPE") is not None else "")
                + (f"; {m['Improvement vs baseline %']:+.1f}% vs a seasonal-naive baseline." if m.get('Improvement vs baseline %') is not None else ".")
            ), st["body"]))
            tbl = f.copy()
            tbl["period"] = tbl["period"].dt.strftime("%b %Y" if fc.grain == "M" else "%d %b %Y")
            for c in ("forecast", "lower", "upper"):
                tbl[c] = tbl[c].map(lambda v: analytics.format_value(v, fmt_metric, cur))
            tbl.columns = ["Period", "Forecast", "Lower (95%)", "Upper (95%)"]
            story += [Spacer(1, 4), _table(tbl.head(12), st)]
            for n in fc.notes:
                story.append(Paragraph(_text(n), st["small"]))
        else:
            reason = fc.message if fc is not None else "The dataset has no date column with a numeric metric."
            story += [heading, Paragraph(_text(f"No forecast was produced. {reason}"), st["body"])]

    if "recommendations" in sections:
        story.append(Paragraph(SECTIONS["recommendations"], st["h2"]))
        if recommendations:
            for i, r in enumerate(recommendations, 1):
                story.append(Paragraph(_text(f"**{i}. {r['title']}**"),
                                       st["body"]))
                story.append(Paragraph(_text(r["detail"]), st["bullet"]))
            story.append(Paragraph("Generated by a Llama model via Groq from the aggregated figures in this report. "
                                   "Review before acting.", st["small"]))
        else:
            story.append(Paragraph(_text(recommendations_note or "AI recommendations were not generated."), st["body"]))

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return buf.getvalue()

