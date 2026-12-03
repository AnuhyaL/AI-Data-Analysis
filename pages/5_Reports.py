"""Page 5 - AI business report generator (PDF)."""
from datetime import datetime
from pathlib import Path

import streamlit as st

from modules import analytics, state, ui
from modules.ai_analyst import AIAnalystError, GroqAnalyst
from modules.config import get_groq_api_key
from modules.report_generator import SECTIONS, ai_context, collect_report_data, render_pdf

ui.page_header("Report Generator", "Create a downloadable PDF business report from your dataset.",
               "AI business report", "report", ui.dataset_chip())
ui.require_data("the Report Generator")

df = state.get_df()
roles = state.get_roles()
cur = ui.currency()
api_key = get_groq_api_key(st.session_state.get("groq_key_override"))
name = st.session_state["dataset_name"] or "dataset"

c1, c2 = st.columns([1.3, 1])
with c1, ui.card("rep_options"):
    ui.card_title("Report settings")
    title = st.text_input("Report title", value=f"{Path(name).stem.replace('_', ' ').title()} - Business Insight Report",
                          max_chars=90)
    sections = st.multiselect("Sections", list(SECTIONS), default=list(SECTIONS), format_func=SECTIONS.get)
    a, b = st.columns(2)
    horizon = a.slider("Forecast horizon (months)", 1, 12, 6)
    use_ai = b.toggle("AI recommendations (Groq)", value=bool(api_key), disabled=not api_key,
                      help="Sends only aggregated KPIs and findings to the LLM - never raw rows.")
    if not api_key:
        st.caption("Add a GROQ_API_KEY (or connect on the AI Data Analyst page) to include AI recommendations. "
                   "All other sections work without it.")
    generate = st.button("Generate PDF report", type="primary", icon=":material/picture_as_pdf:", width="stretch",
                         disabled=not sections)

with c2, ui.card("rep_preview"):
    ui.card_title("What's included", f"{len(df):,} rows · {df.shape[1]} columns · "
                  f"{len(st.session_state['cleaning_log'])} cleaning step(s)")
    items = "".join(f'<div class="di-insight"><div class="di-insight-num">{i}</div><div>{SECTIONS[s]}</div></div>'
                    for i, s in enumerate(sections, 1))
    st.html(items or "<p>No sections selected.</p>")

if generate:
    with st.status("Building your report...", expanded=True) as status:
        try:
            status.write("Computing KPIs, insights, anomalies and forecast...")
            data = collect_report_data(df, name, roles, state.get_profile(), cur, horizon, st.session_state["cleaning_log"])
            recs, note = None, None
            if "recommendations" in sections:
                if use_ai and api_key:
                    status.write("Asking the AI for recommendations (aggregated figures only)...")
                    try:
                        recs = GroqAnalyst(api_key).recommendations(ai_context(data))
                        if not recs:
                            note = "The AI did not return any recommendations."
                    except AIAnalystError as exc:
                        note = f"AI recommendations could not be generated: {exc}"
                        status.write(f"⚠️ {note}")
                else:
                    note = "AI recommendations were not requested (no Groq API key configured)."
            status.write("Rendering PDF...")
            pdf = render_pdf(data, sections, recs, note, title)
            st.session_state["report_pdf"] = {
                "bytes": pdf, "file": f"{Path(name).stem}_report_{datetime.now():%Y%m%d_%H%M}.pdf",
                "pages_note": f"{len(pdf) / 1024:.0f} KB", "recs": recs, "note": note,
                "insights": data["insights"], "kpis": data["kpis"],
                "forecast_ok": bool(data.get("forecast") is not None and data["forecast"].ok),
                "anomalies": data.get("anomalies", {}).get("count") if data.get("anomalies") else None,
            }
            status.update(label="Report ready", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Report generation failed", state="error")
            st.error(f"Could not generate the report: {exc}")

report = st.session_state.get("report_pdf")
if report:
    with ui.card("rep_ready"):
        c1, c2 = st.columns([2, 1], vertical_alignment="center")
        c1.html(f'<div class="di-card-title">Your report is ready</div><div class="di-card-caption">{report["file"]} · '
                f'{report["pages_note"]}</div>')
        c2.download_button("Download PDF", report["bytes"], report["file"], "application/pdf", type="primary",
                           icon=":material/download:", width="stretch")
        badges = [ui.badge("Forecast included" if report["forecast_ok"] else "No forecast (insufficient data)",
                           "ok" if report["forecast_ok"] else "low")]
        if report["anomalies"] is not None:
            badges.append(ui.badge(f"{report['anomalies']} anomalies listed", "info"))
        badges.append(ui.badge(f"{len(report['recs'])} AI recommendations" if report["recs"] else "No AI recommendations",
                               "ok" if report["recs"] else "low"))
        st.html(" ".join(badges))
        if report["note"]:
            st.caption(report["note"])
    c1, c2 = st.columns(2)
    with c1, ui.card("rep_kpis"):
        ui.card_title("Report KPIs")
        ui.kpi_cards(report["kpis"][:6], cur)
    with c2, ui.card("rep_insights"):
        ui.card_title("Key insights in the report")
        ui.insights_list(report["insights"][:6])
    if report["recs"]:
        with ui.card("rep_recs"):
            ui.card_title("AI recommendations")
            ui.insights_list(f"**{r['title']}** - {r['detail']}" for r in report["recs"])

st.caption(f"Report KPIs use the full dataset (dashboard filters are not applied). Currency: {cur or 'none'}. "
           f"Changes compare the latest complete month with the previous one. "
           f"{analytics.GRAIN_LABELS.get('M')} forecast is used when there are 12+ months of history, otherwise weekly.")
