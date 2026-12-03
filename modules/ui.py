"""Shared UI components for the DataInsight AI design system."""
from __future__ import annotations

import html
import re
from typing import Any, Iterable

import streamlit as st

from modules import state
from modules.analytics import KPI, format_value
from modules.config import ASSETS_DIR, GROQ_MODEL, SAMPLE_DATA_PATH, TAGLINE, get_groq_api_key

# Material Symbols (bundled with Streamlit) - inline SVG is stripped by st.html
_ICONS = {
    "logo": "insights", "revenue": "payments", "profit": "trending_up", "orders": "shopping_bag",
    "aov": "receipt_long", "margin": "percent", "units": "inventory_2", "product": "sell", "category": "category",
    "customer": "group", "metric": "monitoring", "spark": "auto_awesome", "upload": "upload_file", "chat": "forum",
    "brain": "model_training", "report": "picture_as_pdf", "database": "database",
}
KPI_ICON = {"metric": "revenue", "profit": "profit", "orders": "orders", "aov": "aov", "margin": "margin",
            "units": "units", "product": "product", "category": "category", "customer": "customer"}

PAGES = [
    ("pages/1_Overview.py", "Overview", ":material/space_dashboard:"),
    ("pages/2_Data_Cleaning.py", "Data Upload & Cleaning", ":material/cleaning_services:"),
    ("pages/3_AI_Analyst.py", "AI Data Analyst", ":material/forum:"),
    ("pages/4_Advanced_Analytics.py", "Advanced Analytics", ":material/model_training:"),
    ("pages/5_Reports.py", "Report Generator", ":material/picture_as_pdf:"),
]


def icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    return (f'<span class="di-icon" style="font-size:{size}px;color:{color}">'
            f'{_ICONS.get(name, _ICONS["metric"])}</span>')


def md_bold_to_html(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def inject_css() -> None:
    css = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def render_sidebar() -> None:
    with st.sidebar:
        st.html(f"""
        <div class="di-brand">
          <div class="di-brand-logo">{icon('logo', 24, 'white')}</div>
          <div><div class="di-brand-name">DataInsight <span>AI</span></div>
          <div class="di-brand-tag">{html.escape(TAGLINE)}</div></div>
        </div>""")
        st.html('<div class="di-nav-label">Workspace</div>')
        for path, title, ico in PAGES:
            st.page_link(path, label=title, icon=ico)

        st.html('<div class="di-nav-label">Dataset</div>')
        if state.has_data():
            df = state.get_df()
            cleaned = len(st.session_state["cleaning_log"])
            st.html(f"""<div class="di-side-card">
              <div class="di-side-title"><span class="di-dot on"></span>{html.escape(st.session_state['dataset_name'] or 'dataset')}</div>
              <div class="di-side-meta">{len(df):,} rows · {df.shape[1]} columns<br>
              {f'{cleaned} cleaning step(s) applied' if cleaned else 'Original data (not cleaned)'}</div></div>""")
            if st.button("Remove dataset", icon=":material/delete:", width="stretch", key="sb_clear"):
                state.clear()
                st.rerun()
        else:
            st.html("""<div class="di-side-card"><div class="di-side-title"><span class="di-dot off"></span>No dataset loaded</div>
              <div class="di-side-meta">Upload a CSV/Excel file or try the sample dataset.</div></div>""")

        key_ok = bool(get_groq_api_key(st.session_state.get("groq_key_override")))
        st.html(f"""<div class="di-nav-label">AI engine</div><div class="di-side-card">
          <div class="di-side-title"><span class="di-dot {'on' if key_ok else 'off'}"></span>Groq · {'Connected key' if key_ok else 'No API key'}</div>
          <div class="di-side-meta">Model: {html.escape(GROQ_MODEL)}</div></div>""")


def page_header(title: str, subtitle: str, eyebrow: str, eyebrow_icon: str = "spark", chip: str | None = None) -> None:
    chip_html = f'<div class="di-chip">{icon("database", 14, "#4F46E5")} {html.escape(chip)}</div>' if chip else ""
    st.html(f"""<div class="di-hero"><div>
      <div class="di-eyebrow">{icon(eyebrow_icon, 13)} {html.escape(eyebrow)}</div>
      <h1 class="di-title">{html.escape(title)}</h1>
      <div class="di-subtitle">{html.escape(subtitle)}</div></div>{chip_html}</div>""")


def dataset_chip() -> str | None:
    if not state.has_data():
        return None
    df = state.get_df()
    return f"{st.session_state['dataset_name']} · {len(df):,} rows"


def kpi_cards(kpis: list[KPI], currency: str = "$") -> None:
    cards = []
    for k in kpis:
        delta = ""
        if k.delta_pct is not None:
            cls = "up" if k.delta_pct >= 0 else "down"
            arrow = "▲" if k.delta_pct >= 0 else "▼"
            delta = (f'<div class="di-kpi-delta"><span class="di-delta {cls}">{arrow} {abs(k.delta_pct):.1f}%</span>'
                     f'<span>{html.escape(k.delta_label or "")}</span></div>')
        elif k.help:
            delta = f'<div class="di-kpi-delta">{html.escape(k.help)}</div>'
        value = format_value(k.value, k.fmt, currency)
        cards.append(f"""<div class="di-kpi" title="{html.escape(k.help or k.label)}">
          <div class="di-kpi-label"><span class="di-kpi-icon">{icon(KPI_ICON.get(k.key, 'metric'), 14)}</span>{html.escape(k.label)}</div>
          <div class="di-kpi-value" title="{html.escape(value)}">{html.escape(value)}</div>{delta}</div>""")
    n = len(cards)
    per_row = n if n <= 5 else -(-n // 2) if n <= 10 else 5   # balanced rows, e.g. 9 -> 5 + 4
    st.html(f'<div class="di-kpi-grid" style="--cols:{per_row}">{"".join(cards)}</div>')


def card(key: str):
    """A styled container (rounded card with shadow)."""
    return st.container(border=True, key=f"card_{key}")


def card_title(title: str, caption: str | None = None) -> None:
    cap = f'<div class="di-card-caption">{html.escape(caption)}</div>' if caption else ""
    st.html(f'<div class="di-card-title">{html.escape(title)}</div>{cap}')


def insights_list(insights: Iterable[str]) -> None:
    items = "".join(f'<div class="di-insight"><div class="di-insight-num">{i}</div><div>{md_bold_to_html(t)}</div></div>'
                    for i, t in enumerate(insights, 1))
    st.html(f"<div>{items}</div>")


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="di-badge {kind}">{html.escape(text)}</span>'


def plot(fig: Any, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", key=key, theme=None,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})


def load_sample_dataset() -> None:
    from modules.data_loader import DataLoadError, load_path

    try:
        result = load_path(SAMPLE_DATA_PATH)
    except (DataLoadError, FileNotFoundError) as exc:
        st.error(f"Could not load the sample dataset: {exc}")
        return
    state.set_dataset(result.df, result.name, result.notes)


def empty_state(title: str, message: str, key: str) -> None:
    """Shown when a page needs data but none is loaded. Stops the page."""
    with card(f"empty_{key}"):
        st.html(f"""<div class="di-empty"><div class="di-empty-icon">{icon('database', 30)}</div>
          <h3>{html.escape(title)}</h3><p>{html.escape(message)}</p></div>""")
        _, c1, c2, _ = st.columns([1, 1.2, 1.2, 1])
        with c1:
            st.page_link("pages/2_Data_Cleaning.py", label="Upload a dataset", icon=":material/upload:")
        with c2:
            if st.button("Try the sample dataset", type="primary", icon=":material/rocket_launch:", key=f"sample_{key}",
                         width="stretch"):
                load_sample_dataset()
                st.rerun()
    st.stop()


def require_data(page: str) -> None:
    if not state.has_data():
        empty_state("No dataset loaded yet", f"Upload a CSV or Excel file to use {page}, or explore the app with "
                                             "the built-in sample sales dataset.", page.replace(" ", "_").lower())


def currency() -> str:
    return st.session_state.get("currency", "$")

