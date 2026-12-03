"""Page 2 - Data upload, profiling and user-approved cleaning."""
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from modules import state, ui
from modules import visualization as viz
from modules.data_cleaner import apply_operations, preview_operation, recommend_operations
from modules.data_loader import DataLoadError, list_excel_sheets, read_bytes, to_csv_bytes, to_excel_bytes, validate_upload
from modules.data_profiler import ROLE_LABELS

ui.page_header("Data Upload & Cleaning", "Upload a dataset, review its quality and approve cleaning steps.",
               "Data preparation", "upload", ui.dataset_chip())

# --------------------------------------------------------------------------- upload
with ui.card("upload"):
    c1, c2 = st.columns([2.2, 1])
    with c1:
        ui.card_title("Upload a dataset", "CSV, XLSX or XLS · up to 50 MB · data stays in your browser session")
        uploaded = st.file_uploader("Upload", type=["csv", "xlsx", "xls"], label_visibility="collapsed")
    with c2:
        ui.card_title("No data handy?", "Load a synthetic retail sales dataset (2022-2025).")
        if st.button("Load sample dataset", icon=":material/dataset:", width="stretch"):
            ui.load_sample_dataset()
            st.toast("Sample dataset loaded", icon=":material/check_circle:")
            st.rerun()

    if uploaded is not None:
        try:
            data = uploaded.getvalue()
            ext = validate_upload(uploaded.name, len(data))
            sheet = 0
            if ext in (".xlsx", ".xls"):
                sheets = list_excel_sheets(data, ext)
                if len(sheets) > 1:
                    sheet = st.selectbox("Worksheet", sheets, key=f"sheet_{uploaded.file_id}")
            load_id = f"{uploaded.file_id}:{sheet}"
            if st.session_state.get("_uploaded_id") != load_id:
                with st.spinner("Reading and profiling your file..."):
                    result = read_bytes(data, uploaded.name, sheet)
                name = result.name if sheet in (0, None) else f"{Path(result.name).stem} [{sheet}]"
                state.set_dataset(result.df, name, result.notes)
                st.session_state["_uploaded_id"] = load_id
                st.toast(f"Loaded {len(result.df):,} rows from {uploaded.name}", icon=":material/check_circle:")
                st.rerun()
        except DataLoadError as exc:
            st.error(str(exc), icon=":material/error:")
        except Exception as exc:  # unexpected parser failure - never show a traceback
            st.error(f"Something went wrong while reading the file: {exc}", icon=":material/error:")

if not state.has_data():
    st.stop()

df = state.get_df()
roles = state.get_roles()
profile = state.get_profile()
version = st.session_state["data_version"]
for note in st.session_state.get("load_notes", []):
    st.caption(f"ℹ️ {note}")

tab_preview, tab_profile, tab_map, tab_clean, tab_export = st.tabs(
    ["Preview", "Data profile", "Column mapping", "Cleaning", "Export"])

# --------------------------------------------------------------------------- preview
with tab_preview:
    m = st.columns(4)
    m[0].metric("Rows", f"{len(df):,}")
    m[1].metric("Columns", df.shape[1])
    m[2].metric("Memory", f"{profile['memory_mb']} MB")
    m[3].metric("Quality score", f"{profile['quality_score']:.0f}/100")
    n = st.slider("Rows to preview", 10, 500, 100, step=10, key="preview_rows")
    st.dataframe(df.head(n), width="stretch", height=420)

# --------------------------------------------------------------------------- profile
with tab_profile:
    c1, c2 = st.columns([1, 2.2])
    with c1, ui.card("score"):
        score = profile["quality_score"]
        verdict = "Excellent" if score >= 90 else "Good" if score >= 75 else "Needs attention" if score >= 50 else "Poor"
        st.html(f"""<div class="di-score"><div class="di-score-ring" style="--p:{score}"><div>{score:.0f}</div></div>
          <div><div class="di-card-title">Data quality score</div><div class="di-card-caption">{verdict}</div></div></div>""")
        st.html(f"""<div style="margin-top:14px;font-size:.86rem;line-height:1.9">
          Missing cells: <b>{profile['missing_cells']:,}</b> ({profile['missing_pct']:.2f}%)<br>
          Duplicate rows: <b>{profile['duplicate_rows']:,}</b> ({profile['duplicate_pct']:.2f}%)<br>
          IQR outliers: <b>{profile['outlier_cells']:,}</b> ({profile['outlier_pct']:.2f}% of numeric cells)<br>
          Format issues: <b>{len(profile['issues'])}</b></div>""")
    with c2, ui.card("issues"):
        ui.card_title("Format validation", "Values that don't match the column's apparent type")
        if profile["issues"]:
            rows = "".join(
                f'<div class="di-insight"><div>{ui.badge(i["severity"].upper(), i["severity"])}</div>'
                f'<div><b>{html.escape(i["column"])}</b> - {html.escape(i["issue"])}</div></div>' for i in profile["issues"])
            st.html(rows)
        else:
            st.html(f'<div class="di-insight">{ui.badge("PASSED", "ok")}<div>No format problems detected.</div></div>')
        tc = profile["type_counts"]
        st.caption("Column types: " + " · ".join(f"{k}: {v}" for k, v in tc.items()))

    with ui.card("columns"):
        ui.card_title("Column profile", "Detected data types, roles, missing values and cardinality")
        st.dataframe(profile["column_table"], hide_index=True, width="stretch",
                     column_config={"Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100,
                                                                                 format="%.1f%%")})
    c1, c2 = st.columns(2)
    with c1, ui.card("missing"):
        ui.card_title("Missing values by column")
        ui.plot(viz.missing_chart(profile["column_table"]), key="prof_missing")
    with c2, ui.card("outliers"):
        ui.card_title("Outliers (IQR rule, 1.5×)", "Values far outside the middle 50% of each numeric column")
        if profile["outliers"].empty:
            st.info("No numeric measure columns to check.")
        else:
            st.dataframe(profile["outliers"], hide_index=True, width="stretch")

# --------------------------------------------------------------------------- column mapping
with tab_map:
    with ui.card("mapping"):
        ui.card_title("Column roles", "Detected automatically. Correct them if needed - dashboards, AI answers and "
                                      "reports use these mappings.")
        options = [None] + list(df.columns)
        new_roles = {}
        cols = st.columns(3)
        for i, (role, label) in enumerate(ROLE_LABELS.items()):
            current = roles.get(role)
            new_roles[role] = cols[i % 3].selectbox(label, options, index=options.index(current) if current in options else 0,
                                                    format_func=lambda c: "— not available —" if c is None else c,
                                                    key=f"role_{role}_{version}")
        c1, c2, _ = st.columns([1, 1, 2])
        currency_opts = ["$", "€", "£", "₹", "¥", ""]
        cur = c1.selectbox("Currency symbol", currency_opts, index=currency_opts.index(ui.currency()),
                           format_func=lambda c: c or "None", key="currency_select")
        problems = []
        if new_roles["date"] and not pd.api.types.is_datetime64_any_dtype(df[new_roles["date"]]):
            problems.append(f"'{new_roles['date']}' is not a date column. Convert it in the Cleaning tab first.")
        for r in ("revenue", "profit", "quantity", "discount"):
            if new_roles[r] and not pd.api.types.is_numeric_dtype(df[new_roles[r]]):
                problems.append(f"'{new_roles[r]}' ({ROLE_LABELS[r]}) is not numeric.")
        chosen = [v for v in new_roles.values() if v]
        if len(chosen) != len(set(chosen)):
            problems.append("Each column can be mapped to only one role.")
        for p in problems:
            st.warning(p)
        if c2.button("Save mapping", type="primary", disabled=bool(problems), width="stretch"):
            st.session_state["currency"] = cur
            state.set_roles(new_roles)
            st.toast("Column mapping saved", icon=":material/check_circle:")
            st.rerun()

# --------------------------------------------------------------------------- cleaning
with tab_clean:
    ops = recommend_operations(df, roles)
    with ui.card("clean"):
        h1, h2 = st.columns([3, 1])
        with h1:
            ui.card_title("Cleaning recommendations",
                          "Review each step, preview its effect, then apply the ones you approve. Nothing changes until you click Apply.")
        with h2:
            if st.button("Reset to original data", icon=":material/restart_alt:", width="stretch",
                         disabled=not st.session_state["cleaning_log"]):
                state.reset_to_raw()
                st.toast("Restored the original dataset", icon=":material/undo:")
                st.rerun()
        if not ops:
            st.success("No cleaning needed - the dataset has no duplicates, missing values or format issues.",
                       icon=":material/verified:")
        selected = []
        for op in ops:
            with st.container(border=True):
                c1, c2, c3 = st.columns([0.07, 0.63, 0.3], vertical_alignment="center")
                checked = c1.checkbox("Apply", value=op.recommended, key=f"op_{op.id}_{version}", label_visibility="collapsed")
                c2.html(f'<div><b>{html.escape(op.title)}</b> &nbsp;{ui.badge(op.severity.upper(), op.severity)}'
                        f'{"" if op.recommended else " " + ui.badge("OPTIONAL", "low")}'
                        f'<div class="di-card-caption" style="margin-top:4px">{html.escape(op.description)}</div></div>')
                if op.strategies:
                    op.strategy = c3.selectbox("Strategy", op.strategies, index=op.strategies.index(op.strategy),
                                               key=f"strat_{op.id}_{version}", label_visibility="collapsed")
                else:
                    c3.caption(f"Affects {op.affected:,} value(s)/row(s)")
                with st.expander("Preview changes"):
                    try:
                        pv = preview_operation(df, op)
                        st.caption(pv["message"] + (f" {pv['note']}" if pv["note"] else ""))
                        st.dataframe(pv["before"], hide_index=True, width="stretch")
                    except Exception as exc:
                        st.warning(f"Preview unavailable: {exc}")
                if checked:
                    selected.append(op)
        if ops:
            if st.button(f"Apply {len(selected)} selected step(s)", type="primary", icon=":material/auto_fix_high:",
                         disabled=not selected):
                with st.spinner("Applying cleaning steps..."):
                    cleaned, log = apply_operations(df, selected)
                if cleaned.empty:
                    st.error("These steps would remove every row, so they were not applied. Choose a different strategy.")
                else:
                    state.update_df(cleaned, log)
                    st.toast(f"Applied {len(log)} step(s): {len(df):,} → {len(cleaned):,} rows", icon=":material/check_circle:")
                    st.rerun()

    if st.session_state["cleaning_log"]:
        with ui.card("log"):
            ui.card_title("Cleaning history")
            for i, line in enumerate(st.session_state["cleaning_log"], 1):
                st.markdown(f"{i}. {line}")

# --------------------------------------------------------------------------- export
with tab_export:
    with ui.card("export"):
        ui.card_title("Download the dataset", f"{len(df):,} rows × {df.shape[1]} columns · "
                      f"{len(st.session_state['cleaning_log'])} cleaning step(s) applied")
        stem = Path(st.session_state["dataset_name"] or "dataset").stem
        c1, c2, c3 = st.columns(3)
        c1.download_button("Download CSV", to_csv_bytes(df), f"{stem}_cleaned.csv", "text/csv",
                           icon=":material/download:", type="primary", width="stretch")
        try:
            c2.download_button("Download Excel", to_excel_bytes(df), f"{stem}_cleaned.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               icon=":material/table_view:", width="stretch")
        except Exception as exc:
            c2.warning(f"Excel export unavailable: {exc}")
        log_text = "\n".join(st.session_state["cleaning_log"]) or "No cleaning steps applied."
        c3.download_button("Download cleaning log", log_text.encode("utf-8"), f"{stem}_cleaning_log.txt", "text/plain",
                           icon=":material/receipt_long:", width="stretch")
