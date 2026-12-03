"""Page 3 - Conversational AI data analyst (Groq + controlled query layer)."""
from datetime import datetime

import streamlit as st

from modules import state, ui
from modules.ai_analyst import AIAnalystError, GroqAnalyst, build_context
from modules.config import GROQ_MODEL, get_groq_api_key
from modules.query_engine import run_queries
from modules.visualization import chart_for_result

ui.page_header("AI Data Analyst", "Ask questions in plain English. Answers are computed from your data, never guessed.",
               "Ask your data", "chat", ui.dataset_chip())
ui.require_data("the AI Data Analyst")

df = state.get_df()
roles = state.get_roles()
history: list[dict] = st.session_state["chat_history"]
api_key = get_groq_api_key(st.session_state.get("groq_key_override"))

# --------------------------------------------------------------------------- API key
if not api_key:
    with ui.card("apikey"):
        ui.card_title("Connect the Groq API", "The AI analyst needs a Groq API key. Get a free key at console.groq.com/keys.")
        st.markdown("Recommended: add `GROQ_API_KEY=...` to a `.env` file in the project folder (or to "
                    "`.streamlit/secrets.toml` when deploying) and restart the app. You can also paste a key below - it is "
                    "kept only in this browser session and never written to disk.")
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        key_input = c1.text_input("Groq API key", type="password", placeholder="gsk_...")
        if c2.button("Connect", type="primary", width="stretch", disabled=not key_input):
            try:
                with st.spinner("Checking the key..."):
                    GroqAnalyst(key_input.strip()).test_connection()
                st.session_state["groq_key_override"] = key_input.strip()
                st.toast("Groq connected", icon=":material/check_circle:")
                st.rerun()
            except AIAnalystError as exc:
                st.error(str(exc))
    st.stop()

# --------------------------------------------------------------------------- toolbar
c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="center")
c1.html(f'{ui.badge("Model: " + GROQ_MODEL, "info")} &nbsp; {ui.badge("Raw rows are never sent to the AI", "ok")}')
if history:
    transcript = "\n\n".join(f"**{'You' if m['role'] == 'user' else 'DataInsight AI'}:** {m['content']}" for m in history)
    c2.download_button("Export chat", transcript.encode("utf-8"), f"chat_{datetime.now():%Y%m%d_%H%M}.md", "text/markdown",
                       icon=":material/download:", width="stretch")
    if c3.button("Clear chat", icon=":material/delete_sweep:", width="stretch"):
        st.session_state["chat_history"] = []
        st.rerun()


def render_results(results: list[dict], msg_idx: int) -> None:
    charts = 0
    for j, r in enumerate(results):
        if r.get("error") or charts >= 2:
            continue
        fig = chart_for_result(r["data"], r["chart"], r["title"])
        if fig is not None:
            ui.plot(fig, key=f"chat_fig_{msg_idx}_{j}")
            charts += 1
    with st.expander("How this was calculated", icon=":material/calculate:"):
        if not results:
            st.caption("No calculations were needed or possible for this question.")
        for r in results:
            st.markdown(f"**{r['title']}** · `{r['spec'].get('operation', '?')}`")
            if r.get("error"):
                st.warning(r["error"])
            for w in r.get("warnings", []):
                st.caption(f"⚠️ {w}")
            if r.get("sql"):
                st.code(r["sql"], language="sql")
            if r["data"] is not None and not r["data"].empty:
                st.dataframe(r["data"].head(50), hide_index=True, width="stretch")


# --------------------------------------------------------------------------- conversation
if not history:
    with ui.card("welcome"):
        ui.card_title("What would you like to know?", "Try one of these, or type your own question below.")
        suggestions = ["What is the total revenue?", "Which product has the highest sales?", "Which region performs best?",
                       "What are the major trends in this dataset?", "Are there any unusual patterns?",
                       "What recommendations can you provide?"]
        if not roles.get("revenue"):
            suggestions = ["Give me an overview of this dataset", "Which columns have the most variation?",
                           "Are there any unusual patterns?", "What are the major trends in this dataset?",
                           "How are the numeric columns correlated?", "What recommendations can you provide?"]

        def _pick_suggestion() -> None:
            st.session_state["pending_q"] = st.session_state["suggest_pills"]
            st.session_state["suggest_pills"] = None

        st.pills("Suggestions", suggestions, label_visibility="collapsed", key="suggest_pills", on_change=_pick_suggestion)

for i, msg in enumerate(history):
    avatar = ":material/person:" if msg["role"] == "user" else ":material/auto_awesome:"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and not msg.get("error"):
            render_results(msg.get("results", []), i)

prompt = st.chat_input("Ask a question about your data...")
question = prompt or st.session_state.pop("pending_q", None)

if question:
    question = question.strip()[:1000]
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    prior = list(history)
    history.append({"role": "user", "content": question})
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        try:
            with st.status("Analysing your data...", expanded=False) as status:
                analyst = GroqAnalyst(api_key)
                context = build_context(df, roles, st.session_state["dataset_name"], ui.currency())
                status.update(label="Planning the analysis...")
                plan = analyst.plan(question, context, prior)
                status.update(label=f"Running {len(plan['queries'])} validated calculation(s)...")
                results = run_queries(df, roles, plan["queries"]) if plan["queries"] else []
                status.update(label="Writing the answer...")
                answer = analyst.answer(question, plan, results, context, prior)
                status.update(label="Done", state="complete")
            stored = [{"title": r.title, "spec": r.spec, "sql": r.sql, "chart": r.chart, "data": r.data,
                       "error": r.error, "warnings": r.warnings} for r in results]
            history.append({"role": "assistant", "content": answer, "results": stored, "plan": plan})
        except AIAnalystError as exc:
            history.append({"role": "assistant", "content": f"⚠️ {exc}", "error": True})
        except Exception as exc:  # keep the chat usable on unexpected failures
            history.append({"role": "assistant", "content": f"⚠️ Something went wrong while analysing: {exc}", "error": True})
    st.session_state["chat_history"] = history
    st.rerun()
