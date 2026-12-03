"""Groq-powered AI data analyst.

Flow for every question:
  1. PLAN    - the LLM sees only the dataset *schema* (column names, types,
               aggregated stats, top category values) and returns a JSON plan
               of query specs.
  2. EXECUTE - modules.query_engine validates and runs each spec locally.
  3. ANSWER  - the LLM receives only the computed results and writes a
               business-friendly answer, instructed to use those numbers only.
The raw dataset is never sent to the LLM.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from modules.config import GROQ_MODEL
from modules.data_profiler import schema_summary
from modules.query_engine import MAX_QUERIES, QueryResult, run_queries

MAX_QUESTION_CHARS = 1000
MAX_RESULT_CHARS = 14000
HISTORY_TURNS = 4

PLANNER_PROMPT = """You are the query planner for a data-analytics assistant.
You cannot see the raw data. You can only request computations from a safe query engine.
Given the dataset schema and the user's question, return a JSON object:

{
  "answerable": true | false,
  "reason": "<if not answerable: what information is missing from the dataset>",
  "queries": [ <up to 4 query specs> ]
}

Query spec operations (use exact column names from the schema):
- {"operation":"aggregate","metric":"<numeric column or null for row count>","agg":"sum|mean|median|min|max|count|count_distinct",
   "group_by":["<column>", ...max 2],"time_grain":"day|week|month|quarter|year|null","filters":[...],
   "order":"desc|asc","limit":10,"chart":"bar|line|pie|table|none"}
  * Totals: no group_by. Rankings ("which X has the highest Y"): group_by X, order desc, small limit.
  * Over time: set time_grain (uses the date column automatically), chart "line".
  * count_distinct counts unique values of "metric" (e.g. distinct orders or customers).
- {"operation":"describe","column":"<column>","filters":[...]}  - distribution / summary of one column
- {"operation":"correlation","columns":["<numeric>", ...]}    - relationships between numeric columns
- {"operation":"trend","metric":"<numeric or null>","agg":"sum|mean","time_grain":"month|...","filters":[...]} - growth, direction, best/worst periods
- {"operation":"forecast","metric":"<numeric>","time_grain":"month|week|quarter|day","horizon":6} - future predictions
- {"operation":"anomalies","columns":["<numeric>", ...]}    - unusual records (Isolation Forest)
- {"operation":"overview"}  - KPIs + computed insights; use for broad questions, summaries and recommendations

Filters: {"column":"<column>","op":"=|!=|>|>=|<|<=|in|not in|contains|between","value":<value or list>}
Use category values exactly as listed in top_values. Dates as "YYYY-MM-DD".

Rules:
- Only reference columns that exist in the schema. Never invent columns.
- If the question needs data the schema does not contain, set "answerable": false and explain in "reason" (queries may be empty).
- For follow-up questions, reuse context (columns, filters) from the previous turns.
- For "trends" use trend; for "unusual patterns" use anomalies; for "recommendations"/"summary" use overview plus 1-2 supporting aggregates.
- Prefer the role-mapped columns (role: revenue, profit, date, category, region, product...) when the user uses business terms.
- Return JSON only."""

ANSWER_PROMPT = """You are DataInsight AI, a senior business data analyst.
Answer the user's question using ONLY the computed results provided in RESULTS (JSON).

Strict rules:
- Every number you state must come from RESULTS (you may round it, and you may compute simple percentages or differences from those numbers). Never invent or estimate statistics.
- If RESULTS contain errors, are empty, or do not fully answer the question, say clearly what could not be determined and why (e.g. the dataset lacks a needed column).
- If a filter value was "not found", say so.
- Mention the scope (e.g. filters, time period) when relevant.
- Explain in simple business language for a non-technical reader. Use the currency symbol given.
- Format: a direct one- or two-sentence answer first, then 2-5 short bullet points with supporting evidence, then (only when useful) one actionable recommendation labelled "**Recommendation:**".
- Keep it under 220 words unless the user asks for detail. Use Markdown. Do not mention JSON, queries, or internal tools."""

RECOMMEND_PROMPT = """You are a senior business analyst writing the recommendations section of a report.
Using ONLY the facts in CONTEXT (JSON), write 4-6 concise, actionable business recommendations.
Each recommendation must be grounded in a specific number from CONTEXT. Do not invent figures.
If the data is not sales data, adapt recommendations to what the data represents.
Return JSON: {"recommendations":[{"title":"<max 8 words>","detail":"<1-2 sentences citing the supporting figure>"}]}"""


class AIAnalystError(Exception):
    """User-facing error from the AI layer."""


@dataclass
class AnalystResponse:
    answer: str
    results: list[QueryResult] = field(default_factory=list)
    plan: dict[str, Any] = field(default_factory=dict)


def _json_default(o: Any) -> Any:
    if isinstance(o, (pd.Timestamp,)):
        return o.strftime("%Y-%m-%d")
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _dumps(obj: Any, limit: int | None = None) -> str:
    text = json.dumps(obj, default=_json_default, ensure_ascii=False)
    if limit and len(text) > limit:
        text = text[:limit] + "... [truncated]"
    return text


class GroqAnalyst:
    def __init__(self, api_key: str, model: str | None = None):
        if not api_key:
            raise AIAnalystError("No Groq API key configured.")
        from groq import Groq

        self.client = Groq(api_key=api_key, timeout=60.0, max_retries=2)
        self.model = model or GROQ_MODEL

    # ------------------------------------------------------------------ transport
    def _chat(self, messages: list[dict[str, str]], json_mode: bool = False, temperature: float = 0.1,
              max_tokens: int = 1200) -> str:
        import groq

        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature,
                                  "max_tokens": max_tokens}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except groq.AuthenticationError as exc:
            raise AIAnalystError("The Groq API key was rejected. Check GROQ_API_KEY.") from exc
        except groq.RateLimitError as exc:
            raise AIAnalystError("Groq rate limit reached. Please wait a moment and try again.") from exc
        except (groq.APIConnectionError, groq.APITimeoutError) as exc:
            raise AIAnalystError("Could not reach the Groq API. Check your internet connection.") from exc
        except groq.NotFoundError as exc:
            raise AIAnalystError(f"Model '{self.model}' is not available on Groq. Set GROQ_MODEL to a current model.") from exc
        except groq.BadRequestError as exc:
            msg = str(exc)
            if "decommissioned" in msg or ("model" in msg.lower() and "not" in msg.lower()):
                raise AIAnalystError(f"Model '{self.model}' is not available on Groq. Set GROQ_MODEL to a current model.") from exc
            raise AIAnalystError(f"Groq rejected the request: {msg[:300]}") from exc
        except groq.APIStatusError as exc:
            raise AIAnalystError(f"Groq API error ({exc.status_code}). Please try again.") from exc
        return resp.choices[0].message.content or ""

    def _chat_json(self, messages: list[dict[str, str]], max_tokens: int = 1200) -> dict[str, Any]:
        for attempt in range(2):
            raw = self._chat(messages, json_mode=True, max_tokens=max_tokens)
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
            messages = messages + [{"role": "assistant", "content": raw},
                                   {"role": "user", "content": "That was not a valid JSON object. Return valid JSON only."}]
        raise AIAnalystError("The AI returned an invalid response. Please rephrase your question.")

    def test_connection(self) -> bool:
        self._chat([{"role": "user", "content": "Reply with OK."}], max_tokens=5)
        return True

    # ------------------------------------------------------------------ steps
    def _history_messages(self, history: list[dict[str, Any]], include_plans: bool) -> list[dict[str, str]]:
        msgs = []
        for turn in history[-HISTORY_TURNS * 2:]:
            if turn["role"] == "user":
                msgs.append({"role": "user", "content": turn["content"][:MAX_QUESTION_CHARS]})
            else:
                content = turn.get("content", "")[:800]
                if include_plans and turn.get("plan"):
                    content = f"[previous plan: {_dumps(turn['plan'].get('queries', []), 1500)}]\n{content}"
                msgs.append({"role": "assistant", "content": content})
        return msgs

    def plan(self, question: str, context: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        messages = [{"role": "system", "content": PLANNER_PROMPT},
                    {"role": "system", "content": "DATASET SCHEMA (JSON):\n" + _dumps(context, 12000)}]
        messages += self._history_messages(history, include_plans=True)
        messages.append({"role": "user", "content": question})
        plan = self._chat_json(messages)
        queries = plan.get("queries") or []
        plan["queries"] = [q for q in queries if isinstance(q, dict)][:MAX_QUERIES]
        return plan

    def answer(self, question: str, plan: dict[str, Any], results: list[QueryResult], context: dict[str, Any],
               history: list[dict[str, Any]]) -> str:
        payload = {
            "dataset": {"name": context.get("dataset_name"), "rows": context.get("rows"),
                        "currency_symbol": context.get("currency", "$")},
            "planner": {"answerable": plan.get("answerable", True), "reason": plan.get("reason")},
            "results": [{"title": r.title, "operation": r.spec.get("operation"), "error": r.error,
                         "warnings": r.warnings, "result": r.summary} for r in results],
        }
        if not plan.get("answerable", True):
            payload["available_columns"] = [c["name"] for c in context.get("columns", [])]
        messages = [{"role": "system", "content": ANSWER_PROMPT}]
        messages += self._history_messages(history, include_plans=False)
        messages.append({"role": "user", "content": f"QUESTION: {question}\n\nRESULTS:\n{_dumps(payload, MAX_RESULT_CHARS)}"})
        return self._chat(messages, temperature=0.2, max_tokens=900).strip()

    # ------------------------------------------------------------------ public API
    def ask(self, question: str, df: pd.DataFrame, roles: dict[str, str | None], history: list[dict[str, Any]],
            dataset_name: str = "dataset", currency: str = "$") -> AnalystResponse:
        question = (question or "").strip()[:MAX_QUESTION_CHARS]
        if not question:
            raise AIAnalystError("Please enter a question.")
        context = build_context(df, roles, dataset_name, currency)
        plan = self.plan(question, context, history)
        results = run_queries(df, roles, plan["queries"]) if plan["queries"] else []
        answer = self.answer(question, plan, results, context, history)
        return AnalystResponse(answer, results, plan)

    def recommendations(self, report_context: dict[str, Any]) -> list[dict[str, str]]:
        data = self._chat_json([{"role": "system", "content": RECOMMEND_PROMPT},
                                {"role": "user", "content": "CONTEXT:\n" + _dumps(report_context, MAX_RESULT_CHARS)}],
                               max_tokens=1000)
        recs = data.get("recommendations") or []
        return [{"title": str(r.get("title", ""))[:80], "detail": str(r.get("detail", ""))[:400]}
                for r in recs if isinstance(r, dict)][:6]


def build_context(df: pd.DataFrame, roles: dict[str, str | None], dataset_name: str, currency: str = "$") -> dict[str, Any]:
    """Aggregated schema context - no raw rows are included."""
    date_col = roles.get("date")
    ctx: dict[str, Any] = {
        "dataset_name": dataset_name,
        "rows": len(df),
        "currency": currency,
        "roles": {k: v for k, v in roles.items() if v},
        "columns": schema_summary(df, roles),
    }
    if date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]) and df[date_col].notna().any():
        ctx["date_range"] = [str(df[date_col].min().date()), str(df[date_col].max().date())]
    return ctx
