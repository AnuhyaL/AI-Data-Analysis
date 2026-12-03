"""Per-session state helpers.

Streamlit's session_state is scoped to one browser session, so every user's
uploaded data, cleaning history and chat stay isolated from other users.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from modules.data_profiler import detect_column_roles, profile_dataset

DEFAULTS: dict[str, Any] = {
    "df": None,                 # working (possibly cleaned) dataset
    "raw_df": None,             # dataset exactly as loaded
    "dataset_name": None,
    "roles": {},
    "load_notes": [],
    "cleaning_log": [],
    "data_version": 0,
    "chat_history": [],
    "currency": "$",
    "groq_key_override": None,
    "report_pdf": None,
}


def init() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (list, dict)) else value


def has_data() -> bool:
    df = st.session_state.get("df")
    return isinstance(df, pd.DataFrame) and not df.empty


def get_df() -> pd.DataFrame:
    return st.session_state["df"]


def get_roles() -> dict[str, str | None]:
    df = st.session_state.get("df")
    roles = st.session_state.get("roles") or {}
    # Drop mappings to columns that no longer exist (e.g. removed during cleaning)
    return {k: (v if df is not None and v in df.columns else None) for k, v in roles.items()}


def _bump() -> None:
    st.session_state["data_version"] += 1
    st.session_state["report_pdf"] = None
    st.session_state.pop("_profile_cache", None)


def set_dataset(df: pd.DataFrame, name: str, notes: list[str] | None = None) -> None:
    st.session_state["df"] = df
    st.session_state["raw_df"] = df.copy()
    st.session_state["dataset_name"] = name
    st.session_state["load_notes"] = notes or []
    st.session_state["roles"] = detect_column_roles(df)
    st.session_state["cleaning_log"] = []
    st.session_state["chat_history"] = []
    _bump()


def update_df(df: pd.DataFrame, log: list[str]) -> None:
    st.session_state["df"] = df
    st.session_state["cleaning_log"] = st.session_state["cleaning_log"] + log
    old = st.session_state.get("roles") or {}
    detected = detect_column_roles(df)
    # Keep user/previous mappings that are still valid; fill gaps (e.g. a column just converted to dates)
    st.session_state["roles"] = {k: (old.get(k) if old.get(k) in df.columns else detected.get(k)) for k in detected}
    _bump()


def reset_to_raw() -> None:
    raw = st.session_state.get("raw_df")
    if raw is not None:
        st.session_state["df"] = raw.copy()
        st.session_state["cleaning_log"] = []
        st.session_state["roles"] = detect_column_roles(raw)
        _bump()


def set_roles(roles: dict[str, str | None]) -> None:
    st.session_state["roles"] = roles
    _bump()


def clear() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value.copy() if isinstance(value, (list, dict)) else value
    st.session_state.pop("_profile_cache", None)


def get_profile() -> dict[str, Any]:
    """Profile of the working dataset, cached per data version."""
    version = st.session_state["data_version"]
    cache = st.session_state.get("_profile_cache")
    if not cache or cache[0] != version:
        cache = (version, profile_dataset(get_df(), get_roles()))
        st.session_state["_profile_cache"] = cache
    return cache[1]
