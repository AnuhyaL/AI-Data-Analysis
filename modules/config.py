"""Application-wide constants and secret resolution."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
SAMPLE_DATA_PATH = ROOT_DIR / "sample_data" / "sample_superstore.csv"

load_dotenv(ROOT_DIR / ".env")

APP_NAME = "DataInsight AI"
TAGLINE = "Turn Raw Data Into Intelligent Decisions."

# Upload limits
MAX_FILE_MB = 50
MAX_ROWS = 1_000_000
ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")

# Groq / LLM
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)

# Brand colours (kept in sync with assets/styles.css)
PRIMARY = "#4F46E5"
PRIMARY_DARK = "#3730A3"
ACCENT = "#7C3AED"
LAVENDER = "#F5F3FF"
TEXT = "#1E1B4B"
MUTED = "#6B7280"
GOOD = "#15803D"
BAD = "#B91C1C"

# Categorical order validated for colour-vision deficiency (adjacent pairs) -
# brand indigo first. Never cycle: series beyond 8 are folded into "Other".
CATEGORICAL = [
    "#4F46E5", "#EB6834", "#1BAF7A", "#EDA100",
    "#E87BA4", "#008300", "#2A78D6", "#E34948",
]
# Single-hue sequential ramp (indigo, light -> dark) for heatmaps
SEQUENTIAL = ["#EEF2FF", "#C7D2FE", "#A5B4FC", "#818CF8", "#6366F1", "#4F46E5", "#4338CA", "#312E81"]
ANOMALY = "#D03B3B"


def get_groq_api_key(session_key: str | None = None) -> str | None:
    """Resolve the Groq key: session override > environment/.env > Streamlit secrets."""
    if session_key:
        return session_key.strip() or None
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key.strip()
    try:
        import streamlit as st

        return str(st.secrets["GROQ_API_KEY"]).strip() or None
    except Exception:
        return None
