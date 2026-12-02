"""All settings in one place. Everything can be overridden from .env / Space secrets."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

CACHE_DIR = ROOT / "cache"
LOGS_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"
for _d in (CACHE_DIR, LOGS_DIR, DATA_DIR):
    _d.mkdir(exist_ok=True)


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


# --- scoring API (taken from the course template; confirm against your Space's app.py) ---
SCORING_API_URL = os.getenv(
    "SCORING_API_URL", "https://agents-course-unit4-scoring.hf.space"
).rstrip("/")

# --- LLM providers ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_CHAIN = [
    s.strip()
    for s in os.getenv(
        "LLM_CHAIN",
        "gemini:gemini-3.8-flash,groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite",
    ).split(",")
    if s.strip()
]
MIN_INTERVAL_S = {
    "gemini": _float("GEMINI_MIN_INTERVAL_S", 6),
    "groq": _float("GROQ_MIN_INTERVAL_S", 3),
}

# --- retry / backoff ---
MAX_RETRIES = _int("MAX_RETRIES", 4)
BACKOFF_BASE_S = _float("BACKOFF_BASE_S", 2.0)
# If a provider asks us to wait longer than this, give up on it and fail over instead.
MAX_BACKOFF_WAIT_S = _float("MAX_BACKOFF_WAIT_S", 60)
HTTP_TIMEOUT_S = _float("HTTP_TIMEOUT_S", 60)

# Reasoning models spend part of the output budget on hidden thinking, so give them room.
AGENT_MAX_TOKENS = _int("AGENT_MAX_TOKENS", 4096)
# gpt-oss on Groq: "low" | "medium" | "high" ("" = don't send the parameter)
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")

# Forcing JSON mime type on Gemini can trigger MALFORMED_FUNCTION_CALL with tool-like prompts.
GEMINI_JSON_MODE = os.getenv("GEMINI_JSON_MODE", "0") == "1"

# --- agent limits ---
MAX_STEPS = _int("MAX_STEPS", 12)
MAX_ANSWER_ATTEMPTS = _int("MAX_ANSWER_ATTEMPTS", 2)
MAX_TOOL_CHARS = _int("MAX_TOOL_CHARS", 3000)
PY_TIMEOUT_S = _float("PY_TIMEOUT_S", 20)
FREE_RETRIES = _int("FREE_RETRIES", 2)

USE_CACHE = os.getenv("USE_CACHE", "1") == "1"
