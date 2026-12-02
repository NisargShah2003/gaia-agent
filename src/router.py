"""Regex-first question router.

Same idea as the ChartQA router (deterministic, zero latency, no LLM call), but the
categories are about *what the question needs*, not which arithmetic op it asks for.
The category picks which tools the agent is allowed to see, which keeps prompts small.

Confidence is "high" when a hard signal fired (an attachment type, a YouTube URL) and
"low" when we only fell through to the default; low confidence widens the toolset.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

EXT_TO_CATEGORY = {
    **{e: "file_table" for e in (".xlsx", ".xls", ".csv", ".tsv")},
    **{e: "file_doc" for e in (".pdf", ".docx", ".txt", ".md", ".json", ".pptx")},
    **{e: "file_code" for e in (".py", ".js", ".java", ".cpp")},
    **{e: "file_image" for e in (".png", ".jpg", ".jpeg", ".gif", ".webp")},
    **{e: "file_audio" for e in (".mp3", ".wav", ".m4a", ".ogg", ".flac")},
}

# Which tools each category may use. Tools that are not implemented yet are simply
# ignored by the graph (it intersects this list with the live tool registry).
TOOLS_BY_CATEGORY = {
    "file_table": ["read_file", "python", "calculator"],
    "file_doc": ["read_file", "python", "calculator"],
    "file_code": ["read_file", "python", "calculator"],
    "file_image": ["describe_image", "calculator", "search", "wikipedia"],
    "file_audio": ["transcribe_audio", "calculator"],
    "youtube": ["youtube_transcript", "describe_video", "search", "fetch_page", "calculator"],
    "web_url": ["fetch_page", "search", "wikipedia", "calculator", "python"],
    "reasoning": ["calculator", "python"],
    "web": ["search", "wikipedia", "fetch_page", "calculator", "python"],
}

_YOUTUBE_RE = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/)[\w-]{6,}", re.I)
_URL_RE = re.compile(r"https?://\S+", re.I)
_REASONING_RE = re.compile(
    r"\b(commutative|associative|truth table|binary operation|given the table|"
    r"logic puzzle|set s\b)\b",
    re.I,
)
_COMMON_WORDS = {"the", "and", "you", "if", "of", "to", "is", "in", "that", "this", "what", "are"}


@dataclass
class Route:
    category: str
    confidence: str
    allowed_tools: list[str]
    reasons: list[str] = field(default_factory=list)
    question: str = ""  # possibly normalised question text

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _english_score(text: str) -> int:
    return sum(w in _COMMON_WORDS for w in re.findall(r"[a-z]+", text.lower()))


def normalize_question(question: str) -> tuple[str, Optional[str]]:
    """Generic pre-processing. If the text only makes sense backwards (some GAIA
    questions are written in reverse), flip it. Returns (text, note_or_None)."""
    q = question.strip()
    rev = q[::-1]
    if _english_score(rev) >= _english_score(q) + 3:
        return rev, "question text was reversed; flipped it"
    return q, None


def route_question(question: str, file_name: Optional[str] = None) -> Route:
    q, note = normalize_question(question)
    reasons = [note] if note else []

    ext = Path(file_name).suffix.lower() if file_name else ""
    if ext:
        cat = EXT_TO_CATEGORY.get(ext)
        if cat:
            reasons.append(f"attachment extension {ext}")
            return Route(cat, "high", TOOLS_BY_CATEGORY[cat], reasons, q)
        reasons.append(f"unknown attachment extension {ext}")
        return Route("file_doc", "low", TOOLS_BY_CATEGORY["file_doc"], reasons, q)

    if _YOUTUBE_RE.search(q):
        reasons.append("YouTube URL in question")
        return Route("youtube", "high", TOOLS_BY_CATEGORY["youtube"], reasons, q)

    if _URL_RE.search(q):
        reasons.append("URL in question")
        return Route("web_url", "high", TOOLS_BY_CATEGORY["web_url"], reasons, q)

    if _REASONING_RE.search(q):
        reasons.append("pure-reasoning keywords")
        return Route("reasoning", "low", TOOLS_BY_CATEGORY["reasoning"], reasons, q)

    reasons.append("no hard signal; defaulting to web lookup")
    return Route("web", "low", TOOLS_BY_CATEGORY["web"], reasons, q)
