"""Final answer clean-up for exact-match scoring.

Deliberately gentle. The ChartQA clean_pred stripped units and kept only numbers, which is
right for relaxed chart accuracy and wrong here: GAIA answers are often words. So this only
removes things that are *never* part of a correct answer.
"""
from __future__ import annotations

import re

_PREFIX_RE = re.compile(r"^\s*(final answer|answer)\s*[:\-]\s*", re.I)
_NUM_WITH_COMMAS_RE = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")


_WANTS_DECIMALS_RE = re.compile(r"decimal|\bcents\b|\d+\.0+\b", re.I)


def format_answer(raw: str, question: str | None = None) -> str:
    """`question` is optional; it only tells us whether trailing zeros ("89706.00") are wanted."""
    if raw is None:
        return ""
    s = str(raw).strip()
    s = _PREFIX_RE.sub("", s)

    # surrounding quotes / backticks
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        s = s[1:-1].strip()

    # a single trailing period ("Paris.", "1,200.") -- sentence punctuation, never part of an answer
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].rstrip()

    # 1,234,567 -> 1234567
    if _NUM_WITH_COMMAS_RE.match(s):
        s = s.replace(",", "")

    # 12.0 -> 12
    if re.fullmatch(r"-?\d+\.0+", s) and not _WANTS_DECIMALS_RE.search(question or ""):
        s = s.split(".")[0]

    # collapse internal runs of whitespace/newlines
    s = re.sub(r"\s*\n\s*", " ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()
