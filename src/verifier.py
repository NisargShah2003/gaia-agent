"""Cheap rule-based sanity checks on a candidate answer (no LLM call, so no rate-limit cost).

Returns a list of problems; an empty list means the answer looks fine. The graph feeds the
problems back to the agent once, then moves on.
"""
from __future__ import annotations

import re

_GIVE_UP_RE = re.compile(
    r"\b(i (cannot|can't|could not|couldn't|am unable|do not know|don't know)|"
    r"unable to (determine|find|access)|not (enough|sufficient) information|as an ai)\b",
    re.I,
)


def check_answer(question: str, answer: str) -> list[str]:
    problems: list[str] = []
    a = (answer or "").strip()
    q = question.lower()

    if not a:
        return ["The answer is empty."]
    if _GIVE_UP_RE.search(a):
        problems.append("The answer is a refusal / 'cannot determine'. Give your best concrete answer.")
    if len(a) > 200:
        problems.append("The answer is too long. Give only the final value, not an explanation.")
    if re.match(r"^\s*how many\b", q) and not re.search(r"\d", a) and not re.search(
        r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten)\b", a, re.I
    ):
        problems.append("The question asks 'how many' but the answer has no number.")
    if "comma separated" in q or "comma-separated" in q:
        if "," not in a and " " in a:
            problems.append("The question wants a comma-separated list.")
    return problems
