"""Forgiving JSON extraction from LLM output.

Ported from the ChartQA project's parse_vlm_json: strip code fences, find the first
balanced {...}, and retry once after removing trailing commas.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional


_PROTOCOL_KEYS = {"thought", "action", "action_input", "args", "final_answer"}


def _normalise(obj: dict) -> dict:
    """Models often write the arguments next to "action" instead of inside "action_input":
    {"thought": "..", "action": "search", "query": ".."}. Move them, so the call is not lost."""
    if isinstance(obj.get("action"), str) and not (obj.get("action_input") or obj.get("args")):
        extra = {k: v for k, v in obj.items() if k not in _PROTOCOL_KEYS}
        if extra:
            obj = {**{k: v for k, v in obj.items() if k in _PROTOCOL_KEYS}, "action_input": extra}
    return obj


def parse_llm_json(raw: str) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    start = raw.find("{")
    if start == -1:
        return None

    depth, end, in_str, esc = 0, -1, False, False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        return None

    candidate = raw[start : end + 1]
    # also repair the typo  "action": "search": {...}  (seen from Gemini): the colon should be "action_input":
    repaired = re.sub(r'"action"\s*:\s*"([^"]+)"\s*:\s*\{', r'"action": "\1", "action_input": {', candidate)
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate),
                    re.sub(r",\s*([}\]])", r"\1", repaired)):
        try:
            obj = json.loads(attempt)
            return _normalise(obj) if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            continue
    return None
