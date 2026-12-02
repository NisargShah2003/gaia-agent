"""search: web search via the ddgs package (no API key), with retries across engines.

DuckDuckGo alone often answers "No results found" for quoted / site: queries. ddgs can use other
engines, so a failed query is retried on a few of them, and once with a simplified query.
"""
from __future__ import annotations

import re
import time

from .base import register

_BACKENDS = ("auto", "duckduckgo", "bing", "brave")


def simplify(query: str) -> str:
    """Drop quotes and site:/filetype: operators; keep the words."""
    q = re.sub(r"\b(?:site|filetype|inurl|intitle):\S+", " ", query)
    q = q.replace('"', " ")
    return re.sub(r"\s+", " ", q).strip()


def _attempts(query: str) -> list[tuple[str, str]]:
    plan = [(query, b) for b in _BACKENDS]
    simple = simplify(query)
    if simple and simple != query:
        plan.append((simple, "auto"))
    return plan


@register(
    "search",
    'Web search. args: {"query": "...", "max_results": 5}. Returns title, URL and a snippet '
    "for each result. Follow up with fetch_page on the best URL when a snippet is not enough.",
    cache=True,
)
def search(ctx: dict, query: str, max_results: int = 5) -> str:
    from ddgs import DDGS  # imported lazily so the rest of the app works without it

    n = max(1, min(int(max_results), 8))
    errors: list[str] = []
    for i, (q, backend) in enumerate(_attempts(query)):
        if i:
            time.sleep(min(0.5 * i, 2.0))
        try:
            results = DDGS().text(q, max_results=n, backend=backend)
        except Exception as e:  # noqa: BLE001 - ddgs raises its own exception types
            errors.append(f"{backend}: {type(e).__name__}")
            continue
        if results:
            return "\n\n".join(
                f"{k}. {r.get('title', '')}\n   {r.get('href', '')}\n   {(r.get('body') or '')[:300]}"
                for k, r in enumerate(results, 1)
            )
        errors.append(f"{backend}: empty")
    return (f"ERROR: search found nothing after {len(errors)} attempts ({'; '.join(errors)}). "
            "Try fewer or different words, without quotes or site: operators.")
