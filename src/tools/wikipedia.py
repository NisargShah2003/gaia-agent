"""wikipedia: search for pages, or read one (tables included) via the MediaWiki API."""
from __future__ import annotations

import calendar
import re

import requests

from .. import config
from .base import register
from .textutil import html_to_text, window

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "gaia-agent/0.1 (Hugging Face Agents Course project)"}


def _get(params: dict) -> dict:
    r = requests.get(API, params={**params, "format": "json"}, headers=HEADERS, timeout=config.HTTP_TIMEOUT_S)
    r.raise_for_status()
    return r.json()


def search_titles(query: str, n: int = 5) -> list[dict]:
    data = _get({"action": "query", "list": "search", "srsearch": query, "srlimit": n})
    return data.get("query", {}).get("search", [])


def page_text(title: str) -> tuple[str, str]:
    data = _get({"action": "parse", "page": title, "prop": "text", "redirects": 1, "formatversion": 2})
    if "error" in data:
        raise ValueError(data["error"].get("info", "page not found"))
    p = data["parse"]
    return p["title"], html_to_text(p["text"])


def _end_of_period(as_of: str) -> str:
    """'2023' / '2023-07' / '2023-07-31' -> the last second of that year / month / day (ISO, UTC)."""
    m = re.fullmatch(r"\s*(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?\s*", str(as_of))
    if not m:
        raise ValueError(f"as_of must look like 2023, 2023-07 or 2023-07-31, got {as_of!r}")
    y, mo, d = int(m.group(1)), int(m.group(2) or 12), m.group(3)
    if not 1 <= mo <= 12:
        raise ValueError(f"bad month in as_of {as_of!r}")
    day = int(d) if d else calendar.monthrange(y, mo)[1]
    return f"{y:04d}-{mo:02d}-{day:02d}T23:59:59Z"


def page_text_as_of(title: str, as_of: str) -> tuple[str, str, str]:
    """The page as it was at the end of `as_of`: (title, text, timestamp of that revision)."""
    ts = _end_of_period(as_of)
    data = _get({"action": "query", "prop": "revisions", "titles": title, "rvlimit": 1, "rvstart": ts,
                 "rvdir": "older", "rvprop": "ids|timestamp", "redirects": 1, "formatversion": 2})
    pages = data.get("query", {}).get("pages", [])
    revs = (pages[0].get("revisions") if pages else None) or []
    if not revs:
        raise ValueError(f"no revision of {title!r} on or before {ts[:10]} (page missing or created later)")
    rev = revs[0]
    parsed = _get({"action": "parse", "oldid": rev["revid"], "prop": "text", "formatversion": 2})
    if "error" in parsed:
        raise ValueError(parsed["error"].get("info", "revision not found"))
    p = parsed["parse"]
    return p["title"], html_to_text(p["text"]), str(rev.get("timestamp", ts))[:10]


@register(
    "wikipedia",
    'English Wikipedia. Two modes. (1) Find pages: {"query": "Mercedes Sosa discography"} -> titles + snippets. '
    '(2) Read a page: {"title": "Mercedes Sosa", "section": "Studio albums"} returns everything under that '
    "heading, tables included as 'a | b | c' rows (best way to read a table). If you do not know the heading, "
    'omit section and use {"find": "keyword"} (matching lines only) or {"start": 3000} to page forward. For questions that say "as of <date>" add "as_of": "2023-07" '
    '(or 2023-07-31, or 2023) with a title to read the page as it was then; without it you get today\'s version.',
    cache=True,
)
def wikipedia(ctx: dict, query: str | None = None, title: str | None = None,
              find: str | None = None, start: int = 0, section: str | None = None,
              as_of: str | None = None) -> str:
    if title:
        if as_of:
            real, text, rev_date = page_text_as_of(title, as_of)
            label = f"{real} (revision from {rev_date})"
        else:
            real, text = page_text(title)
            label = real
        return window(text, start=start, find=find, section=section).replace("[", f"[{label}: ", 1)
    if not query:
        return "ERROR: give either query (to search) or title (to read a page)."
    hits = search_titles(query)
    if not hits:
        return "No results."
    lines = []
    for h in hits:
        snippet = html_to_text(h.get("snippet", ""))
        lines.append(f"- {h['title']}: {snippet}")
    out = "Top results (read one with {\"title\": ...}):\n" + "\n".join(lines)
    year = re.search(r"\b(?:19|20)\d{2}\b", query)
    if year and int(year.group(0)) >= 2002:  # Wikipedia started in 2001; older years can't have a revision
        out += (f"\nTip: pages show today's version. For how a page looked in {year.group(0)}, read it with "
                f'{{"title": "<exact title>", "as_of": "{year.group(0)}"}}.')
    return out
