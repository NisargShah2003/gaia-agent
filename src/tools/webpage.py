"""fetch_page: download a URL and return readable text (paged / keyword-filtered), or its links."""
from __future__ import annotations

import io

import requests

from .. import config
from .base import register
from .textutil import extract_links, html_to_text, window

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; gaia-agent/0.1; course project)"}


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join(f"[page {i}]\n{(pg.extract_text() or '').strip()}" for i, pg in enumerate(reader.pages, 1))


@register(
    "fetch_page",
    'Download a web page or PDF and read it as text. args: {"url": "https://...", "find": "optional '
    'keyword(s) separated by |", "section": "optional heading name", "start": 0, "links": "optional '
    'keyword(s), or all"}. section returns the text under that heading (tables as rows); find returns '
    "matching lines; start pages forward; links lists the page's hyperlinks (use it to find the URL of "
    "a paper or source that an article mentions).",
    cache=True,
)
def fetch_page(ctx: dict, url: str, find: str | None = None, start: int = 0,
               section: str | None = None, links: str | None = None) -> str:
    if not url.lower().startswith(("http://", "https://")):
        return "ERROR: url must start with http:// or https://"
    try:
        r = requests.get(url, headers=HEADERS, timeout=config.HTTP_TIMEOUT_S)
        r.raise_for_status()
    except requests.HTTPError as e:
        code = getattr(e.response, "status_code", "?")
        return (f"ERROR: HTTP {code} for {url}. The site refuses automated access or the page does not "
                "exist. Try a different source: another site from a search, the Wikipedia article, or "
                "a search for the exact figure.")
    ctype = r.headers.get("content-type", "").lower()
    content = getattr(r, "content", b"") or b""
    if "pdf" in ctype or url.lower().split("?")[0].endswith(".pdf") or content[:5] == b"%PDF-":
        try:
            text = _pdf_text(content)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: could not read this PDF: {type(e).__name__}: {e}"
        return window(text, start=start, find=find, section=None)
    is_html = "html" in ctype or r.text.lstrip().startswith("<")
    if links and is_html:
        return extract_links(r.text, url, None if str(links).lower() in ("true", "all", "1") else str(links))
    text = html_to_text(r.text) if is_html else r.text
    return window(text, start=start, find=find, section=section)
