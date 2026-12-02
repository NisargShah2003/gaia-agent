"""Tool-layer robustness: invented/missing arguments, search retries, links, PDFs, HTTP errors."""
import sys
import types

import pytest
import requests
from src import config, tools
from src.tools import search as search_mod, webpage


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(search_mod.time, "sleep", lambda s: None)


def _fake_ddgs(monkeypatch, behaviour):
    calls = []

    class FakeDDGS:
        def text(self, q, max_results=5, backend="auto"):
            calls.append((q, backend))
            return behaviour(q, backend, len(calls))

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    return calls


def test_unknown_arguments_are_dropped_not_fatal(monkeypatch):
    _fake_ddgs(monkeypatch, lambda q, b, n: [{"title": "T", "href": "https://t.org", "body": "x"}])
    out = tools.run_tool("search", {"query": "q", "topn": 10, "source": "news"}, {})
    assert "1. T" in out and "ignored unknown argument(s): topn, source" in out


def test_missing_required_argument_gives_a_usage_hint():
    out = tools.run_tool("search", {}, {})
    assert out.startswith("ERROR") and "query" in out and "Usage" in out
    out = tools.run_tool("fetch_page", {}, {})
    assert out.startswith("ERROR") and "url" in out


def test_search_retries_other_engines(monkeypatch):
    def behaviour(q, backend, n):
        if n < 3:
            raise RuntimeError("No results found.")
        return [{"title": "Found", "href": "https://f.org", "body": "b"}]
    calls = _fake_ddgs(monkeypatch, behaviour)
    out = tools.run_tool("search", {"query": "x"}, {})
    assert "1. Found" in out and len(calls) == 3 and calls[2][1] == "bing"


def test_search_last_attempt_simplifies_query_and_failure_is_not_cached(monkeypatch):
    calls = _fake_ddgs(monkeypatch, lambda q, b, n: [])
    q = 'site:universetoday.com "Carolyn Petersen" June 2023'
    out = tools.run_tool("search", {"query": q}, {})
    assert out.startswith("ERROR: search found nothing")
    assert calls[-1][0] == "Carolyn Petersen June 2023"
    n = len(calls)
    tools.run_tool("search", {"query": q}, {})
    assert len(calls) == 2 * n  # the error was not cached


class Resp:
    def __init__(self, text="", content=b"", ctype="text/html", status=200):
        self.text, self.content, self.headers, self.status_code = text, content, {"content-type": ctype}, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


PAGE = ('<html><body><p>Intro</p><a href="/paper.pdf">The paper (arXiv)</a> '
        '<a href="https://other.org/x">Other</a><a href="#top">top</a></body></html>')


def test_fetch_page_lists_links_with_absolute_urls(monkeypatch):
    monkeypatch.setattr(webpage.requests, "get", lambda *a, **k: Resp(PAGE))
    out = tools.run_tool("fetch_page", {"url": "https://site.org/a/b", "links": "paper"}, {})
    assert "The paper (arXiv) -> https://site.org/paper.pdf" in out and "other.org" not in out
    out = tools.run_tool("fetch_page", {"url": "https://site.org/a/b", "links": "all"}, {})
    assert "other.org" in out and "#top" not in out


def test_fetch_page_reads_pdfs(monkeypatch):
    monkeypatch.setattr(webpage.requests, "get",
                        lambda *a, **k: Resp(content=b"%PDF-1.4 ...", ctype="application/pdf"))
    monkeypatch.setattr(webpage, "_pdf_text", lambda data: "[page 1]\nAcknowledgments: award 123")
    out = tools.run_tool("fetch_page", {"url": "https://x.org/p.pdf", "find": "award"}, {})
    assert "award 123" in out


def test_fetch_page_http_error_is_a_hint_not_a_crash(monkeypatch):
    monkeypatch.setattr(webpage.requests, "get", lambda *a, **k: Resp(status=403))
    out = tools.run_tool("fetch_page", {"url": "https://www.baseball-reference.com/x"}, {})
    assert out.startswith("ERROR: HTTP 403") and "different source" in out
