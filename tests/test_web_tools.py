"""Web tools tested offline with canned responses (no network)."""
import pytest
from src import config, tools
from src.tools import textutil, wikipedia as wiki, webpage

HTML = """<html><head><title>x</title><style>p{}</style></head><body>
<h2>Discography</h2><p>Studio albums<sup class="reference">[1]</sup> were many.</p>
<table><tr><th>Year</th><th>Title</th></tr>
<tr><td>2005</td><td>Album A</td></tr><tr><td>2007</td><td>Album B</td></tr></table>
<script>evil()</script></body></html>"""


class Resp:
    def __init__(self, text="", js=None, ctype="text/html"):
        self.text, self._js, self.headers = text, js, {"content-type": ctype}
    def raise_for_status(self): pass
    def json(self): return self._js


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)


def test_html_to_text_keeps_tables_drops_scripts_and_citations():
    t = textutil.html_to_text(HTML)
    assert "2005 | Album A" in t and "2007 | Album B" in t
    assert "evil" not in t and "[1]" not in t and "p{}" not in t


def test_window_find_and_paging():
    text = "\n".join(f"line {i}" for i in range(200))
    out = textutil.window(text, find="line 150")
    assert "line 150" in out and "line 10\n" not in out
    page = textutil.window(text, start=0, limit=400)
    assert "call again with start=" in page
    assert "no line contains" in textutil.window(text, find="zzz")


def test_fetch_page(monkeypatch):
    monkeypatch.setattr(webpage.requests, "get", lambda *a, **k: Resp(HTML))
    out = tools.run_tool("fetch_page", {"url": "https://x.org", "find": "2007"}, {})
    assert "Album B" in out
    assert tools.run_tool("fetch_page", {"url": "ftp://x"}, {}).startswith("ERROR")


def test_wikipedia_search_and_read(monkeypatch):
    def fake_get(url, params=None, **k):
        if params.get("list") == "search":
            return Resp(js={"query": {"search": [{"title": "Mercedes Sosa", "snippet": "Argentine <b>singer</b>"}]}})
        return Resp(js={"parse": {"title": "Mercedes Sosa", "text": HTML}})
    monkeypatch.setattr(wiki.requests, "get", fake_get)
    s = tools.run_tool("wikipedia", {"query": "sosa"}, {})
    assert "Mercedes Sosa: Argentine singer" in s
    r = tools.run_tool("wikipedia", {"title": "Mercedes Sosa", "find": "2005"}, {})
    assert "Album A" in r and "Mercedes Sosa" in r


def test_tool_results_are_cached_and_errors_are_not(monkeypatch):
    calls = {"n": 0}
    def fake_get(*a, **k):
        calls["n"] += 1
        return Resp(HTML)
    monkeypatch.setattr(webpage.requests, "get", fake_get)
    args = {"url": "https://cached.example"}
    tools.run_tool("fetch_page", args, {}); tools.run_tool("fetch_page", args, {})
    assert calls["n"] == 1                       # second call served from disk
    bad = {"url": "ftp://nope"}
    tools.run_tool("fetch_page", bad, {}); tools.run_tool("fetch_page", bad, {})
    assert calls["n"] == 1                       # error results are never stored


def test_search_formats_results(monkeypatch):
    import types, sys
    class FakeDDGS:
        def text(self, q, max_results=5, **kw):
            return [{"title": "T", "href": "https://t.org", "body": "snippet"}]
    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    out = tools.run_tool("search", {"query": "q"}, {})
    assert "1. T" in out and "https://t.org" in out


SECTIONED = """<h2>Discography</h2><p>Her records.</p>
<h3>Studio albums</h3><table><tr><th>Year</th><th>Title</th></tr>
<tr><td>2005</td><td>Album A</td></tr><tr><td>2007</td><td>Album B</td></tr></table>
<h3>EPs</h3><p>ep stuff</p><h2>Other</h2><p>other stuff</p>
<span class="mw-editsection">[edit | edit source]</span>"""


def test_section_returns_table_up_to_next_same_level_heading():
    t = textutil.html_to_text(SECTIONED)
    sec = textutil.section_text(t, "Studio albums")
    assert "2005 | Album A" in sec and "2007 | Album B" in sec
    assert "ep stuff" not in sec and "other stuff" not in sec


def test_parent_section_includes_children_but_not_siblings():
    t = textutil.html_to_text(SECTIONED)
    sec = textutil.section_text(t, "Discography")
    assert "Album A" in sec and "ep stuff" in sec and "other stuff" not in sec


def test_edit_noise_removed_and_unknown_section_lists_headings():
    t = textutil.html_to_text(SECTIONED)
    assert "edit source" not in t
    msg = textutil.window(t, section="Nonexistent")
    assert "Studio albums" in msg and "Headings on this page" in msg


def test_wikipedia_tool_section_arg(monkeypatch):
    monkeypatch.setattr(wiki.requests, "get", lambda *a, **k: Resp(js={"parse": {"title": "Sosa", "text": SECTIONED}}))
    out = tools.run_tool("wikipedia", {"title": "Sosa", "section": "Studio albums"}, {})
    assert "2007 | Album B" in out and "ep stuff" not in out


MULTILINE_CELLS = """<table>
<tr>
<th>Year</th>
<th>Album details</th>
</tr>
<tr>
<td>2005
</td>
<td><i>Corazon</i>
<br />Label: X
</td>
</tr>
<tr>
<td>2009
</td>
<td>Another
</td>
</tr></table>"""


def test_table_rows_stay_on_one_line_even_with_newlines_in_cells():
    lines = textutil.html_to_text(MULTILINE_CELLS).split("\n")
    row2005 = [l for l in lines if "2005" in l]
    assert len(row2005) == 1 and "Corazon" in row2005[0] and "Label: X" in row2005[0]
    assert any(l.startswith("2009") and "Another" in l for l in lines)
