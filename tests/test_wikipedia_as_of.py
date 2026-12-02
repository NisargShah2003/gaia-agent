"""wikipedia as_of: read a page as it was at a past date (offline, mocked MediaWiki API)."""
import pytest
from src import config, tools
from src.tools import wikipedia as wiki


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)


class Resp:
    def __init__(self, js): self._js = js
    def raise_for_status(self): pass
    def json(self): return self._js


ROSTER = "<h2>Roster</h2><table><tr><td>18</td><td>Old Name</td></tr><tr><td>20</td><td>Other</td></tr></table>"


def _fake_api(seen):
    def fake_get(url, params=None, **k):
        seen.append(dict(params))
        if params.get("prop") == "revisions":
            return Resp({"query": {"pages": [{"title": "Team", "revisions": [{"revid": 777, "timestamp": "2023-07-20T10:00:00Z"}]}]}})
        assert params.get("oldid") == 777  # must read that exact revision, not the current page
        return Resp({"parse": {"title": "Team", "text": ROSTER}})
    return fake_get


def test_as_of_month_reads_the_last_revision_of_that_month(monkeypatch):
    seen = []
    monkeypatch.setattr(wiki.requests, "get", _fake_api(seen))
    out = tools.run_tool("wikipedia", {"title": "Team", "as_of": "2023-07", "find": "18"}, {})
    assert "18 | Old Name" in out and "revision from 2023-07-20" in out
    q = seen[0]
    assert q["rvstart"] == "2023-07-31T23:59:59Z" and q["rvdir"] == "older" and q["rvlimit"] == 1


def test_as_of_accepts_year_and_full_date():
    assert wiki._end_of_period("2023") == "2023-12-31T23:59:59Z"
    assert wiki._end_of_period("2024-02") == "2024-02-29T23:59:59Z"
    assert wiki._end_of_period("2023-07-06") == "2023-07-06T23:59:59Z"


def test_as_of_bad_value_is_an_error_not_a_crash():
    assert tools.run_tool("wikipedia", {"title": "Team", "as_of": "July 2023"}, {}).startswith("ERROR")
    assert tools.run_tool("wikipedia", {"title": "Team", "as_of": "2023-13"}, {}).startswith("ERROR")


def test_as_of_before_page_existed_says_so(monkeypatch):
    monkeypatch.setattr(wiki.requests, "get", lambda *a, **k: Resp({"query": {"pages": [{"title": "Team", "missing": True}]}}))
    out = tools.run_tool("wikipedia", {"title": "Team", "as_of": "2001"}, {})
    assert out.startswith("ERROR") and "no revision" in out


def test_without_as_of_the_current_page_is_read(monkeypatch):
    monkeypatch.setattr(wiki.requests, "get", lambda *a, **k: Resp({"parse": {"title": "Team", "text": ROSTER}}))
    out = tools.run_tool("wikipedia", {"title": "Team"}, {})
    assert "Old Name" in out and "revision from" not in out
