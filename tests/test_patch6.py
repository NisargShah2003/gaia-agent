"""Flat tool arguments, unquoted-key native calls, and the as_of tip (all seen in real runs)."""
import json

import pytest
from src import config, llm, tools
from src.jsonutil import parse_llm_json
from src.tools import wikipedia as wiki


def test_flat_arguments_are_moved_into_action_input():
    raw = '{"thought": "look up", "action": "search", "query": "Tamai 2023", "max_results": 5}'
    obj = parse_llm_json(raw)
    assert obj["action"] == "search" and obj["action_input"] == {"query": "Tamai 2023", "max_results": 5}
    assert "query" not in obj


def test_proper_protocol_and_final_answer_are_untouched():
    ok = {"thought": "t", "action": "search", "action_input": {"query": "q"}}
    assert parse_llm_json(json.dumps(ok)) == ok
    fin = {"thought": "t", "final_answer": "42"}
    assert parse_llm_json(json.dumps(fin)) == fin
    bare = {"thought": "t", "action": "search"}  # no arguments at all: nothing to move
    assert parse_llm_json(json.dumps(bare)) == bare


class FakeResp:
    def __init__(self, status, body):
        self.status_code, self._b, self.headers, self.text = status, body, {}, json.dumps(body)

    def json(self):
        return self._b


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(config, "MIN_INTERVAL_S", {"gemini": 0, "groq": 0})


def test_gemini_call_with_unquoted_keys_is_recovered(fresh, monkeypatch):
    msg = 'Malformed function call: call: wikipedia {query: "Hokkaido Nippon-Ham Fighters"}'
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q-unq"}], chain=["gemini:m"]).text)
    assert obj["action"] == "wikipedia" and obj["action_input"] == {"query": "Hokkaido Nippon-Ham Fighters"}


class R:
    def __init__(self, js): self._js = js
    def raise_for_status(self): pass
    def json(self): return self._js


def test_wikipedia_search_with_a_year_adds_the_as_of_tip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(wiki.requests, "get", lambda *a, **k: R({"query": {"search": [{"title": "Team", "snippet": "s"}]}}))
    out = tools.run_tool("wikipedia", {"query": "Team roster 2023"}, {})
    assert '"as_of": "2023"' in out
    out2 = tools.run_tool("wikipedia", {"query": "Team roster"}, {})
    assert "as_of" not in out2


def test_end_of_period():
    assert wiki._end_of_period("2023") == "2023-12-31T23:59:59Z"
    assert wiki._end_of_period("2023-07") == "2023-07-31T23:59:59Z"
    assert wiki._end_of_period("2024-02") == "2024-02-29T23:59:59Z"       # leap year
    assert wiki._end_of_period("2023-07-05") == "2023-07-05T23:59:59Z"
    for bad in ("July 2023", "2023-13", "23"):
        with pytest.raises(ValueError):
            wiki._end_of_period(bad)


def test_page_as_of_reads_the_revision_in_force_at_that_date(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    calls = []

    def fake_get(params):
        calls.append(params)
        if params["action"] == "query":
            return {"query": {"pages": [{"title": "Team", "revisions": [{"revid": 777, "timestamp": "2023-07-20T10:00:00Z"}]}]}}
        return {"parse": {"title": "Team", "text": "<p>Roster as of July 2023</p>"}}

    monkeypatch.setattr(wiki, "_get", fake_get)
    out = tools.run_tool("wikipedia", {"title": "Team", "as_of": "2023-07"}, {})
    assert "Roster as of July 2023" in out and "revision from 2023-07-20" in out
    q, parse = calls
    assert q["rvstart"] == "2023-07-31T23:59:59Z" and q["rvdir"] == "older" and q["rvlimit"] == 1
    assert parse["oldid"] == 777


def test_page_as_of_before_the_page_existed_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(wiki, "_get", lambda p: {"query": {"pages": [{"title": "New", "missing": True}]}})
    out = tools.run_tool("wikipedia", {"title": "New", "as_of": "2003"}, {})
    assert out.startswith("ERROR") and "no revision" in out


def test_as_of_tip_skips_years_before_wikipedia_existed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(wiki.requests, "get", lambda *a, **k: R({"query": {"search": [{"title": "T", "snippet": "s"}]}}))
    assert "as_of" not in tools.run_tool("wikipedia", {"query": "Yankees 1977 season"}, {})
