"""Recovery of two more malformed-call formats seen in real runs (self-contained: own fixture/fake)."""
import json

import pytest
from src import config, llm


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "USE_CACHE", True)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(config, "GROQ_API_KEY", "y")
    monkeypatch.setattr(config, "MIN_INTERVAL_S", {"gemini": 0, "groq": 0})
    monkeypatch.setattr(config, "BACKOFF_BASE_S", 0.0)
    monkeypatch.setattr(config, "MAX_RETRIES", 2)


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body or {}, headers or {}, json.dumps(body or {})
    def json(self):
        return self._body


def test_gemini_flat_protocol_call_is_recovered(monkeypatch):
    # seen in a real run: arguments sit next to "action" instead of inside "action_input"
    msg = ('Malformed function call: call:{"thought": "Search for the 1928 Summer Olympics.", '
           '"action": "search", "query": "1928 Summer Olympics participating nations number of athletes list"}')
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q16"}], chain=["gemini:m"]).text)
    assert obj["action"] == "search" and obj["action_input"] == {
        "query": "1928 Summer Olympics participating nations number of athletes list"}
    assert obj["thought"].startswith("Search for the 1928")


def test_gemini_flat_call_with_space_and_unicode_escape(monkeypatch):
    msg = ('Malformed function call: call: {"thought": "Find number.", "action": "search", '
           '"query": "Taish\\u014d Tamai jersey number 2023"}')
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q18"}], chain=["gemini:m"]).text)
    assert obj["action"] == "search" and "Taishō" in obj["action_input"]["query"]


def test_groq_tool_use_failed_400_is_recovered_without_retrying(monkeypatch):
    err = {"error": {"message": "Tool choice is none, but model called a tool", "type": "invalid_request_error",
                     "code": "tool_use_failed",
                     "failed_generation": '{"name": "search", "arguments": {"query": "Taishō Tamai number pitcher", "max_results": 5}}'}}
    calls = {"n": 0}

    def fake_post(*a, **k):
        calls["n"] += 1
        return FakeResp(400, err)
    monkeypatch.setattr(llm.requests, "post", fake_post)
    obj = json.loads(llm.chat([{"role": "user", "content": "q18b"}], chain=["groq:g"]).text)
    assert obj["action"] == "search" and obj["action_input"]["max_results"] == 5 and calls["n"] == 1


def test_groq_400_without_a_recoverable_call_still_fails(monkeypatch):
    err = {"error": {"code": "tool_use_failed", "message": "x", "failed_generation": "garbage"}}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(400, err))
    with pytest.raises(Exception):
        llm.chat([{"role": "user", "content": "q18c"}], chain=["groq:g"])
