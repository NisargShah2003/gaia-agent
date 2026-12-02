import json
from src import config, llm


class FakeResp:
    def __init__(self, status, body):
        self.status_code, self._b, self.headers, self.text = status, body, {}, json.dumps(body)

    def json(self):
        return self._b


def _gemini_call(msg, monkeypatch, tmp_path, key):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(config, "MIN_INTERVAL_S", {"gemini": 0, "groq": 0})
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    return json.loads(llm.chat([{"role": "user", "content": key}], chain=["gemini:m"]).text)


def test_junk_key_before_the_real_argument_is_dropped(monkeypatch, tmp_path):
    msg = 'Malformed function call: call:wikipedia{-="1977 New York Yankees season", "title": "1977 New York Yankees season"}'
    obj = _gemini_call(msg, monkeypatch, tmp_path, "junk")
    assert obj["action"] == "wikipedia" and obj["action_input"] == {"title": "1977 New York Yankees season"}


def test_loose_parse_keeps_numbers_and_escaped_quotes():
    assert llm._loads_loose('{x=1, "query": "say \\"hi\\"", "max_results": 5}') == {"query": 'say "hi"', "max_results": 5}


def test_loose_parse_still_raises_when_nothing_is_salvageable():
    import pytest
    with pytest.raises(json.JSONDecodeError):
        llm._loads_loose("{nothing useful}")
