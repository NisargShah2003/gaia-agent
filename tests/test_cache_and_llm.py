import json
import pytest
from src import cache, config, llm


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "USE_CACHE", True)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(config, "GROQ_API_KEY", "y")
    monkeypatch.setattr(config, "MIN_INTERVAL_S", {"gemini": 0, "groq": 0})
    monkeypatch.setattr(config, "BACKOFF_BASE_S", 0.0)
    monkeypatch.setattr(config, "MAX_RETRIES", 2)


def test_cache_roundtrip():
    cache.put("ns", {"a": 1}, {"v": 2})
    assert cache.get("ns", {"a": 1}) == {"v": 2}
    assert cache.get("ns", {"a": 2}) is None


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body or {}, headers or {}, json.dumps(body or {})
    def json(self):
        return self._body


def gemini_ok(text):
    return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


def groq_ok(text):
    return FakeResp(200, {"choices": [{"message": {"content": text}}]})


def test_retry_then_success(monkeypatch):
    calls = iter([FakeResp(429, headers={"retry-after": "0"}), gemini_ok("hi")])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: next(calls))
    r = llm.chat([{"role": "user", "content": "q"}], chain=["gemini:m"])
    assert r.text == "hi" and not r.cached


def test_cache_hit_skips_network(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: gemini_ok("first"))
    llm.chat([{"role": "user", "content": "same"}], chain=["gemini:m"])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    r = llm.chat([{"role": "user", "content": "same"}], chain=["gemini:m"])
    assert r.text == "first" and r.cached


def test_failover_gemini_to_groq(monkeypatch):
    def fake_post(url, **k):
        return FakeResp(429, headers={"retry-after": "0"}) if "googleapis" in url else groq_ok("from groq")
    monkeypatch.setattr(llm.requests, "post", fake_post)
    r = llm.chat([{"role": "user", "content": "q2"}], chain=["gemini:m", "groq:g"])
    assert r.provider == "groq" and r.text == "from groq"


def test_long_retry_after_fails_over_immediately(monkeypatch):
    n = {"gemini": 0}
    def fake_post(url, **k):
        if "googleapis" in url:
            n["gemini"] += 1
            return FakeResp(429, headers={"retry-after": "3600"})
        return groq_ok("ok")
    monkeypatch.setattr(llm.requests, "post", fake_post)
    r = llm.chat([{"role": "user", "content": "q3"}], chain=["gemini:m", "groq:g"])
    assert r.provider == "groq" and n["gemini"] == 1   # did not sit and retry a daily quota


def test_all_fail_raises(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(401, {"error": "bad key"}))
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "q4"}], chain=["gemini:m", "groq:g"])


def test_groq_payload_has_no_json_format_and_sets_reasoning_effort(monkeypatch):
    seen = {}
    def fake_post(url, **k):
        seen.update(k["json"]); return groq_ok("{}")
    monkeypatch.setattr(llm.requests, "post", fake_post)
    monkeypatch.setattr(config, "GROQ_REASONING_EFFORT", "low")
    llm.chat([{"role": "user", "content": "q5"}], chain=["groq:g"], json_mode=True)
    assert "response_format" not in seen and seen["reasoning_effort"] == "low"


def test_gemini_empty_text_error_explains_why(monkeypatch):
    body = {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}],
            "usageMetadata": {"thoughtsTokenCount": 2000}}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    with pytest.raises(llm.LLMError) as e:
        llm.chat([{"role": "user", "content": "q6"}], chain=["gemini:m"])
    assert "MAX_TOKENS" in str(e.value)


def test_gemini_json_mime_off_by_default(monkeypatch):
    seen = {}
    def fake_post(url, **k):
        seen.update(k["json"]); return gemini_ok("{}")
    monkeypatch.setattr(llm.requests, "post", fake_post)
    llm.chat([{"role": "user", "content": "q7"}], chain=["gemini:m"], json_mode=True)
    assert "responseMimeType" not in seen["generationConfig"]


def test_gemini_malformed_native_call_is_recovered(monkeypatch):
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []},
                            "finishMessage": 'Malformed function call: call:wikipedia {"query": "Mercedes Sosa discography"}'}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    r = llm.chat([{"role": "user", "content": "q8"}], chain=["gemini:m"])
    obj = json.loads(r.text)
    assert obj["action"] == "wikipedia" and obj["action_input"] == {"query": "Mercedes Sosa discography"}


def test_groq_json_in_reasoning_is_recovered(monkeypatch):
    reasoning = 'We need albums. Use wikipedia.{"thought":"look up","action":"wikipedia","action_input":{"query":"Sosa"}}'
    body = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "", "reasoning": reasoning}}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    r = llm.chat([{"role": "user", "content": "q9"}], chain=["groq:g"])
    assert json.loads(r.text)["action"] == "wikipedia"


def test_unrecoverable_empty_reply_still_errors(monkeypatch):
    body = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "", "reasoning": "just thinking"}}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "q10"}], chain=["groq:g"])


def test_gemini_paren_style_native_call_is_recovered(monkeypatch):
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []},
                            "finishMessage": 'Malformed function call: call:wikipedia({"title": "Mercedes Sosa", "find": "Milenio", "start": 0})'}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    r = llm.chat([{"role": "user", "content": "q11"}], chain=["gemini:m"])
    obj = json.loads(r.text)
    assert obj["action"] == "wikipedia" and obj["action_input"]["find"] == "Milenio"


def test_gemini_yaml_style_native_call_is_recovered(monkeypatch):
    msg = 'Malformed function call: call:\n  action: "wikipedia"\n  action_input: {"title": "Mercedes Sosa discography"}\n  \n '
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q12"}], chain=["gemini:m"]).text)
    assert obj["action"] == "wikipedia" and obj["action_input"]["title"] == "Mercedes Sosa discography"


def test_gemini_namespaced_native_call_is_recovered(monkeypatch):
    msg = 'Malformed function call: call:voices:search{"query": "Carolyn Collins Petersen Universe Today June 6 2023"}'
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q13"}], chain=["gemini:m"]).text)
    assert obj["action"] == "search" and obj["action_input"]["query"].startswith("Carolyn")


def test_gemini_nested_native_call_is_recovered(monkeypatch):
    msg = 'Malformed function call: call: {"search": {"query": "Taishō Tamai number July 2023 pitcher"}}'
    body = {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {"parts": []}, "finishMessage": msg}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q14"}], chain=["gemini:m"]).text)
    assert obj["action"] == "search" and "Tamai" in obj["action_input"]["query"]


def test_groq_bare_arguments_in_reasoning_become_a_search(monkeypatch):
    reasoning = 'We need award number. Search article.{"query": "June 6 2023 Universe Today", "max_results": 5}'
    body = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "", "reasoning": reasoning}}]}
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: FakeResp(200, body))
    obj = json.loads(llm.chat([{"role": "user", "content": "q15"}], chain=["groq:g"]).text)
    assert obj["action"] == "search" and obj["action_input"]["max_results"] == 5


def test_infer_tool_only_for_known_argument_names():
    assert llm._infer_tool({"url": "http://x"}) == "fetch_page"
    assert llm._infer_tool({"code": "1"}) == "python"
    assert llm._infer_tool({"mystery": 1}) is None
