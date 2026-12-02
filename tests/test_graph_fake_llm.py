"""End-to-end wiring test with a scripted fake LLM -- no network, no keys."""
import json
import pytest
from src import config, graph, llm


class Script:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []
    def __call__(self, messages, **kw):
        self.prompts.append(messages[0]["content"])
        return llm.LLMResult(self.replies.pop(0), "fake", "fake")


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(graph, "_GRAPH", None)


def item(q="What is 12*12 plus 6?"):
    return {"task_id": "t1", "question": q, "file_name": ""}


def test_tool_then_answer(monkeypatch):
    s = Script([
        json.dumps({"thought": "use calc", "tool": "calculator", "args": {"expression": "12*12+6"}}),
        json.dumps({"thought": "done", "final_answer": "150"}),
    ])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item())
    assert out["answer"] == "150" and out["steps"] == 2 and not out["used_fallback"]
    assert "observation: 150" in s.prompts[1]          # tool result was fed back to the model
    assert (config.LOGS_DIR / "t1.json").exists()      # per-question trace written


def test_formatter_cleans_answer(monkeypatch):
    monkeypatch.setattr(llm, "chat", Script([json.dumps({"final_answer": "FINAL ANSWER: 1,200."})]))
    assert graph.run_question(item())["answer"] == "1200"


def test_invalid_json_then_recover(monkeypatch):
    monkeypatch.setattr(llm, "chat", Script(["blah blah", json.dumps({"final_answer": "7"})]))
    assert graph.run_question(item())["answer"] == "7"


def test_verifier_gives_one_retry(monkeypatch):
    s = Script([json.dumps({"final_answer": "I cannot determine this"}), json.dumps({"final_answer": "9"})])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item())
    assert out["answer"] == "9" and "FEEDBACK" in s.prompts[1]


def test_step_budget_triggers_fallback(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 3)
    loop = json.dumps({"thought": "again", "tool": "calculator", "args": {"expression": "1+1"}})
    monkeypatch.setattr(llm, "chat", Script([loop, loop, loop, json.dumps({"final_answer": "2"})]))
    out = graph.run_question(item())
    assert out["used_fallback"] and out["answer"] == "2"


def test_llm_outage_does_not_crash(monkeypatch):
    def boom(*a, **k):
        raise llm.LLMError("all providers failed")
    monkeypatch.setattr(llm, "chat", boom)
    out = graph.run_question(item())
    assert out["answer"] == "" and out["used_fallback"]


def test_unavailable_tool_is_refused(monkeypatch):
    s = Script([json.dumps({"tool": "describe_video", "args": {"url": "x"}}), json.dumps({"final_answer": "ok"})])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item())
    assert out["answer"] == "ok" and "not available" in s.prompts[1]


def test_new_action_keys_are_accepted(monkeypatch):
    s = Script([
        json.dumps({"thought": "calc", "action": "calculator", "action_input": {"expression": "3*3"}}),
        json.dumps({"final_answer": "9"}),
    ])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item("What is 3*3?"))
    assert out["answer"] == "9" and "observation: 9" in s.prompts[1]


def test_empty_reply_is_retried_once_with_firm_reminder(monkeypatch):
    calls = []
    def flaky(messages, **kw):
        calls.append(messages[0]["content"])
        if len(calls) == 1:
            raise llm.LLMError("gemini returned empty text (finishReason=MALFORMED_FUNCTION_CALL)")
        return llm.LLMResult(json.dumps({"final_answer": "5"}), "fake", "fake")
    monkeypatch.setattr(llm, "chat", flaky)
    out = graph.run_question(item("What is 2+3?"))
    assert out["answer"] == "5" and "Do not call any function" in calls[1]


def test_fallback_retries_when_first_reply_is_an_action(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 1)
    act = json.dumps({"action": "calculator", "action_input": {"expression": "1+1"}})
    s = Script([act,                                   # agent step 1 -> budget gone -> fallback
                act,                                   # fallback try 1: still an action
                json.dumps({"final_answer": "42"})])   # fallback try 2: sterner prompt works
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item())
    assert out["used_fallback"] and out["answer"] == "42" and "You must answer NOW" in s.prompts[2]


def test_exact_repeat_action_is_refused_without_running_the_tool(monkeypatch):
    act = json.dumps({"action": "calculator", "action_input": {"expression": "2+2"}})
    s = Script([act, act, json.dumps({"final_answer": "4"})])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item("What is 2+2?"))
    assert out["answer"] == "4"
    assert "already ran this exact action in step 1" in s.prompts[2]
    assert sum(1 for t in out["trace"] if t["node"] == "tools") == 1   # tool ran only once


def test_python_tool_runs_inside_the_graph(monkeypatch):
    code = "T={'a':{'a':'x','b':'y'},'b':{'a':'z','b':'x'}}\nprint(sorted({k for k in T for j in T if T[k][j]!=T[j][k]}))"
    s = Script([
        json.dumps({"thought": "compute", "action": "python", "action_input": {"code": code}}),
        json.dumps({"thought": "done", "final_answer": "a, b"}),
    ])
    monkeypatch.setattr(llm, "chat", s)
    q = "Given this table defining * on the set S = {a, b}, provide the subset involved in counter-examples to commutativity."
    out = graph.run_question(item(q))
    assert out["category"] == "reasoning" and out["answer"] == "a, b"
    assert "['a', 'b']" in s.prompts[1]   # the real sandbox output went back to the model


def test_low_confidence_widening_skips_attachment_tools():
    base = {"route": {"allowed_tools": ["search"], "confidence": "low"}}
    plain = graph._allowed_tools(base)
    assert "python" in plain and "wikipedia" in plain
    assert not {"read_file", "transcribe_audio", "describe_image", "describe_video"} & set(plain)
    with_file = graph._allowed_tools({**base, "file_name": "a.png"})
    assert "describe_image" in with_file and "read_file" in with_file


def test_empty_arguments_cost_no_step_but_only_twice(monkeypatch):
    empty = json.dumps({"thought": "x", "action": "calculator", "action_input": {}})
    s = Script([empty, empty, empty, json.dumps({"thought": "d", "final_answer": "7"})])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item("What is 3+4?"))
    assert out["answer"] == "7"
    assert out["steps"] == 2          # 3 bad replies: two refunded, the third counted, plus the final answer
    assert "needs ['expression']" in s.prompts[1]


def test_invalid_json_is_refunded(monkeypatch):
    s = Script(["not json at all", json.dumps({"thought": "d", "final_answer": "7"})])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item("What is 3+4?"))
    assert out["answer"] == "7" and out["steps"] == 1


def test_tool_chosen_on_the_last_step_still_runs_before_the_fallback(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 2)
    s = Script([
        json.dumps({"thought": "a", "action": "calculator", "action_input": {"expression": "1+1"}}),
        json.dumps({"thought": "b", "action": "calculator", "action_input": {"expression": "6*7"}}),
        json.dumps({"final_answer": "42"}),
    ])
    monkeypatch.setattr(llm, "chat", s)
    out = graph.run_question(item("What is 6*7?"))
    assert out["used_fallback"] and "42" in s.prompts[2]   # the fallback saw the last step's result
