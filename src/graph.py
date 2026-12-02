"""LangGraph wiring.

    prepare -> agent <-> tools
                 |
              verifier --(problems, retries left)--> agent
                 |
              formatter -> END           (agent/verifier can also route to fallback -> formatter)

* prepare   : normalise the question, route it, download the attached file (if any)
* agent     : asks the LLM for ONE JSON action: call a tool, or give a final answer
* tools     : runs the tool, truncates the output, appends it to the scratchpad
* verifier  : cheap rule checks; one retry with feedback, then moves on
* fallback  : tools/steps exhausted -> one tool-less best-guess call from the scratchpad
* formatter : final clean-up for exact match
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional, TypedDict

from langgraph.graph import END, StateGraph

from . import config, llm, tools
from .formatter import format_answer
from .jsonutil import parse_llm_json
from .router import route_question
from .tools.files import download_task_file
from .verifier import check_answer


class AgentState(TypedDict, total=False):
    task_id: str
    question: str
    file_name: Optional[str]
    file_path: Optional[str]
    route: dict
    scratchpad: list          # [{"thought","tool","args","observation"}]
    steps: int
    free_retries: int         # unusable replies (bad JSON / unknown tool / missing arguments) that cost no step
    raw_answer: Optional[str]
    answer: str
    attempts: int             # how many candidate answers the verifier has looked at
    feedback: str
    used_fallback: bool
    trace: list               # everything that happened, dumped to logs/<task_id>.json


SYSTEM_PROMPT = """You are a careful research agent answering ONE question from the GAIA benchmark.
Answers are graded by exact string match, so the format of the final answer matters.

Each turn, reply with exactly ONE JSON object and nothing else:
  {"thought": "<short reasoning>", "action": "<tool name>", "action_input": {...}}  -> to use a tool
  {"thought": "<short reasoning>", "final_answer": "<the answer>"}            -> when you are done

Final answer rules:
- A number: digits only. No thousands separators, no units, no % unless the question asks.
- A text answer: as few words as possible. No leading article, no abbreviations unless asked.
- A list: comma-separated, each item following the rules above.
- Give only the answer value in final_answer, never a sentence or an explanation.

You do NOT have native function calling. Never emit a function call; the only way to use a tool
is the JSON "action" field above, written as plain text.

Work rules:
- Use tools for facts you are not sure about, and for any non-trivial arithmetic.
- Never check a table, count items or enumerate cases in your head: when a python tool is available,
  write a few lines of code and print the result. An attached file is read with read_file first.
- Never invent a tool result. If a tool errors, change the approach.
- For facts: search first, then read the best page (wikipedia / fetch_page). Snippets alone are
  often not enough. Tables are shown as 'a | b | c' rows. To read a table, read the page with the
  section argument (the heading above the table), not find.
- A long page is not read from the start: call it again with find=<a distinctive keyword from the
  question>, or with section=. Do not page through navigation menus.
- To reach a specific page of a book or site (a chapter, an "Exercises" page), open its index page with
  fetch_page links=<keyword> and follow the real URL; do not guess URLs.
- If a page that should contain what the question describes does not, you probably have the wrong
  page (another course, edition or season): look for the right one instead of searching harder.
- If a site returns 403 or a search finds nothing, change source or use plainer keywords; do not retry the same thing.
- Respect every constraint in the question (dates, ranges, 'included', 'as of', units).
- If you are running out of steps, give your best concrete answer."""


# ------------------------------------------------------------------ helpers
def _log(state: AgentState, node: str, **info: Any) -> list:
    return state.get("trace", []) + [{"t": round(time.time(), 2), "node": node, **info}]


def _render_scratchpad(pad: list) -> str:
    if not pad:
        return "(nothing yet)"
    chunks = []
    for i, s in enumerate(pad, 1):
        chunks.append(
            f"Step {i}: thought={s.get('thought', '')!r}\n"
            f"  action={s.get('tool')}({json.dumps(s.get('args', {}), ensure_ascii=False)})\n"
            f"  observation: {s.get('observation', '')}"
        )
    return "\n".join(chunks)


_GENERAL_TOOLS = ("search", "wikipedia", "fetch_page", "calculator", "python")


def _allowed_tools(state: AgentState) -> list[str]:
    wanted = state["route"]["allowed_tools"]
    live = [t for t in wanted if t in tools.REGISTRY]
    if state["route"]["confidence"] == "low":  # unsure -> widen, but never to tools that need an attachment/URL
        extra = set(_GENERAL_TOOLS)
        if state.get("file_path") or state.get("file_name"):
            extra |= {"read_file", "python", "transcribe_audio", "describe_image"}
        live = list(dict.fromkeys(live + sorted(t for t in extra if t in tools.REGISTRY)))
    return live


# ------------------------------------------------------------------ nodes
def prepare_node(state: AgentState) -> dict:
    route = route_question(state["question"], state.get("file_name"))
    update: dict = {
        "question": route.question,  # may have been un-reversed
        "route": route.to_dict(),
        "scratchpad": [],
        "steps": 0,
        "free_retries": config.FREE_RETRIES,
        "attempts": 0,
        "feedback": "",
        "used_fallback": False,
    }
    notes: dict = {"route": route.to_dict()}
    if state.get("file_name") and not state.get("file_path"):
        try:
            update["file_path"] = str(download_task_file(state["task_id"], state["file_name"]))
        except Exception as e:  # noqa: BLE001
            notes["download_error"] = f"{type(e).__name__}: {e}"
    update["trace"] = _log(state, "prepare", **notes)
    return update


def _cost(state: AgentState, steps: int) -> dict:
    """A reply we cannot use (bad JSON, unknown tool, missing arguments) is not the model's real
    step: refund it, but only FREE_RETRIES times per question so a stuck model cannot loop forever."""
    left = state.get("free_retries", 0)
    if left > 0:
        return {"steps": steps - 1, "free_retries": left - 1}
    return {"steps": steps}


def agent_node(state: AgentState) -> dict:
    allowed = _allowed_tools(state)
    parts = [f"QUESTION:\n{state['question']}"]
    if state.get("file_path"):
        parts.append(f"ATTACHED FILE (local path): {state['file_path']}")
    parts.append("ACTIONS AVAILABLE (use them only through the JSON \"action\" field, not as function calls):\n"
                 + tools.describe(allowed))
    parts.append(f"WORK SO FAR:\n{_render_scratchpad(state.get('scratchpad', []))}")
    if state.get("feedback"):
        parts.append(f"FEEDBACK ON YOUR LAST ANSWER: {state['feedback']}")
    left = config.MAX_STEPS - state.get("steps", 0)
    parts.append(f"Steps left: {left}. Reply with ONE JSON object.")

    steps = state.get("steps", 0) + 1
    prompt = "\n\n".join(parts)
    try:
        try:
            res = llm.chat([{"role": "user", "content": prompt}],
                           system=SYSTEM_PROMPT, json_mode=True, max_tokens=config.AGENT_MAX_TOKENS)
        except llm.LLMError as e:
            if "empty text" not in str(e):
                raise
            # Models sometimes answer with a (dropped) native function call: retry once, firmly.
            res = llm.chat(
                [{"role": "user", "content": prompt + "\n\nIMPORTANT: reply with plain JSON text only. "
                  "Do not call any function."}],
                system=SYSTEM_PROMPT, json_mode=True, max_tokens=config.AGENT_MAX_TOKENS)
    except llm.LLMError as e:
        return {"steps": steps, "raw_answer": None,
                "trace": _log(state, "agent", error=str(e)), "feedback": "LLM_FAILED"}

    action = parse_llm_json(res.text)
    pad = list(state.get("scratchpad", []))
    info = {"provider": res.provider, "model": res.model, "cached": res.cached, "output": res.text[:600]}

    if action is None:
        pad.append({"thought": "", "tool": "(none)", "args": {},
                    "observation": "Your reply was not valid JSON. Reply with ONE JSON object."})
        return {**_cost(state, steps), "scratchpad": pad, "raw_answer": None,
                "trace": _log(state, "agent", parse_error=True, **info)}

    if "final_answer" in action:
        return {"steps": steps, "raw_answer": str(action["final_answer"]),
                "trace": _log(state, "agent", final=str(action["final_answer"])[:200], **info)}

    tool_name = action.get("action") or action.get("tool")
    tool_args = action.get("action_input") or action.get("args") or {}
    if tool_name not in allowed:
        pad.append({"thought": action.get("thought", ""), "tool": str(tool_name), "args": {},
                    "observation": f"ERROR: tool '{tool_name}' is not available. Use one of: {allowed}"})
        return {**_cost(state, steps), "scratchpad": pad, "raw_answer": None,
                "trace": _log(state, "agent", bad_tool=str(tool_name), **info)}

    if not isinstance(tool_args, dict):
        tool_args = {}
    missing = tools.missing_args(tool_name, tool_args)
    if missing:
        pad.append({"thought": action.get("thought", ""), "tool": tool_name, "args": tool_args,
                    "observation": f"ERROR: {tool_name} needs {missing}, but you gave none of them. Put the "
                                   f'arguments inside "action_input", e.g. {{"action": "{tool_name}", '
                                   f'"action_input": {{"{missing[0]}": "..."}}}}.'})
        return {**_cost(state, steps), "scratchpad": pad, "raw_answer": None,
                "trace": _log(state, "agent", tool=tool_name, args=tool_args, missing_args=missing, **info)}

    for n, prev in enumerate(pad, 1):
        if prev.get("tool") == tool_name and prev.get("args") == tool_args:
            pad.append({"thought": action.get("thought", ""), "tool": tool_name, "args": tool_args,
                        "observation": f"ERROR: you already ran this exact action in step {n}. Its result is "
                                       "above. Try a different action (other arguments, section or start) "
                                       "or give your final answer."})
            return {"steps": steps, "scratchpad": pad, "raw_answer": None,
                    "trace": _log(state, "agent", tool=tool_name, args=tool_args, repeat_of=n, **info)}

    pad.append({"thought": action.get("thought", ""), "tool": tool_name,
                "args": tool_args, "observation": "(pending)"})
    return {"steps": steps, "scratchpad": pad, "raw_answer": None,
            "trace": _log(state, "agent", tool=tool_name, args=tool_args, **info)}


def tools_node(state: AgentState) -> dict:
    pad = list(state["scratchpad"])
    last = dict(pad[-1])
    ctx = {"task_id": state["task_id"], "file_path": state.get("file_path")}
    t0 = time.time()
    obs = tools.run_tool(last["tool"], last["args"], ctx)
    last["observation"] = obs
    pad[-1] = last
    return {"scratchpad": pad,
            "trace": _log(state, "tools", tool=last["tool"], seconds=round(time.time() - t0, 2),
                          observation=obs[:400])}


def verifier_node(state: AgentState) -> dict:
    problems = check_answer(state["question"], format_answer(state.get("raw_answer") or "", state.get("question")))
    attempts = state.get("attempts", 0) + 1
    return {"attempts": attempts, "feedback": " ".join(problems),
            "trace": _log(state, "verifier", problems=problems, attempts=attempts)}


def fallback_node(state: AgentState) -> dict:
    """Last resort: no tools, a forced best guess. Flags the answer as low-confidence.

    Models sometimes answer this call with yet another tool action, so the second attempt
    is much sterner about answering right now.
    """
    base = (
        f"QUESTION:\n{state['question']}\n\nWORK SO FAR:\n"
        f"{_render_scratchpad(state.get('scratchpad', []))}\n\n"
        'Give your single best concrete answer now. Reply as JSON: {"final_answer": "..."}'
    )
    nudges = ["", '\n\nYou must answer NOW. Do not use any tool, action or function. '
                  'Output only: {"final_answer": "<best guess>"}']
    raw, errors = "", []
    for nudge in nudges:
        try:
            res = llm.chat([{"role": "user", "content": base + nudge}], system=SYSTEM_PROMPT,
                           json_mode=True, max_tokens=config.AGENT_MAX_TOKENS)
        except llm.LLMError as e:
            errors.append(str(e)[:300])
            continue
        obj = parse_llm_json(res.text) or {}
        if "final_answer" in obj:
            raw = str(obj["final_answer"]).strip()
            break
        errors.append(f"no final_answer in: {res.text[:200]!r}")
    raw = raw or (state.get("raw_answer") or "")
    return {"raw_answer": raw, "used_fallback": True,
            "trace": _log(state, "fallback", final=raw[:200], errors=errors)}


def formatter_node(state: AgentState) -> dict:
    ans = format_answer(state.get("raw_answer") or "", state.get("question"))
    return {"answer": ans, "trace": _log(state, "formatter", raw=state.get("raw_answer"), answer=ans)}


# ------------------------------------------------------------------ edges
def after_agent(state: AgentState) -> str:
    if state.get("feedback") == "LLM_FAILED":
        return "fallback"
    if state.get("raw_answer") is not None:
        return "verifier"
    last = state["scratchpad"][-1] if state.get("scratchpad") else {}
    if last.get("observation") == "(pending)":
        return "tools"  # even on the last step: its result is what the fallback needs most
    return "fallback" if state.get("steps", 0) >= config.MAX_STEPS else "agent"


def after_tools(state: AgentState) -> str:
    return "fallback" if state.get("steps", 0) >= config.MAX_STEPS else "agent"


def after_verifier(state: AgentState) -> str:
    if not state.get("feedback"):
        return "formatter"
    if state.get("attempts", 0) < config.MAX_ANSWER_ATTEMPTS and state.get("steps", 0) < config.MAX_STEPS:
        return "agent"          # one more try, with the feedback in the prompt
    return "formatter"          # out of retries: submit what we have


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("prepare", prepare_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("verifier", verifier_node)
    g.add_node("fallback", fallback_node)
    g.add_node("formatter", formatter_node)

    g.set_entry_point("prepare")
    g.add_edge("prepare", "agent")
    g.add_conditional_edges("agent", after_agent,
                            {"tools": "tools", "agent": "agent", "verifier": "verifier", "fallback": "fallback"})
    g.add_conditional_edges("tools", after_tools, {"agent": "agent", "fallback": "fallback"})
    g.add_conditional_edges("verifier", after_verifier, {"agent": "agent", "formatter": "formatter"})
    g.add_edge("fallback", "formatter")
    g.add_edge("formatter", END)
    return g.compile()


_GRAPH = None


def run_question(item: dict) -> dict:
    """item = one entry from /questions. Returns {task_id, answer, trace...} and writes logs/<task_id>.json."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    init: AgentState = {
        "task_id": item["task_id"],
        "question": item["question"],
        "file_name": item.get("file_name") or None,
        "trace": [],
    }
    t0 = time.time()
    try:
        final = _GRAPH.invoke(init, {"recursion_limit": 60})
    except Exception as e:  # noqa: BLE001  -- never let one question kill the whole run
        final = {**init, "answer": "", "trace": init["trace"] + [{"node": "CRASH", "error": f"{type(e).__name__}: {e}"}]}
    out = {
        "task_id": item["task_id"],
        "question": item["question"],
        "answer": final.get("answer", ""),
        "category": (final.get("route") or {}).get("category"),
        "used_fallback": final.get("used_fallback", False),
        "steps": final.get("steps"),
        "seconds": round(time.time() - t0, 1),
        "trace": final.get("trace", []),
    }
    (config.LOGS_DIR / f"{item['task_id']}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
