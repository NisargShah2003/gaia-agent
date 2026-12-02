"""One chat() function: disk cache -> provider chain -> retry with backoff.

Providers are plain REST calls (no SDKs), so model-ID or SDK changes can't break imports
and every request is easy to cache and log.

    chat(messages, system="...", json_mode=True)  ->  LLMResult(text, provider, model, cached)
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Optional

import requests

from . import cache, config
from .jsonutil import parse_llm_json

log = logging.getLogger("llm")


class LLMError(Exception):
    """Something went wrong with one provider call."""


class ProviderExhausted(LLMError):
    """Retries used up, or the provider wants a long wait: fail over to the next one."""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    cached: bool = False


_last_call: dict[str, float] = {}


def _throttle(provider: str) -> None:
    gap = config.MIN_INTERVAL_S.get(provider, 0)
    wait = _last_call.get(provider, 0) + gap - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_call[provider] = time.time()


def _retry_after_s(resp: requests.Response) -> Optional[float]:
    v = resp.headers.get("retry-after")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def _post_with_retry(url: str, headers: dict, payload: dict, provider: str) -> dict:
    last_err = "unknown error"
    for attempt in range(config.MAX_RETRIES + 1):
        _throttle(provider)
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=config.HTTP_TIMEOUT_S)
        except requests.RequestException as e:
            last_err = f"network error: {e}"
            resp = None

        if resp is not None:
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code == 400 and "tool_use_failed" in resp.text:
                try:
                    fg = (resp.json().get("error") or {}).get("failed_generation")
                except ValueError:
                    fg = None
                rescued = _recover_failed_generation(str(fg or ""))
                if rescued:
                    raise _ToolCallRejected(rescued)
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise LLMError(last_err)  # 400/401/403/404: retrying won't help

        # Work out how long to wait before retrying.
        wait = config.BACKOFF_BASE_S * (2**attempt) + random.uniform(0, 1)
        if resp is not None:
            ra = _retry_after_s(resp)
            if ra is not None:
                wait = max(wait, ra)
        if wait > config.MAX_BACKOFF_WAIT_S:
            # e.g. a daily quota: don't sit there for minutes, use the next provider.
            raise ProviderExhausted(f"{provider} asked for {wait:.0f}s wait ({last_err})")
        if attempt < config.MAX_RETRIES:
            log.warning("%s: %s -- retrying in %.1fs", provider, last_err, wait)
            time.sleep(wait)
    raise ProviderExhausted(f"{provider}: retries exhausted ({last_err})")


# ---------------------------------------------------------------- recovery of "almost right" replies
# Free-tier models sometimes try a *native* function call (which we never enable) or put their
# JSON action into the hidden reasoning channel, leaving the visible reply empty. The intent is
# usually correct, so we rescue it instead of throwing the whole call away.
_YAML_CALL_RE = re.compile(r'action:\s*"?([A-Za-z_]\w*)"?\s*action_input:\s*(\{.*\})', re.S)
_NATIVE_CALL_RE = re.compile(r"call:\s*(?:[A-Za-z_]\w*:)*([A-Za-z_]\w*)\s*\(?\s*(\{.*\})\s*\)?", re.S)
_NESTED_CALL_RE = re.compile(r"call:\s*(\{.*\})", re.S)  # call: {"search": {"query": "..."}}


def _loads_loose(text: str):
    """json.loads, plus one retry for unquoted keys: {query: "x"} -> {"query": "x"}."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(re.sub(r'([{,]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', text))
    except json.JSONDecodeError:
        pass
    # Last resort: keep only the well-formed "key": value pairs, drop junk like  -="x"  (seen from Gemini).
    pairs = re.findall(r'"([A-Za-z_]\w*)"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false)', text)
    if not pairs:
        return json.loads(text)  # raises the original error
    return {k: json.loads(v) for k, v in pairs}


def _recover_gemini(cand: dict) -> Optional[str]:
    """'Malformed function call: call:wikipedia {"query": "x"}'  ->  our JSON action."""
    msg = str(cand.get("finishMessage") or "")
    # YAML-ish variant:  call:\n  action: "wikipedia"\n  action_input: {...}
    y = _YAML_CALL_RE.search(msg)
    if y:
        try:
            return json.dumps({"thought": "(recovered native call)", "action": y.group(1),
                               "action_input": json.loads(y.group(2))})
        except json.JSONDecodeError:
            return None
    m = _NATIVE_CALL_RE.search(msg)
    if m:
        try:
            args = _loads_loose(m.group(2))
            return json.dumps({"thought": "(recovered native call)", "action": m.group(1), "action_input": args})
        except json.JSONDecodeError:
            return None
    n = _NESTED_CALL_RE.search(msg)
    if n:
        try:
            obj = _loads_loose(n.group(1))
        except json.JSONDecodeError:
            return None
        flat = _flat_action(obj)
        if flat:
            return flat
        if isinstance(obj, dict) and len(obj) == 1:
            (name, args), = obj.items()
            if isinstance(args, dict):
                return json.dumps({"thought": "(recovered native call)", "action": name, "action_input": args})
    return None


_PROTOCOL_KEYS = {"thought", "action", "action_input", "final_answer"}


def _flat_action(obj) -> Optional[str]:
    """Our own protocol, but with the arguments next to "action" instead of inside "action_input":
    {"thought": "...", "action": "search", "query": "..."}."""
    if not isinstance(obj, dict) or not isinstance(obj.get("action"), str):
        return None
    args = obj.get("action_input")
    if not isinstance(args, dict):
        args = {k: v for k, v in obj.items() if k not in _PROTOCOL_KEYS}
    return json.dumps({"thought": str(obj.get("thought") or "(recovered native call)"),
                       "action": obj["action"], "action_input": args})


class _ToolCallRejected(LLMError):
    """The provider refused a reply because the model tried a native tool call, but it told us
    what the call was. `text` is that call rewritten in our JSON protocol."""

    def __init__(self, text: str):
        super().__init__("native tool call rejected (recovered)")
        self.text = text


def _recover_failed_generation(fg: str) -> Optional[str]:
    """Groq 400 tool_use_failed: failed_generation is '{"name": "search", "arguments": {...}}'."""
    obj = parse_llm_json(fg or "")
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("action"), str):
        return _flat_action(obj)
    name, args = obj.get("name"), obj.get("arguments", obj.get("parameters"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if isinstance(name, str) and isinstance(args, dict):
        return json.dumps({"thought": "(recovered native call)", "action": name, "action_input": args})
    return None


def _recover_groq(msg: dict) -> Optional[str]:
    """Empty content but a valid action / final_answer JSON inside the reasoning text."""
    obj = parse_llm_json(str(msg.get("reasoning") or ""))
    if obj and ("action" in obj or "final_answer" in obj):
        return json.dumps(obj)
    tool = _infer_tool(obj) if obj else None
    if tool:  # the model wrote only the arguments; the tool is implied by the keys
        return json.dumps({"thought": "(recovered bare arguments)", "action": tool, "action_input": obj})
    return None


def _infer_tool(args: dict) -> Optional[str]:
    """Guess the tool from argument names. Deliberately small: only unambiguous keys, and 'query'
    means web search (the system prompt tells the model to search first)."""
    keys = set(args)
    for key, tool in (("expression", "calculator"), ("code", "python"), ("url", "fetch_page"),
                      ("title", "wikipedia"), ("max_results", "search"), ("query", "search")):
        if key in keys:
            return tool
    return None


# ---------------------------------------------------------------- Gemini
def _call_gemini(model, messages, system, images, max_tokens, json_mode) -> str:
    if not config.GEMINI_API_KEY:
        raise LLMError("GEMINI_API_KEY not set")
    contents = []
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        parts = [{"text": m["content"]}]
        if images and i == last_user:
            for mime, data in images:
                parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}})
        contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})

    # Temperature is deliberately left at the server default for Gemini.
    gen_cfg: dict = {"maxOutputTokens": max_tokens}
    if json_mode and config.GEMINI_JSON_MODE:
        gen_cfg["responseMimeType"] = "application/json"
    payload: dict = {"contents": contents, "generationConfig": gen_cfg}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    data = _post_with_retry(url, {"x-goog-api-key": config.GEMINI_API_KEY}, payload, "gemini")
    cand = (data.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        rescued = _recover_gemini(cand)
        if rescued:
            log.info("gemini: recovered a malformed native call")
            return rescued
        why = cand.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason")
        raise LLMError(
            f"gemini returned empty text (finishReason={why}, finishMessage={str(cand.get('finishMessage'))[:300]!r}, "
            f"usage={data.get('usageMetadata')}). "
            "MAX_TOKENS here means hidden thinking used the whole output budget."
        )
    return text


# ---------------------------------------------------------------- Groq
def _call_groq(model, messages, system, images, max_tokens, json_mode, temperature) -> str:
    if not config.GROQ_API_KEY:
        raise LLMError("GROQ_API_KEY not set")
    if images:
        raise LLMError("groq model in this chain does not take images")
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload: dict = {
        "model": model,
        "messages": msgs,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    # No response_format=json_object: it makes Groq reject the whole call when a reasoning model
    # runs out of budget. We ask for JSON in the prompt and parse leniently (jsonutil) instead.
    if config.GROQ_REASONING_EFFORT:
        payload["reasoning_effort"] = config.GROQ_REASONING_EFFORT
    try:
        data = _post_with_retry(
            "https://api.groq.com/openai/v1/chat/completions",
            {"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            payload,
            "groq",
        )
    except _ToolCallRejected as r:
        log.info("groq: recovered a rejected native tool call")
        return r.text
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    if not text.strip():
        rescued = _recover_groq(msg)
        if rescued:
            log.info("groq: recovered JSON from the reasoning channel")
            return rescued
        raise LLMError(
            f"groq returned empty text (finish_reason={choice.get('finish_reason')}, "
            f"message_keys={sorted(msg)}, reasoning={str(msg.get('reasoning'))[:300]!r}, "
            f"usage={data.get('usage')})"
        )
    return text


# ---------------------------------------------------------------- public API
def chat(
    messages: list[dict],
    *,
    system: Optional[str] = None,
    images: Optional[list[tuple[str, bytes]]] = None,  # [(mime_type, raw_bytes), ...]
    temperature: float = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
    chain: Optional[list[str]] = None,
    use_cache: Optional[bool] = None,
) -> LLMResult:
    chain = chain or config.LLM_CHAIN
    use_cache = config.USE_CACHE if use_cache is None else use_cache
    images = images or []

    # Cache key = the request itself (not the provider), so a rerun is free and stable
    # no matter which provider answered the first time.
    key_obj = {
        "messages": messages,
        "system": system,
        "images": [(m, hashlib.sha256(d).hexdigest()) for m, d in images],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "json_mode": json_mode,
    }
    if use_cache:
        hit = cache.get("llm", key_obj)
        if hit:
            return LLMResult(hit["text"], hit["provider"], hit["model"], cached=True)

    errors: list[str] = []
    for entry in chain:
        provider, _, model = entry.partition(":")
        try:
            if provider == "gemini":
                text = _call_gemini(model, messages, system, images, max_tokens, json_mode)
            elif provider == "groq":
                text = _call_groq(model, messages, system, images, max_tokens, json_mode, temperature)
            else:
                raise LLMError(f"unknown provider '{provider}'")
        except LLMError as e:  # includes ProviderExhausted -> try the next provider
            log.warning("provider %s failed: %s", entry, e)
            errors.append(f"{entry}: {e}")
            continue
        result = LLMResult(text, provider, model)
        if use_cache:
            cache.put("llm", key_obj, {"text": text, "provider": provider, "model": model})
        return result

    raise LLMError("all providers failed -> " + " | ".join(errors))
