"""Tool registry. A tool is a plain function  fn(ctx: dict, **args) -> str.

Every result is truncated before it goes back to the model, and every exception becomes an
observation string (so one bad tool call never crashes a whole question).
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable

from .. import cache, config


@dataclass
class Tool:
    name: str
    description: str  # shown to the LLM: what it does + argument names
    fn: Callable[..., str]
    cache: bool = False  # cache results on disk (use for slow / rate-limited / network tools)


REGISTRY: dict[str, Tool] = {}


def register(name: str, description: str, cache: bool = False):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, fn, cache)
        return fn

    return deco


def truncate(text: str, limit: int | None = None) -> str:
    limit = limit or config.MAX_TOOL_CHARS
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return f"{text[:head]}\n...[truncated {len(text) - limit} chars]...\n{text[-tail:]}"


def _check_args(tool: Tool, args: dict) -> tuple[dict, str | None, list[str]]:
    """Drop arguments the tool does not take (models invent some, e.g. 'topn'), and report
    missing required ones with a clear message. Returns (clean_args, error, dropped_names)."""
    params = inspect.signature(tool.fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return args, None, []
    names = [n for n in list(params)[1:]]  # first parameter is ctx
    clean = {k: v for k, v in args.items() if k in names}
    dropped = [k for k in args if k not in names]
    missing = [n for n in names if params[n].default is inspect.Parameter.empty and n not in clean]
    if missing:
        return clean, (f"ERROR: {tool.name} needs the argument(s) {', '.join(missing)}. "
                       f"Call it again with them filled in. Usage: {tool.description}"), dropped
    return clean, None, dropped


def run_tool(name: str, args: dict, ctx: dict) -> str:
    tool = REGISTRY.get(name)
    if tool is None:
        return f"ERROR: unknown tool '{name}'. Available: {', '.join(sorted(REGISTRY))}"
    args = args if isinstance(args, dict) else {}
    args, err, dropped = _check_args(tool, args)
    if err:
        return err
    note = f"\n[ignored unknown argument(s): {', '.join(dropped)}]" if dropped else ""
    key = {"tool": name, "args": args}
    if tool.cache and config.USE_CACHE:
        hit = cache.get("tools", key)
        if hit is not None:
            return truncate(hit) + note
    try:
        out = str(tool.fn(ctx, **args))
        if tool.cache and config.USE_CACHE and not out.startswith("ERROR"):
            cache.put("tools", key, out)  # only successes are cached
    except TypeError as e:
        return f"ERROR: bad arguments for {name}: {e}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {name} failed: {type(e).__name__}: {e}"
    return truncate(out) + note


def describe(allowed: list[str]) -> str:
    lines = [f"- {REGISTRY[n].name}: {REGISTRY[n].description}" for n in allowed if n in REGISTRY]
    return "\n".join(lines) if lines else "(no tools available)"


def missing_args(name: str, args: dict) -> list[str]:
    """Names of required arguments (besides ctx) that `args` does not provide."""
    import inspect

    params = list(inspect.signature(REGISTRY[name].fn).parameters.values())[1:]  # [0] is ctx
    return [p.name for p in params
            if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            and p.name not in (args or {})]
