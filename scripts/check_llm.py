"""Smoke-test every entry in LLM_CHAIN once, so you know which model IDs work for YOU.

    python -m scripts.check_llm
"""
import time

from src import config, llm

for entry in config.LLM_CHAIN:
    t0 = time.time()
    try:
        r = llm.chat(
            [{"role": "user", "content": "Reply with exactly the word: pong"}],
            chain=[entry], use_cache=False, max_tokens=512,
        )
        print(f"OK    {entry:45s} {time.time() - t0:5.1f}s  -> {r.text.strip()[:40]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL  {entry:45s} {time.time() - t0:5.1f}s  -> {str(e)[:200]}")
