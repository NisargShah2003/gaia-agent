---
title: GAIA agent (LangGraph, free stack)
emoji: 🕵️
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
python_version: "3.12"
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
---

# GAIA agent — LangGraph, free-tier stack

An agent for the Hugging Face Agents Course (Unit 4) that answers GAIA Level 1 questions
using only free services. Exact-match scoring, so the design puts as much effort into
*routing*, *verification* and *answer formatting* as into the LLM call.

## Architecture
```
prepare -> agent <-> tools
             |
          verifier --(problems)--> agent (one retry)
             |
          formatter -> answer          fallback (budget exhausted / LLM down) -> formatter
```
| Piece | Job |
|---|---|
| `router.py` | Regex-first classifier: attachment type, YouTube/URL, reasoning keywords. Chooses the tool allow-list. |
| `llm.py` | Disk cache -> Gemini -> Groq -> Gemini-Lite, retry/backoff, honours `Retry-After`, fails over on long waits. |
| `graph.py` | LangGraph state machine; every step is appended to a per-question trace in `logs/`. |
| `verifier.py` | Free rule checks (empty, refusal, too long, "how many" needs a number). |
| `formatter.py` | Strips only what is never part of an answer (prefixes, quotes, trailing period, thousands commas). |
| `tools/` | calculator (AST, no eval) · search · wikipedia · fetch_page · `python` (sandboxed subprocess: scrubbed env, timeout, no network / outside writes) · `read_file` (xlsx, csv, pdf, docx, txt; LlamaIndex as loader only) · `transcribe_audio`, `describe_image`, `describe_video` (Gemini, optional) · `youtube_transcript` (captions, optional). |

## Run
```
pip install -r requirements.txt
cp .env.example .env        # add keys
python -m scripts.check_llm       # which model IDs work for you?
python -m scripts.fetch_questions # download questions + files, print category table
python -m scripts.fetch_files_from_gaia   # attachments from the gated GAIA dataset (needs HF login)
python -m scripts.check_tools [--live]    # smoke-test the python / file / media tools
python -m scripts.run_local --only 1
pytest
```
Model IDs and free-tier limits change often; they are config (`LLM_CHAIN`), not code.
