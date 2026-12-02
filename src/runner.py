"""Run every question and report progress. UI-free, so app.py stays thin and this is testable."""
from __future__ import annotations

import json
from typing import Callable, Iterator

from . import config


def run_all(questions: list[dict], run_question: Callable[[dict], dict]) -> Iterator[tuple[str, list[dict], list[dict]]]:
    """Yields (status, table_rows, answers) after every question, sequentially (free-tier rate limits).
    A crashing question yields an empty answer instead of stopping the run. The answers are also
    written to data/last_run.json, the same file scripts.run_local writes."""
    rows: list[dict] = []
    answers: list[dict] = []
    n = len(questions)
    for i, q in enumerate(questions, 1):
        yield f"Running question {i}/{n} ...", rows, answers
        try:
            out = run_question(q)
            answer, cat, fb = str(out.get("answer", "")), out.get("category", "?"), bool(out.get("used_fallback"))
        except Exception as e:  # noqa: BLE001
            answer, cat, fb = "", f"CRASH {type(e).__name__}", True
        answers.append({"task_id": q["task_id"], "submitted_answer": answer})
        rows = rows + [{"#": i, "task_id": q["task_id"][:8], "category": cat, "guess (fallback)": fb,
                        "question": q["question"][:70].replace("\n", " "), "answer": answer}]
    try:
        (config.DATA_DIR / "last_run.json").write_text(json.dumps(answers, indent=2))
    except OSError:
        pass
    done_fb = sum(r["guess (fallback)"] for r in rows)
    yield f"Finished {n} questions ({done_fb} were fallback guesses). Review the table, then press Submit.", rows, answers
