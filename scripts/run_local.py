"""Run the agent locally. No submission happens here.

    python -m scripts.run_local                 # all questions in data/questions.json, sequentially
    python -m scripts.run_local --only 3 5      # by position (1-based)
    python -m scripts.run_local --task <id>     # by task_id
Per-question traces land in logs/<task_id>.json.
"""
import argparse
import json

from src import config
from src.graph import run_question

ap = argparse.ArgumentParser()
ap.add_argument("--only", type=int, nargs="*")
ap.add_argument("--task", nargs="*")
args = ap.parse_args()

qs = json.loads((config.DATA_DIR / "questions.json").read_text())
if args.only:
    qs = [q for i, q in enumerate(qs, 1) if i in args.only]
if args.task:
    qs = [q for q in qs if q["task_id"] in args.task]

results = []
for q in qs:  # sequential on purpose: free-tier rate limits
    out = run_question(q)
    results.append(out)
    flag = " [fallback]" if out["used_fallback"] else ""
    print(f"{out['task_id'][:8]}  {out['category']:11} {out['steps']} steps {out['seconds']:>5}s{flag}\n"
          f"   Q: {q['question'][:100]!r}\n   A: {out['answer']!r}")

(config.DATA_DIR / "last_run.json").write_text(
    json.dumps([{"task_id": r["task_id"], "submitted_answer": r["answer"]} for r in results], indent=2))
