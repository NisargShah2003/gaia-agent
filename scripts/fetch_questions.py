"""Download the 20 questions + attachments, route each one, and print a coverage table.

    python -m scripts.fetch_questions

Writes data/questions.json and downloads attachments to data/files/.
The category column is only the router's guess from regex signals -- skim the full text
yourself once; some 'web' questions will turn out to need audio/video, and that is exactly
what this table is for.
"""
import json
from collections import Counter

import requests

from src import config
from src.router import route_question
from src.tools.files import download_task_file

r = requests.get(f"{config.SCORING_API_URL}/questions", timeout=60)
r.raise_for_status()
questions = r.json()
(config.DATA_DIR / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False))

rows, counts = [], Counter()
for i, q in enumerate(questions, 1):
    fname = q.get("file_name") or None
    if fname:
        try:
            download_task_file(q["task_id"], fname)
        except Exception as e:  # noqa: BLE001
            print(f"  !! could not download file for {q['task_id']}: {e}")
    route = route_question(q["question"], fname)
    counts[route.category] += 1
    rows.append((i, route.category, route.confidence, fname or "-", q["question"].replace("\n", " ")[:90]))

print(f"\n{len(questions)} questions\n")
print(f"{'#':>2}  {'category':11} {'conf':4}  {'file':28} question")
for i, cat, conf, fname, text in rows:
    print(f"{i:>2}  {cat:11} {conf:4}  {fname[:28]:28} {text}")
print("\nCoverage by category:")
for cat, n in counts.most_common():
    print(f"  {cat:11} {n}")
