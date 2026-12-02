"""Submit the answers of your last local run (data/last_run.json) to the scoring API.

    python -m scripts.submit --username YOUR_HF_USERNAME --code-url https://huggingface.co/spaces/YOU/SPACE/tree/main

--code-url is the public link to your code (your Space's .../tree/main, or your GitHub repo).
Add --dry-run to see what would be sent without sending anything.
"""
import argparse
import json
import sys

from src import config
from src.submit import submit_answers

ap = argparse.ArgumentParser()
ap.add_argument("--username", required=True)
ap.add_argument("--code-url", required=True)
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

path = config.DATA_DIR / "last_run.json"
if not path.exists():
    sys.exit("data/last_run.json not found: run  python -m scripts.run_local  (all questions) first.")
answers = json.loads(path.read_text())
qs = json.loads((config.DATA_DIR / "questions.json").read_text())
if len(answers) != len(qs):
    sys.exit(f"last_run.json has {len(answers)} answers but there are {len(qs)} questions. "
             "It probably comes from a partial run (--only); run all questions first.")
print(f"{len(answers)} answers for user {args.username!r}, code link {args.code_url}")
for a in answers:
    print(f"  {a['task_id'][:8]}  {a['submitted_answer']!r}")
if args.dry_run:
    sys.exit("(dry run: nothing sent)")
ok, msg = submit_answers(args.username, args.code_url, answers)
print(("OK  " if ok else "FAIL  ") + msg)
sys.exit(0 if ok else 1)
