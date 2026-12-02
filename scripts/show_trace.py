"""Print a readable step-by-step trace of logged questions.

    python -m scripts.show_trace            # every file in logs/
    python -m scripts.show_trace 8e867cd7   # one task (id prefix)
"""
import glob
import json
import sys

from src import config

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
for f in sorted(glob.glob(str(config.LOGS_DIR / f"{prefix}*.json"))):
    d = json.load(open(f))
    print("=" * 100)
    print(d["task_id"][:8], d["category"], f"{d['steps']} steps", f"{d['seconds']}s",
          "[FALLBACK]" if d["used_fallback"] else "")
    print("Q:", d["question"][:150].replace("\n", " "))
    print("A:", repr(d["answer"]))
    for t in d["trace"]:
        n = t["node"]
        if n == "agent":
            what = t.get("final") or (f"{t.get('tool')} {json.dumps(t.get('args'), ensure_ascii=False)[:120]}"
                                      if t.get("tool") else t.get("error") or
                                      ("PARSE_ERROR " + t.get("output", "")[:150] if t.get("parse_error") else
                                       f"BAD_TOOL {t.get('bad_tool')}"))
            print(f"  agent[{t.get('provider', '-')}{'*' if t.get('cached') else ''}]: {str(what)[:200]}")
        elif n == "tools":
            print(f"  tool  {t['tool']} ({t['seconds']}s): {t['observation'][:160]!r}")
        elif n in ("verifier", "fallback", "formatter", "CRASH"):
            print(f"  {n}: { {k: v for k, v in t.items() if k not in ('t', 'node')} }"[:300])
