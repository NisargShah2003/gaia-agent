"""Smoke-test the new tools on YOUR machine (I could not call Gemini/YouTube from my sandbox).

    python -m scripts.check_tools            # offline-safe: python sandbox + read_file on your real files
    python -m scripts.check_tools --live     # also: Gemini audio / image / YouTube + captions (uses free quota)

Each line prints OK / FAIL / SKIP. Paste the output back if anything fails.
"""
import argparse
import json
import sys

from src import config, tools
from src.tools.files import FILES_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--live", action="store_true")
args = ap.parse_args()

qs = json.loads((config.DATA_DIR / "questions.json").read_text(encoding="utf-8"))
by_ext = {}
for q in qs:
    fn = q.get("file_name")
    if fn:
        p = FILES_DIR / f"{q['task_id']}__{fn}"
        by_ext.setdefault(p.suffix.lower(), (q, p))

bad = 0


def show(name, ok, detail=""):
    global bad
    bad += (ok is False)
    print(f"{'OK  ' if ok else 'SKIP' if ok is None else 'FAIL'}  {name}  {detail[:230]!r}")


out = tools.run_tool("python", {"code": "import pandas as pd\nprint(pd.Series([1,2,3]).sum())"}, {})
show("python: pandas works", out == "6", out)
out = tools.run_tool("python", {"code": "import socket\nsocket.create_connection(('example.com',80),2)"}, {})
show("python: network is blocked", "blocked" in out, out)

for ext in (".xlsx", ".py"):
    q, p = by_ext.get(ext, (None, None))
    if not p or not p.exists():
        show(f"read_file {ext}", None, "file not in data/files yet (run scripts.fetch_files_from_gaia)")
        continue
    ctx = {"file_path": str(p)}
    out = tools.run_tool("read_file", {}, ctx)
    show(f"read_file {ext}", not out.startswith("ERROR"), out.replace("\n", " / "))
    if ext == ".py":
        out = tools.run_tool("python", {"run_attached": True}, ctx)
        show("python: run attached .py", not out.startswith("ERROR"), out)

if not args.live:
    print("\n(add --live to test Gemini audio/image/video and YouTube captions)")
    sys.exit(1 if bad else 0)

q, p = by_ext.get(".mp3", (None, None))
if p and p.exists():
    out = tools.run_tool("transcribe_audio", {}, {"file_path": str(p)})
    show("transcribe_audio (mp3)", not out.startswith("ERROR"), out)
else:
    show("transcribe_audio", None, "no mp3 in data/files")
q, p = by_ext.get(".png", (None, None))
if p and p.exists():
    out = tools.run_tool("describe_image", {"question": "What is in this image?"}, {"file_path": str(p)})
    show("describe_image (png)", not out.startswith("ERROR"), out)
else:
    show("describe_image", None, "no png in data/files")
yt = next((q["question"] for q in qs if "youtube.com/watch" in q["question"]), None)
if yt:
    import re
    url = re.search(r"https://www\.youtube\.com/watch\?v=[\w-]+", yt).group(0)
    out = tools.run_tool("youtube_transcript", {"url": url}, {})
    show("youtube_transcript (captions)", not out.startswith("ERROR"), out.replace("\n", " / "))
    out = tools.run_tool("describe_video", {"url": url, "question": "Describe this video in two sentences."}, {})
    show("describe_video (Gemini reads the URL)", not out.startswith("ERROR"), out)
sys.exit(1 if bad else 0)
