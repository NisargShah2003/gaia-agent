"""Copy the task attachments from the gated GAIA dataset into data/files/.

    python -m scripts.fetch_files_from_gaia

Why: the course API's /files/{task_id} returned 404 for every attachment, so we take the same
files from the official dataset (gaia-benchmark/GAIA, 2023/validation/<file_name>) and store them
with the same name the API downloader uses: data/files/<task_id>__<file_name>.

Needs: you accepted the dataset terms on its Hugging Face page, and a token, either
`huggingface-cli login` once, or HF_TOKEN=hf_... in .env. A read-only token is enough.
Only the files listed in data/questions.json are fetched (not the whole dataset), and files that
are already there are skipped, so it is safe to rerun.
"""
from __future__ import annotations

import json
import shutil
import sys

from src import config
from src.tools.files import FILES_DIR

REPO = "gaia-benchmark/GAIA"
SUBFOLDER = "2023/validation"


def main(download=None) -> int:
    """`download` is injectable for tests; by default it is huggingface_hub.hf_hub_download."""
    if download is None:
        try:
            from huggingface_hub import hf_hub_download as download
        except ImportError:
            print("huggingface_hub is not installed: pip install huggingface_hub")
            return 2

    qs = json.loads((config.DATA_DIR / "questions.json").read_text(encoding="utf-8"))
    wanted = [(q["task_id"], q["file_name"]) for q in qs if q.get("file_name")]
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    for task_id, fn in wanted:
        dest = FILES_DIR / f"{task_id}__{fn}"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"have  {fn}")
            continue
        try:
            p = download(REPO, f"{SUBFOLDER}/{fn}", repo_type="dataset")
            shutil.copy(p, dest)
            print(f"ok    {fn}  ({dest.stat().st_size} bytes)")
        except Exception as e:  # noqa: BLE001
            failed += 1
            name = type(e).__name__
            hint = ""
            if name in ("GatedRepoError", "RepositoryNotFoundError") or "401" in str(e) or "403" in str(e):
                hint = "  -> accept the terms at https://huggingface.co/datasets/gaia-benchmark/GAIA and log in"
            elif name == "EntryNotFoundError" or "404" in str(e):
                hint = f"  -> '{SUBFOLDER}/{fn}' is not in the dataset; check the file name in questions.json"
            print(f"FAIL  {fn}: {name}: {str(e)[:160]}{hint}")
    print(f"\n{len(wanted) - failed}/{len(wanted)} attachment files are in {FILES_DIR}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
