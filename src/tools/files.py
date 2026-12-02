"""Task-file download + the read_file tool (xlsx, csv, pdf, docx, txt, code).

LlamaIndex is used only as a *loader* (PDF, DOCX). If it is missing or fails on your Python
version, plain pypdf / python-docx take over, so read_file keeps working either way. Excel goes
through pandas directly: LlamaIndex's Excel reader drops sheet names and row structure, and the
agent needs both.
"""
from __future__ import annotations

from pathlib import Path

import requests

from .. import config
from .base import register
from .textutil import window

FILES_DIR = config.DATA_DIR / "files"

_TEXT_EXTS = {".txt", ".md", ".json", ".csv", ".tsv", ".py", ".js", ".java", ".cpp", ".html", ".xml", ".yaml", ".yml"}
_EXCEL_EXTS = {".xlsx", ".xlsm", ".xls"}


def download_task_file(task_id: str, file_name: str) -> Path:
    """GET {API}/files/{task_id} -> data/files/<task_id>__<file_name>. Skips if present."""
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    dest = FILES_DIR / f"{task_id}__{Path(file_name).name}"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    try:
        r = requests.get(f"{config.SCORING_API_URL}/files/{task_id}", timeout=config.HTTP_TIMEOUT_S)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return dest
    except requests.RequestException:
        # The course API's /files endpoint is unreliable (404 for everyone). Fall back to the official
        # GAIA dataset: needs HF_TOKEN of an account that accepted the dataset terms. The file stays on
        # the machine running the agent; we never commit or republish it.
        if fetch_from_gaia(file_name, dest):
            return dest
        raise


GAIA_REPO, GAIA_SUBFOLDER = "gaia-benchmark/GAIA", "2023/validation"


def fetch_from_gaia(file_name: str, dest: Path, download=None) -> bool:
    """Copy one attachment from the gated GAIA dataset to `dest`. Returns False on any failure."""
    try:
        if download is None:
            from huggingface_hub import hf_hub_download as download
        import shutil

        shutil.copy(download(GAIA_REPO, f"{GAIA_SUBFOLDER}/{Path(file_name).name}", repo_type="dataset"), dest)
        return dest.exists() and dest.stat().st_size > 0
    except Exception:  # noqa: BLE001  -- no token, terms not accepted, not found, offline ...
        return False


# ------------------------------------------------------------------ loaders
def _load_excel(path: Path) -> str:
    import pandas as pd

    sheets = pd.read_excel(path, sheet_name=None, header=None)  # header=None: lose nothing
    out = []
    for name, df in sheets.items():
        out.append(f"## Sheet: {name}  ({df.shape[0]} rows x {df.shape[1]} columns; row 1 is the first line below)")
        for row in df.itertuples(index=False):
            out.append(" | ".join("" if _isnan(v) else str(v) for v in row))
    return "\n".join(out)


def _isnan(v) -> bool:
    try:
        return v != v  # NaN is the only value not equal to itself
    except Exception:  # noqa: BLE001
        return False


def _load_pdf(path: Path) -> str:
    try:
        from llama_index.readers.file import PDFReader

        docs = PDFReader().load_data(path)
        text = "\n".join(f"--- page {i} ---\n{d.text}" for i, d in enumerate(docs, 1))
        if text.strip():
            return text
    except Exception:  # noqa: BLE001  -- fall back to pypdf below
        pass
    from pypdf import PdfReader

    pages = PdfReader(str(path)).pages
    return "\n".join(f"--- page {i} ---\n{p.extract_text() or ''}" for i, p in enumerate(pages, 1))


def _load_docx(path: Path) -> str:
    try:
        from llama_index.readers.file import DocxReader

        docs = DocxReader().load_data(path)
        text = "\n".join(d.text for d in docs)
        if text.strip():
            return text
    except Exception:  # noqa: BLE001
        pass
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        parts += [" | ".join(c.text for c in row.cells) for row in t.rows]
    return "\n".join(parts)


def load_file_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXCEL_EXTS:
        return _load_excel(path)
    if ext == ".pdf":
        return _load_pdf(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext in _TEXT_EXTS:
        return path.read_text(encoding="utf-8", errors="replace")
    if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac"):
        return "ERROR: this is an audio file; use transcribe_audio."
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
        return "ERROR: this is an image; use describe_image."
    return f"ERROR: read_file does not support {ext or 'this file type'} files."


# ------------------------------------------------------------------ the tool
def _allowed(path: Path, ctx: dict) -> bool:
    p = path.resolve()
    if ctx.get("file_path") and p == Path(ctx["file_path"]).resolve():
        return True
    try:
        p.relative_to(FILES_DIR.resolve())
        return True
    except ValueError:
        return False


@register(
    "read_file",
    'Read the attached file as text. args: {"path": "optional, defaults to the attached file", "find": '
    '"optional keyword(s) separated by |", "start": 0}. Excel shows every sheet as rows of "a | b | c" '
    "(row 1 first). Output is cut to a few thousand characters: use find/start to look around, and use the "
    "python tool (pandas) for sums, counts and filtering over big tables.",
)
def read_file(ctx: dict, path: str | None = None, find: str | None = None, start: int = 0) -> str:
    target = Path(path) if path else (Path(ctx["file_path"]) if ctx.get("file_path") else None)
    if target is None:
        return "ERROR: there is no attached file for this question."
    if not target.exists():
        return f"ERROR: file not found: {target}"
    if not _allowed(target, ctx):
        return "ERROR: read_file may only open the attached file or files in data/files."
    text = load_file_text(target)
    if text.startswith("ERROR"):
        return text
    if not text.strip():
        return "(the file has no extractable text; it may be scanned or image-only)"
    return f"[file: {target.name}]\n" + window(text, start=start, find=find)
