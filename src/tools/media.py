"""Media tools, all through the Gemini REST API (free tier, same key as the main agent):

  transcribe_audio  attached .mp3/.wav/... -> transcript        (audio sent inline, <20 MB)
  describe_image    attached image + a question -> answer       (image sent inline)
  describe_video    public YouTube URL + a question -> answer   (Google fetches the video, so
                    YouTube's block on cloud IPs does not affect us)
  youtube_transcript  captions via youtube-transcript-api; works from a home connection, usually
                    blocked from cloud IPs such as a Hugging Face Space (the agent is told to fall
                    back to describe_video)

The main agent never depends on any of these: they are optional tools, and a failure is just an
observation string. Reuses llm._post_with_retry so throttling / backoff / Retry-After behave the
same as for normal LLM calls. Results are cached on disk (key includes the file's hash).
"""
from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

from .. import cache, config, llm
from . import files as _files
from .base import register

AUDIO_MIME = {".mp3": "audio/mp3", ".wav": "audio/wav", ".ogg": "audio/ogg", ".flac": "audio/flac",
              ".aac": "audio/aac", ".m4a": "audio/mp4"}  # .m4a is best-effort: not in Google's list
IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
              ".gif": "image/gif", ".webp": "image/webp"}
MAX_INLINE_BYTES = 15 * 1024 * 1024  # inline requests are capped at 20 MB in total, base64 adds a third
_YT_ID_RE = re.compile(r"(?:youtube\.com/watch\?(?:[^#\s]*&)?v=|youtu\.be/)([\w-]{6,})", re.I)


def _models() -> list[str]:
    """Gemini models to try, in order: MEDIA_CHAIN from .env, else the gemini entries of LLM_CHAIN."""
    import os
    raw = os.getenv("MEDIA_CHAIN", "")
    entries = [s.strip() for s in raw.split(",") if s.strip()] or config.LLM_CHAIN
    return [e.partition(":")[2] for e in entries if e.startswith("gemini:")]


def _generate(parts: list[dict], system: str | None = None) -> tuple[str, str]:
    """Send one request to the first Gemini model that works. Returns (text, model)."""
    if not config.GEMINI_API_KEY:
        raise llm.LLMError("GEMINI_API_KEY not set")
    models = _models()
    if not models:
        raise llm.LLMError("no gemini model in MEDIA_CHAIN / LLM_CHAIN")
    errors = []
    for model in models:
        payload: dict = {"contents": [{"role": "user", "parts": parts}],
                         "generationConfig": {"maxOutputTokens": config.AGENT_MAX_TOKENS}}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            data = llm._post_with_retry(url, {"x-goog-api-key": config.GEMINI_API_KEY}, payload, "gemini")
        except llm.LLMError as e:
            errors.append(f"{model}: {e}")
            continue
        cand = (data.get("candidates") or [{}])[0]
        cparts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in cparts if not p.get("thought")).strip()
        if text:
            return text, model
        errors.append(f"{model}: empty reply (finishReason={cand.get('finishReason')})")
    raise llm.LLMError(" | ".join(errors))


def _cached(kind: str, ident: str, prompt: str, compute) -> str:
    key = {"kind": kind, "id": ident, "prompt": prompt}
    if config.USE_CACHE:
        hit = cache.get("media", key)
        if hit is not None:
            return hit
    out = compute()
    if config.USE_CACHE:
        cache.put("media", key, out)
    return out


def _resolve(ctx: dict, path: str | None, exts: dict) -> Path | str:
    target = Path(path) if path else (Path(ctx["file_path"]) if ctx.get("file_path") else None)
    if target is None:
        return "ERROR: there is no attached file for this question."
    allowed = (ctx.get("file_path") and target.resolve() == Path(ctx["file_path"]).resolve()) or \
        _files.FILES_DIR.resolve() in target.resolve().parents
    if not allowed:
        return "ERROR: only the attached file (or files in data/files) can be opened."
    if not target.exists():
        return f"ERROR: file not found: {target.name}"
    if target.suffix.lower() not in exts:
        return f"ERROR: unsupported file type {target.suffix}; supported: {', '.join(exts)}"
    if target.stat().st_size > MAX_INLINE_BYTES:
        return "ERROR: file is too large to send inline (limit about 15 MB)."
    return target


def _inline_part(target: Path, mime: str) -> dict:
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(target.read_bytes()).decode()}}


# ------------------------------------------------------------------ tools
@register(
    "transcribe_audio",
    'Transcribe the attached audio file (speech to text). args: {"focus": "optional: what to listen for"}. '
    "Returns the transcript word for word, numbers as spoken. Reason over the transcript yourself afterwards.",
)
def transcribe_audio(ctx: dict, focus: str | None = None, path: str | None = None) -> str:
    target = _resolve(ctx, path, AUDIO_MIME)
    if isinstance(target, str):
        return target
    prompt = ("Transcribe this audio verbatim, in the original language. Write numbers, names and "
              "page/ingredient lists exactly as spoken. Output only the transcript, no commentary.")
    if focus:
        prompt += f" Pay particular attention to: {focus}"
    sha = hashlib.sha256(target.read_bytes()).hexdigest()

    def run() -> str:
        text, model = _generate([_inline_part(target, AUDIO_MIME[target.suffix.lower()]), {"text": prompt}])
        return text

    return _cached("audio", sha, prompt, run)


@register(
    "describe_image",
    'Look at the attached image and answer a question about it. args: {"question": "what to find out"}. '
    "Ask for specific things (all text, positions, counts); describe-only answers lose detail.",
)
def describe_image(ctx: dict, question: str = "Describe this image in detail, including any text.",
                   path: str | None = None) -> str:
    target = _resolve(ctx, path, IMAGE_MIME)
    if isinstance(target, str):
        return target
    prompt = f"{question}\nBe precise. If something is unclear or not visible, say so instead of guessing."
    sha = hashlib.sha256(target.read_bytes()).hexdigest()

    def run() -> str:
        text, _ = _generate([_inline_part(target, IMAGE_MIME[target.suffix.lower()]), {"text": prompt}])
        return text

    return _cached("image", sha, prompt, run)


@register(
    "describe_video",
    'Watch a public YouTube video (sound and picture) and answer a question about it. args: {"url": '
    '"https://www.youtube.com/watch?v=...", "question": "what to find out"}. Slow and rate-limited: ask one '
    "precise question. For counting questions, ask for a timeline of counts, not just the maximum.",
)
def describe_video(ctx: dict, url: str, question: str = "Summarize this video.") -> str:
    m = _YT_ID_RE.search(url or "")
    if not m:
        return "ERROR: url must be a youtube.com/watch?v=... or youtu.be/... link."
    clean = f"https://www.youtube.com/watch?v={m.group(1)}"
    prompt = f"{question}\nBe precise. If you cannot tell from the video, say so instead of guessing."

    def run() -> str:
        text, _ = _generate([{"file_data": {"file_uri": clean}}, {"text": prompt}])
        return text

    return _cached("video", clean, prompt, run)


@register(
    "youtube_transcript",
    'Captions (spoken words only, no picture) of a YouTube video. args: {"url": "https://www.youtube.com/watch?v=..."}. '
    "Fast and free, but often blocked when running on a cloud server: if it returns ERROR, use describe_video.",
    cache=True,
)
def youtube_transcript(ctx: dict, url: str, start: int = 0) -> str:
    from .textutil import window

    m = _YT_ID_RE.search(url or "")
    if not m:
        return "ERROR: url must be a youtube.com/watch?v=... or youtu.be/... link."
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return "ERROR: youtube-transcript-api is not installed; use describe_video."
    try:
        fetched = YouTubeTranscriptApi().fetch(m.group(1), languages=["en"])
    except Exception as e:  # noqa: BLE001  -- RequestBlocked, IpBlocked, TranscriptsDisabled, ...
        return f"ERROR: could not get captions ({type(e).__name__}); use describe_video instead."
    lines = []
    for s in fetched:
        t, text = (s.start, s.text) if hasattr(s, "start") else (s["start"], s["text"])
        lines.append(f"[{int(t) // 60}:{int(t) % 60:02d}] {text}")
    return window("\n".join(lines), start=start)
