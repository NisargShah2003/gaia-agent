"""Media tools with the Gemini HTTP call faked (no network, no key)."""
import base64
import pytest
from src import config, llm, tools
from src.tools import files, media


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(files, "FILES_DIR", tmp_path / "files")
    (tmp_path / "files").mkdir()
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(config, "LLM_CHAIN", ["gemini:m-one", "groq:x", "gemini:m-two"])
    monkeypatch.delenv("MEDIA_CHAIN", raising=False)


class Fake:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, headers, payload, provider):
        self.calls.append((url, payload))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return {"candidates": [{"content": {"parts": [{"text": r}]}, "finishReason": "STOP"}]}


def audio(tmp_path, name="a.mp3"):
    p = tmp_path / "files" / f"t__{name}"
    p.write_bytes(b"ID3fake-audio-bytes")
    return p


def test_transcribe_sends_audio_inline_and_returns_text(tmp_path, monkeypatch):
    p = audio(tmp_path)
    fake = Fake("two cups of flour")
    monkeypatch.setattr(llm, "_post_with_retry", fake)
    out = tools.run_tool("transcribe_audio", {}, {"file_path": str(p)})
    assert out == "two cups of flour"
    url, payload = fake.calls[0]
    assert "m-one:generateContent" in url                      # first gemini model; groq entry skipped
    inline = payload["contents"][0]["parts"][0]["inline_data"]
    assert inline["mime_type"] == "audio/mp3"
    assert base64.b64decode(inline["data"]) == b"ID3fake-audio-bytes"


def test_media_falls_over_to_next_gemini_model_and_caches(tmp_path, monkeypatch):
    p = audio(tmp_path)
    fake = Fake(llm.ProviderExhausted("m-one busy"), "hello")
    monkeypatch.setattr(llm, "_post_with_retry", fake)
    assert tools.run_tool("transcribe_audio", {}, {"file_path": str(p)}) == "hello"
    assert "m-two:generateContent" in fake.calls[1][0]
    assert tools.run_tool("transcribe_audio", {}, {"file_path": str(p)}) == "hello"   # cache hit
    assert len(fake.calls) == 2


def test_media_error_is_an_observation_not_a_crash(tmp_path, monkeypatch):
    p = audio(tmp_path)
    monkeypatch.setattr(llm, "_post_with_retry", Fake(llm.LLMError("a"), llm.LLMError("b")))
    out = tools.run_tool("transcribe_audio", {}, {"file_path": str(p)})
    assert out.startswith("ERROR") and "m-one" in out and "m-two" in out


def test_describe_image_sends_image_and_question(tmp_path, monkeypatch):
    p = tmp_path / "files" / "t__x.png"
    p.write_bytes(b"\x89PNGfake")
    fake = Fake("a white king on e1")
    monkeypatch.setattr(llm, "_post_with_retry", fake)
    out = tools.run_tool("describe_image", {"question": "where is the white king?"}, {"file_path": str(p)})
    assert out == "a white king on e1"
    parts = fake.calls[0][1]["contents"][0]["parts"]
    assert parts[0]["inline_data"]["mime_type"] == "image/png" and "white king" in parts[1]["text"]


def test_describe_video_uses_file_uri_and_cleans_url(monkeypatch):
    fake = Fake("3 species")
    monkeypatch.setattr(llm, "_post_with_retry", fake)
    out = tools.run_tool("describe_video", {"url": "https://www.youtube.com/watch?v=L1vXCYZAYYM&t=5s",
                                            "question": "how many species at once?"}, {})
    assert out == "3 species"
    part = fake.calls[0][1]["contents"][0]["parts"][0]
    assert part == {"file_data": {"file_uri": "https://www.youtube.com/watch?v=L1vXCYZAYYM"}}
    assert "ERROR" in tools.run_tool("describe_video", {"url": "https://example.com/x"}, {})


def test_media_refuses_wrong_types_missing_and_foreign_paths(tmp_path):
    assert "no attached file" in tools.run_tool("transcribe_audio", {}, {})
    txt = tmp_path / "files" / "t__a.txt"
    txt.write_text("x")
    assert "unsupported" in tools.run_tool("transcribe_audio", {}, {"file_path": str(txt)})
    other = tmp_path / "elsewhere.mp3"
    other.write_bytes(b"x")
    assert "only the attached" in tools.run_tool("transcribe_audio", {"path": str(other)}, {})


def test_no_key_is_a_clean_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    p = audio(tmp_path)
    assert "GEMINI_API_KEY" in tools.run_tool("transcribe_audio", {}, {"file_path": str(p)})


def test_youtube_transcript_blocked_points_to_describe_video(monkeypatch):
    import sys, types
    mod = types.ModuleType("youtube_transcript_api")

    class Api:
        def fetch(self, vid, languages=None):
            raise RuntimeError("RequestBlocked")
    mod.YouTubeTranscriptApi = Api
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", mod)
    out = tools.run_tool("youtube_transcript", {"url": "https://youtu.be/1htKBjuUWec"}, {})
    assert out.startswith("ERROR") and "describe_video" in out


def test_youtube_transcript_formats_lines(monkeypatch):
    import sys, types
    mod = types.ModuleType("youtube_transcript_api")

    class S:
        def __init__(self, start, text): self.start, self.text = start, text

    class Api:
        def fetch(self, vid, languages=None):
            return [S(0.0, "hello"), S(65.5, "world")]
    mod.YouTubeTranscriptApi = Api
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", mod)
    out = tools.run_tool("youtube_transcript", {"url": "https://youtu.be/1htKBjuUWec"}, {})
    assert "[0:00] hello" in out and "[1:05] world" in out
