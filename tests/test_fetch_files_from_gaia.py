import json
import pytest
from src import config
from src.tools import files
from scripts import fetch_files_from_gaia as ff


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ff, "FILES_DIR", tmp_path / "files")
    (tmp_path / "questions.json").write_text(json.dumps([
        {"task_id": "t1", "question": "q", "file_name": "a.mp3"},
        {"task_id": "t2", "question": "q", "file_name": ""},
        {"task_id": "t3", "question": "q", "file_name": "b.xlsx"},
    ]))
    src = tmp_path / "hub"
    src.mkdir()
    (src / "a.mp3").write_bytes(b"AUDIO")
    (src / "b.xlsx").write_bytes(b"XLSX")
    return src


def test_copies_with_api_style_names_and_skips_existing(tmp_path, setup, capsys):
    calls = []

    def fake(repo, name, repo_type=None):
        calls.append((repo, name, repo_type))
        return str(setup / name.split("/")[-1])

    assert ff.main(fake) == 0
    assert (tmp_path / "files" / "t1__a.mp3").read_bytes() == b"AUDIO"
    assert (tmp_path / "files" / "t3__b.xlsx").read_bytes() == b"XLSX"
    assert calls[0] == ("gaia-benchmark/GAIA", "2023/validation/a.mp3", "dataset")
    assert ff.main(fake) == 0 and len(calls) == 2          # second run downloads nothing


def test_gated_error_gives_a_hint_and_continues(tmp_path, setup, capsys):
    class GatedRepoError(Exception):
        pass

    def fake(repo, name, repo_type=None):
        if name.endswith("a.mp3"):
            raise GatedRepoError("403 gated")
        return str(setup / "b.xlsx")

    assert ff.main(fake) == 1
    out = capsys.readouterr().out
    assert "accept the terms" in out and "ok    b.xlsx" in out and "1/2" in out
