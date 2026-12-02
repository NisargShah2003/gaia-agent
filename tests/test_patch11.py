"""submit, runner, GAIA-file fallback, and the Gradio app wiring (all offline)."""
import json
import runpy
import sys

import pytest
import requests
from src import config, runner, submit
from src.tools import files


class Resp:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._b, self.text = status, body, text or json.dumps(body)

    def json(self):
        if self._b is None:
            raise ValueError("no json")
        return self._b


# ------------------------------------------------------------------ submit
def test_submit_sends_the_course_payload_and_reports_the_score(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen.update(url=url, json=json)
        return Resp(200, {"score": 35.0, "correct_count": 7, "total_attempted": 20, "message": "Nice."})

    monkeypatch.setattr(submit.requests, "post", fake_post)
    ok, msg = submit.submit_answers(" nisarg ", "https://huggingface.co/spaces/x/y/tree/main",
                                    [{"task_id": "t1", "submitted_answer": 3}])
    assert ok and "35.0%" in msg and "7/20" in msg
    assert seen["url"].endswith("/submit")
    assert seen["json"] == {"username": "nisarg", "agent_code": "https://huggingface.co/spaces/x/y/tree/main",
                            "answers": [{"task_id": "t1", "submitted_answer": "3"}]}


def test_submit_failures_are_messages_not_exceptions(monkeypatch):
    assert submit.submit_answers("", "c", [{"task_id": "t", "submitted_answer": "a"}])[0] is False
    assert submit.submit_answers("u", "c", [])[0] is False
    monkeypatch.setattr(submit.requests, "post", lambda *a, **k: Resp(500, text="boom"))
    ok, msg = submit.submit_answers("u", "c", [{"task_id": "t", "submitted_answer": "a"}])
    assert not ok and "500" in msg and "boom" in msg

    def down(*a, **k):
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(submit.requests, "post", down)
    assert "Could not reach" in submit.submit_answers("u", "c", [{"task_id": "t", "submitted_answer": "a"}])[1]


# ------------------------------------------------------------------ scripts.submit
def _run_cli(monkeypatch, tmp_path, argv, answers, n_questions=2):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "questions.json").write_text(json.dumps([{"task_id": f"t{i}", "question": "q"} for i in range(n_questions)]))
    if answers is not None:
        (tmp_path / "last_run.json").write_text(json.dumps(answers))
    monkeypatch.setattr(sys, "argv", ["submit"] + argv)
    with pytest.raises(SystemExit) as e:
        runpy.run_module("scripts.submit", run_name="__main__")
    return e.value.code


def test_cli_refuses_partial_runs_and_missing_file(monkeypatch, tmp_path):
    two = [{"task_id": "t0", "submitted_answer": "a"}, {"task_id": "t1", "submitted_answer": "b"}]
    assert "partial run" in str(_run_cli(monkeypatch, tmp_path, ["--username", "u", "--code-url", "c"], two[:1]))
    assert "not found" in str(_run_cli(monkeypatch, tmp_path / "empty", ["--username", "u", "--code-url", "c"], None)) \
        if (tmp_path / "empty").mkdir() is None else True


def test_cli_dry_run_sends_nothing(monkeypatch, tmp_path):
    two = [{"task_id": "t0", "submitted_answer": "a"}, {"task_id": "t1", "submitted_answer": "b"}]
    monkeypatch.setattr(submit.requests, "post", lambda *a, **k: pytest.fail("must not post in a dry run"))
    code = _run_cli(monkeypatch, tmp_path, ["--username", "u", "--code-url", "c", "--dry-run"], two)
    assert "dry run" in str(code)


def test_cli_submits_and_exits_zero_on_success(monkeypatch, tmp_path):
    two = [{"task_id": "t0", "submitted_answer": "a"}, {"task_id": "t1", "submitted_answer": "b"}]
    monkeypatch.setattr(submit.requests, "post", lambda *a, **k: Resp(200, {"score": 50, "correct_count": 1, "total_attempted": 2}))
    assert _run_cli(monkeypatch, tmp_path, ["--username", "u", "--code-url", "c"], two) == 0


# ------------------------------------------------------------------ runner
def test_runner_streams_progress_survives_crashes_and_writes_last_run(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    qs = [{"task_id": f"task{i}xxxxxxxx", "question": f"question {i}"} for i in range(3)]

    def fake(q):
        if q["task_id"].startswith("task1"):
            raise RuntimeError("boom")
        return {"answer": "42", "category": "web", "used_fallback": q["task_id"].startswith("task2")}

    states = list(runner.run_all(qs, fake))
    assert [s[0] for s in states[:3]] == ["Running question 1/3 ...", "Running question 2/3 ...", "Running question 3/3 ..."]
    status, rows, answers = states[-1]
    assert "Finished 3" in status and "2 were fallback" in status        # the crash counts as a fallback guess
    assert [a["submitted_answer"] for a in answers] == ["42", "", "42"]
    assert rows[1]["category"].startswith("CRASH")
    assert json.loads((tmp_path / "last_run.json").read_text()) == answers


# ------------------------------------------------------------------ GAIA fallback for attachments
@pytest.fixture
def filesdir(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "FILES_DIR", tmp_path / "files")
    return tmp_path


def test_attachment_falls_back_to_gaia_when_the_course_api_404s(filesdir, monkeypatch):
    def api_404(*a, **k):
        r = requests.Response()
        r.status_code = 404
        return r

    monkeypatch.setattr(files.requests, "get", api_404)
    src = filesdir / "hub_copy.xlsx"
    src.write_bytes(b"XLSX")
    calls = []
    monkeypatch.setattr(files, "fetch_from_gaia",
                        lambda name, dest, download=None: calls.append(name) or (dest.write_bytes(src.read_bytes()) or True))
    p = files.download_task_file("t1", "abc.xlsx")
    assert p.read_bytes() == b"XLSX" and p.name == "t1__abc.xlsx" and calls == ["abc.xlsx"]


def test_attachment_error_is_raised_when_both_sources_fail(filesdir, monkeypatch):
    monkeypatch.setattr(files.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("x")))
    monkeypatch.setattr(files, "fetch_from_gaia", lambda *a, **k: False)
    with pytest.raises(requests.RequestException):
        files.download_task_file("t1", "abc.xlsx")


def test_fetch_from_gaia_uses_the_validation_folder_and_survives_failures(filesdir):
    hub = filesdir / "hub.mp3"
    hub.write_bytes(b"AUDIO")
    asked = []

    def fake_download(repo, name, repo_type=None):
        asked.append((repo, name, repo_type))
        return str(hub)

    dest = filesdir / "out.mp3"
    assert files.fetch_from_gaia("a.mp3", dest, download=fake_download) is True and dest.read_bytes() == b"AUDIO"
    assert asked == [("gaia-benchmark/GAIA", "2023/validation/a.mp3", "dataset")]

    def gated(*a, **k):
        raise PermissionError("gated")

    assert files.fetch_from_gaia("a.mp3", filesdir / "x.mp3", download=gated) is False


# ------------------------------------------------------------------ the Gradio app itself
def test_app_handlers(monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    # Outside a Space, Gradio mocks the login with your real HF account (token + a whoami call at import).
    # Stub both so this test needs neither a token nor the network.
    import gradio.oauth as goauth
    monkeypatch.setattr(goauth, "get_token", lambda: "hf_dummy")
    monkeypatch.setattr(goauth, "whoami", lambda: {"type": "user", "name": "tester", "fullname": "T", "avatarUrl": ""})
    import app

    class Profile:
        username = "nisarg"

    assert next(app.run_step(None))[0].startswith("Please log in")
    assert app.submit_step(None, []).startswith("Please log in")

    monkeypatch.setattr(app.requests, "get", lambda *a, **k: Resp(200, [{"task_id": "t1", "question": "q"}]))
    monkeypatch.setattr(app, "run_all", lambda qs, fn: iter([("Running question 1/1 ...", [], []),
                                                             ("Finished 1 questions", [{"#": 1, "answer": "3"}], [{"task_id": "t1", "submitted_answer": "3"}])]))
    outs = list(app.run_step(Profile()))
    assert outs[-1][0].startswith("Finished") and list(outs[-1][1]["answer"]) == ["3"] and outs[-1][2][0]["task_id"] == "t1"

    monkeypatch.setenv("SPACE_ID", "nisarg/gaia")
    got = {}
    monkeypatch.setattr(app, "submit_answers", lambda u, c, a: got.update(u=u, c=c, a=a) or (True, "Score: 40%"))
    assert app.submit_step(Profile(), [{"task_id": "t1", "submitted_answer": "3"}]) == "Score: 40%"
    assert got["u"] == "nisarg" and got["c"] == "https://huggingface.co/spaces/nisarg/gaia/tree/main"
