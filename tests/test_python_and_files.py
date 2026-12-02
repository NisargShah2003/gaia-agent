"""python sandbox + read_file, tested offline with real temp files."""
import os
import pytest
from src import config, tools
from src.tools import files, pytool


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(files, "FILES_DIR", tmp_path / "files")
    (tmp_path / "files").mkdir()
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-KEY-VALUE")


def run(code, ctx=None, **kw):
    return tools.run_tool("python", {"code": code, **kw}, ctx or {})


# ---------------------------------------------------------------- python tool
def test_python_prints_and_echoes_last_expression():
    assert run("print(6*7)") == "42"
    assert run("x = [1, 2, 3]\nsum(x)") == "6"
    assert run("'hello'") == "hello"


def test_python_has_pandas_and_numpy():
    assert run("import pandas as pd, numpy as np\nprint(pd.Series([1,2,3]).sum() + np.int64(1))") == "7"


def test_python_error_is_reported_not_raised():
    out = run("1/0")
    assert out.startswith("ERROR") and "ZeroDivisionError" in out


def test_python_silent_code_gets_a_hint():
    assert "print" in run("x = 1")


def test_python_timeout(monkeypatch):
    monkeypatch.setattr(config, "PY_TIMEOUT_S", 1)
    assert "longer than" in run("while True: pass")


def test_python_cannot_see_api_keys():
    assert run("import os\nprint(os.environ.get('GEMINI_API_KEY'))") == "None"


def test_python_blocks_network_subprocess_and_outside_writes(tmp_path):
    assert "blocked" in run("import socket\nsocket.create_connection(('example.com', 80), 2)")
    assert "blocked" in run("import subprocess\nsubprocess.run(['echo','hi'])")
    assert "blocked" in run("import os\nos.system('echo hi')")
    outside = tmp_path / "nope.txt"
    assert "blocked" in run(f"open({str(outside)!r}, 'w').write('x')")
    assert not outside.exists()


def test_python_can_write_in_its_own_temp_dir():
    assert run("open('scratch.txt','w').write('abc')\nprint(open('scratch.txt').read())") == "abc"


def test_python_cannot_read_env_files(tmp_path):
    envf = tmp_path / ".env"
    envf.write_text("GEMINI_API_KEY=abc")
    assert "blocked" in run(f"print(open({str(envf)!r}).read())")


def test_python_run_attached_file(tmp_path):
    f = tmp_path / "prog.py"
    f.write_text("print(sum(range(10)))\n")
    ctx = {"file_path": str(f)}
    assert tools.run_tool("python", {"run_attached": True}, ctx) == "45"
    assert "no attached .py" in tools.run_tool("python", {"run_attached": True}, {})


def test_python_attached_path_in_env(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b\n1,2\n3,4\n")
    out = run("import os, pandas as pd\nprint(pd.read_csv(os.environ['ATTACHED_FILE']).b.sum())",
              {"file_path": str(f)})
    assert out == "6"


def test_python_needs_code():
    assert "ERROR" in tools.run_tool("python", {}, {})


# ---------------------------------------------------------------- read_file
def _xlsx(path):
    import pandas as pd
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"Item": ["Burger", "Cola"], "Cat": ["food", "drink"], "Sales": [10.5, 3.0]}).to_excel(
            w, sheet_name="Menu", index=False)
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="Other", index=False)


def test_read_excel_shows_sheets_and_rows():
    p = files.FILES_DIR / "t__menu.xlsx"
    _xlsx(p)
    out = tools.run_tool("read_file", {}, {"file_path": str(p)})
    assert "## Sheet: Menu" in out and "## Sheet: Other" in out
    assert "Burger | food | 10.5" in out and "Item | Cat | Sales" in out


def test_read_csv_and_find():
    p = files.FILES_DIR / "t__a.csv"
    p.write_text("\n".join(f"row{i},{i}" for i in range(300)))
    out = tools.run_tool("read_file", {"find": "row250"}, {"file_path": str(p)})
    assert "row250,250" in out and "row10," not in out


def test_read_docx():
    import docx
    p = files.FILES_DIR / "t__a.docx"
    d = docx.Document()
    d.add_paragraph("Hello docx world")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "x", "y"
    d.save(str(p))
    out = tools.run_tool("read_file", {}, {"file_path": str(p)})
    assert "Hello docx world" in out


def test_read_pdf_text():
    # build a tiny one-page PDF with real text, by hand (no extra libraries)
    p = files.FILES_DIR / "t__a.pdf"
    stream = b"BT /F1 18 Tf 20 100 Td (Needle in a haystack) Tj ET"
    objs = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            b"<</Length %d>>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    body, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(body))
        body += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(body)
    body += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    body += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    body += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    p.write_bytes(body)
    assert "Needle in a haystack" in tools.run_tool("read_file", {}, {"file_path": str(p)})


def test_read_file_pdf_falls_back_when_llamaindex_is_missing(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_llama(name, *a, **k):
        if name.startswith("llama_index"):
            raise ImportError("simulated: not installed")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_llama)
    p = files.FILES_DIR / "t__b.docx"
    import docx
    d = docx.Document(); d.add_paragraph("fallback works"); d.save(str(p))
    assert "fallback works" in files._load_docx(p)


def test_read_file_refuses_paths_outside_data_files(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("nope")
    assert "may only open" in tools.run_tool("read_file", {"path": str(secret)}, {})


def test_read_file_no_attachment_and_wrong_type():
    assert "no attached file" in tools.run_tool("read_file", {}, {})
    p = files.FILES_DIR / "t__x.mp3"
    p.write_bytes(b"123")
    assert "transcribe_audio" in tools.run_tool("read_file", {}, {"file_path": str(p)})
