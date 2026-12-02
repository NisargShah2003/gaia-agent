import pytest
from src import config, tools
from src.tools import textutil


LONG = "\n".join(["intro line"] * 400 + ["## Roster", "Pitchers | 19 | Tamai", "## History", "text"] + ["filler"] * 800)


def test_first_read_of_a_long_page_lists_its_sections():
    out = textutil.window(LONG)
    assert "Sections on this page" in out and "Roster; History" in out
    assert len(out) <= config.MAX_TOOL_CHARS          # the map must not push the text past the tool budget


def test_no_section_map_when_paging_forward_or_reading_a_section_or_short_pages():
    assert "Sections on this page" not in textutil.window(LONG, start=500)
    assert "Sections on this page" not in textutil.window(LONG, section="Roster")
    assert "Sections on this page" not in textutil.window("## A\nshort page")
    assert "Sections on this page" not in textutil.window(LONG, find="Tamai")


def test_page_without_headings_gets_no_map():
    assert "Sections on this page" not in textutil.window("plain line\n" * 600)


def test_section_list_is_capped():
    many = "\n".join(f"## Heading number {i}\nbody" for i in range(200))
    out = textutil.window(many)
    assert "Sections on this page" in out and " of 200" in out


def test_python_tool_explains_that_there_is_no_internet():
    out = tools.run_tool("python", {"code": "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=3)"}, {})
    assert "blocked" in out and "no internet" in out and "fetch_page" in out


def test_default_step_budget_is_12(monkeypatch):
    monkeypatch.delenv("MAX_STEPS", raising=False)
    import importlib
    assert importlib.reload(config).MAX_STEPS == 12
