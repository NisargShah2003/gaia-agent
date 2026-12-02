from src.jsonutil import parse_llm_json


def test_clean():
    assert parse_llm_json('{"a": 1}') == {"a": 1}

def test_fenced_with_chatter():
    assert parse_llm_json('Sure!\n```json\n{"tool": "calculator", "args": {"expression": "1+1"}}\n```') == \
        {"tool": "calculator", "args": {"expression": "1+1"}}

def test_trailing_comma():
    assert parse_llm_json('{"a": 1, "b": 2,}') == {"a": 1, "b": 2}

def test_braces_inside_strings():
    assert parse_llm_json('{"final_answer": "a } b"}') == {"final_answer": "a } b"}

def test_garbage():
    assert parse_llm_json("no json here") is None
    assert parse_llm_json('{"unterminated": ') is None


def test_action_colon_typo_is_repaired():
    raw = '{"thought": "t", "action": "search": {"query": "site:chem.libretexts.org veterinarian"}}'
    obj = parse_llm_json(raw)
    assert obj["action"] == "search" and obj["action_input"]["query"].startswith("site:")
