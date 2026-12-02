import pytest
from src.formatter import format_answer


@pytest.mark.parametrize("raw,expected", [
    ("FINAL ANSWER: 42", "42"),
    ("Answer: Paris.", "Paris"),
    ('"Mount Everest"', "Mount Everest"),
    ("1,234,567", "1234567"),
    ("12.0", "12"),
    ("3.14", "3.14"),
    ("apple,  banana , cherry", "apple, banana , cherry"),   # we don't reflow lists
    ("line one\nline two", "line one line two"),
    ("  Beatles  ", "Beatles"),
    ("45 million", "45 million"),            # units are NOT stripped
    ("", ""),
    (None, ""),
])
def test_format(raw, expected):
    assert format_answer(raw) == expected


def test_trailing_zeros_kept_when_question_asks_for_decimals():
    q = "Express your answer in USD with two decimal places."
    assert format_answer("89706.00", q) == "89706.00"
    assert format_answer("89706.00") == "89706"          # no hint -> old behaviour
    assert format_answer("1,234.50", q) == "1234.50"
