import pytest
from src.tools.calculator import safe_calculate


@pytest.mark.parametrize("expr,expected", [
    ("2+2", "4"), ("(17.5*3)/4", "13.125"), ("10/4", "2.5"), ("10//4", "2"),
    ("7 % 3", "1"), ("2**10", "1024"), ("sqrt(144)", "12"), ("round(2.675, 2)", "2.67"),
    ("max(3, 9, 4)", "9"), ("mean([1,2,3,4])", "2.5"), ("3 > 2", "True"), ("1 < 0", "False"),
    ("sum([1,2,3])", "6"), ("-5 + 2", "-3"),
])
def test_ok(expr, expected):
    assert safe_calculate(expr) == expected


@pytest.mark.parametrize("expr", [
    "__import__('os').system('ls')", "open('x')", "().__class__", "2**10**10",
    "'a' + 'b'", "foo + 1", "lambda: 1",
])
def test_rejected(expr):
    with pytest.raises(Exception):
        safe_calculate(expr)
