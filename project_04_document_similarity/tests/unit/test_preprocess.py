"""Unit tests: text cleaning."""
import pytest

from src.data.preprocess import squeeze_spaces, tokenize

pytestmark = pytest.mark.unit


# tokenize() is in preprocess.py | in: a text | out: list of clean words
@pytest.mark.parametrize("text, expected", [
    ("SALARY Payment", ["salary", "payment"]),                  # small letters
    ("The salary is $178,000 (paid)!", ["salary", "paid"]),     # no stop words, numbers or symbols
    ("salary bonus salary", ["salary", "bonus", "salary"]),     # order and repeats stay
    ("a b salary", ["salary"]),                                 # no single letters
    ("", []),
    ("??? 123", []),
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected


# squeeze_spaces() is in preprocess.py | in: a text | out: the same text with single spaces
def test_squeeze_spaces():
    assert squeeze_spaces("  base \n\n salary  ") == "base salary"