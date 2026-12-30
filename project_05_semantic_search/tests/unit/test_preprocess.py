"""Unit tests: text cleaning."""
import pytest

from src.data.preprocess import split_sentences, squeeze_spaces, tokenize

pytestmark = pytest.mark.unit


# tokenize() is in preprocess.py | in: a text | out: list of clean words
@pytest.mark.parametrize("text, expected", [
    ("REFUND Status", ["refund", "status"]),               # small letters
    ("Where is the refund?", ["refund"]),                  # no stop words, no symbols
    ("Turn on 2FA", ["turn", "2fa"]),                      # numbers stay: 2FA is a real search word
    ("a b refund", ["refund"]),                            # no single letters
    ("", []),
    ("???", []),
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected


# squeeze_spaces() is in preprocess.py | in: a text | out: the same text with single spaces
def test_squeeze_spaces():
    assert squeeze_spaces("  refund \n\n status  ") == "refund status"


# split_sentences() is in preprocess.py | in: a text | out: list of sentences
def test_split_sentences():
    assert split_sentences("Open the app. Did it work? Good!") == ["Open the app.", "Did it work?", "Good!"]
