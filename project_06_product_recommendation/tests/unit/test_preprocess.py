"""Unit tests: text cleaning."""
import pytest

from src.data.preprocess import remove_repeated_words, tokenize

pytestmark = pytest.mark.unit


# tokenize() is in preprocess.py | in: a text | out: list of clean words
@pytest.mark.parametrize("text, expected", [
    ("Cotton SHIRT", ["cotton", "shirt"]),                                     # small letters
    ("Men's V-Neck T-Shirt (Size-42)", ["men", "vneck", "tshirt", "size", "42"]),  # single letter + dash is joined
    ("Cover for the phone", ["cover", "phone"]),                               # no stop words
    ("Women Top", ["women", "top"]),                                           # "top" is a stop word, but not in a shop
    ("", []),
    ("???", []),
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected


# remove_repeated_words() is in preprocess.py | in: list of words | out: every word only once
def test_repeated_words_are_removed_and_the_order_stays():
    assert remove_repeated_words(["smart", "watch", "band", "smart", "watch"]) == ["smart", "watch", "band"]
