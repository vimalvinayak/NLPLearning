"""Unit tests: the spelling fix."""
import pytest

from src.features.spelling import fix_spelling, fix_word

pytestmark = pytest.mark.unit

KNOWN_WORDS = ["cancel", "crash", "hours", "refund", "status"]


# fix_word() is in spelling.py | in: a word, known words | out: the corrected word
@pytest.mark.parametrize("word, expected", [
    ("refund", "refund"),    # already correct
    ("refnd", "refund"),     # a missing letter
    ("cancle", "cancel"),    # two swapped letters
    ("cash", "cash"),        # under 5 letters: must not become "crash"
    ("house", "house"),      # not close enough: must not become "hours"
    ("pizza", "pizza"),      # nothing is close
])
def test_fix_word(word, expected):
    assert fix_word(word, KNOWN_WORDS) == expected


# fix_spelling() is in spelling.py | in: words, known words | out: the same list, typos corrected
def test_fix_spelling_keeps_the_order():
    assert fix_spelling(["refnd", "status"], KNOWN_WORDS) == ["refund", "status"]
