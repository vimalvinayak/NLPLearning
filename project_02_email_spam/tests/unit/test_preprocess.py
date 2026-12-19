"""Unit: text cleaning (the SAME cleaning runs in training and in the API)."""
import pytest

from src.data.preprocess import clean_text

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("email, expected", [
    ("Subject: WIN $1000 now!!! http://spam.com", "win"),  # header, numbers, symbols, link, stop word removed
    ("I don't want this offer", "not want offer"),          # negation survives
    ("The meetings were scheduled", "meeting schedule"),    # lemmas = base forms
])
def test_clean_text(email, expected):
    assert clean_text(email) == expected


def test_symbols_only_gives_empty_text():
    assert clean_text("!!! 12345 $$$") == ""
