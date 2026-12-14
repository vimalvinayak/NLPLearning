"""Unit tests: labelling and cleaning (src/data/preprocess.py)."""
import pytest

from src.data.preprocess import clean_batch, clean_text, create_sentiment


@pytest.mark.parametrize("text, expected", [
    ("I love this, it is amazing", "positive"),
    ("This is terrible and awful", "negative"),
    ("The box arrived on Tuesday", "neutral"),
])
def test_create_sentiment(text, expected):
    assert create_sentiment(text) == expected


@pytest.mark.parametrize("text", ["This is not good", "I don't like it", "I didn\u2019t like it"])
def test_clean_text_keeps_negation(text):
    assert "not" in clean_text(text).split()


def test_clean_text_does_not_glue_words():
    assert clean_text("Great screen.Battery is weak") == "great screen battery weak"


def test_clean_text_removes_links():
    assert clean_text("Visit www.shop.com now") == "visit"


def test_clean_text_with_no_letters_returns_empty():
    assert clean_text("!!! 123 :)") == ""


def test_batch_and_single_cleaning_match():
    """Training uses clean_batch, the API uses clean_text: they must agree (no train/serve skew)."""
    reviews = ["This is not good", "Great screen.Battery is weak", "I don't like it", "!!!"]
    assert clean_batch(reviews) == [clean_text(r) for r in reviews]