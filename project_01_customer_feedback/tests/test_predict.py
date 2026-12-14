"""Model tests: the saved pipeline loads and gives sensible answers."""
import pytest

import config
from src.models.predict import SentimentPredictor


@pytest.fixture(scope="module")
def predictor():
    """Load the model once for all tests in this file."""
    return SentimentPredictor()


def test_prediction_shape(predictor):
    result = predictor.predict("The screen is great but the battery is bad")
    assert set(result) == {"sentiment", "confidence"}
    assert result["sentiment"] in config.LABELS
    assert 0.0 <= result["confidence"] <= 1.0


@pytest.mark.parametrize("review, expected", [
    ("This Kindle is amazing, I love the screen", "positive"),
    ("Terrible product, waste of money, do not buy", "negative"),
])
def test_obvious_reviews(predictor, review, expected):
    """Sanity check: if these fail after retraining, the new model is broken."""
    assert predictor.predict(review)["sentiment"] == expected