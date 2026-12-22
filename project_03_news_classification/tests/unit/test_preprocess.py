"""Unit: text cleaning and duplicate handling."""
import pandas as pd
import pytest

import config
from src.data.preprocess import clean_batch, clean_text
from src.data.process_dataset import resolve_duplicates

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text, expected", [
    ("India WINS the match!!! https://t.co/x", "india win match"),  # case, symbols, link, stop word
    ("Musk\u2019s cars", "musk car"),                               # curly apostrophe, no glued "musks"
    ("oil-price rises 5%", "oil price rise"),                       # hyphen must not glue words
    ("!!! 12345", ""),                                              # nothing left to judge
])
def test_clean_text(text, expected):
    assert clean_text(text) == expected


def test_training_and_api_clean_the_same_way():
    texts = ["Virat Kohli hits a century", "Musk's Tesla sells 5G cars!"]
    assert clean_batch(texts) == [clean_text(text) for text in texts]


def test_majority_label_wins_and_ties_are_dropped():
    articles = pd.DataFrame({
        config.TEXT_COLUMN: ["bikes", "bikes", "bikes", "google", "google", "match"],
        config.LABEL_COLUMN: ["automobile", "automobile", "technology", "technology", "world", "sports"],
    })
    result = resolve_duplicates(articles, config.TEXT_COLUMN)
    assert dict(zip(result[config.TEXT_COLUMN], result[config.LABEL_COLUMN])) == {
        "bikes": "automobile", "match": "sports"}