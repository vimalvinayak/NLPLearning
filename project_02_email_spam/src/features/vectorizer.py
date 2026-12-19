"""Lifecycle stage 5 - Feature Engineering: turn cleaned text into numbers."""
from sklearn.feature_extraction.text import TfidfVectorizer

import config


def build_vectorizer() -> TfidfVectorizer:
    """Return an UNFITTED TF-IDF vectorizer that ignores dataset-shortcut words."""
    return TfidfVectorizer(
        max_features=config.VECTORIZER_MAX_FEATURES,
        ngram_range=config.NGRAM_RANGE,
        stop_words=config.SHORTCUT_WORDS,
    )