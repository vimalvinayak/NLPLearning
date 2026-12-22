"""Turn clean text into TF-IDF numbers."""
from sklearn.feature_extraction.text import TfidfVectorizer

import config


def build_vectorizer() -> TfidfVectorizer:
    """UNFITTED on purpose: it is fitted on the training split only."""
    return TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.NGRAM_RANGE,
    )