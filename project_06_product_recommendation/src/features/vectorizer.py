"""Keyword search: turn a text into TF-IDF numbers."""
from sklearn.feature_extraction.text import TfidfVectorizer


# Creates an empty TF-IDF vectorizer. Our words are already clean, so it only splits them at spaces.
def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=str.split)