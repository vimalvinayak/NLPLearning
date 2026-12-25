"""Text cleaning: the same code runs for the clauses and for the lawyer's query."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def squeeze_spaces(text: str) -> str:
    """One space between words, so extra spaces cannot hide a duplicate."""
    return " ".join(str(text).split())


def tokenize(text: str) -> list[str]:
    """Lowercase words in their original order, without stop words, numbers or symbols."""
    words = re.findall(r"[a-z]+", str(text).lower())
    return [word for word in words if len(word) > 1 and word not in ENGLISH_STOP_WORDS]