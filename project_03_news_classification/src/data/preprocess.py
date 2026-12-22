"""Text cleaning: the same code runs in training and in the API."""
import re

import spacy

import config

_nlp = spacy.load(config.SPACY_MODEL, disable=["parser", "ner"])


def _normalize(text: str) -> str:
    """Lowercase and remove links, numbers and symbols. Apostrophes stay for spaCy to split."""
    text = str(text).lower().replace("\u2019", "'")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _lemmas(doc) -> str:
    """Keep the base form of real words, drop stop words."""
    return " ".join(token.lemma_ for token in doc if token.is_alpha and not token.is_stop)


def clean_text(text: str) -> str:
    """Clean ONE article (used by the predictor and the API)."""
    return _lemmas(_nlp(_normalize(text)))


def clean_batch(texts: list[str], batch_size: int = 200) -> list[str]:
    """Clean MANY articles fast (used for the full dataset)."""
    normalized = [_normalize(text) for text in texts]
    return [_lemmas(doc) for doc in _nlp.pipe(normalized, batch_size=batch_size)]