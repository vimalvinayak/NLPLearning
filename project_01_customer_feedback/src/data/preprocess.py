"""Lifecycle stage 4 - Data Preparation: sentiment labels."""
import re
import nltk
import spacy
from nltk.sentiment import SentimentIntensityAnalyzer

import config

try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon")

_analyzer = SentimentIntensityAnalyzer()

def create_sentiment(text: str) -> str:
    """Label one review as positive, negative or neutral using VADER."""
    score = _analyzer.polarity_scores(str(text))["compound"]
    if score >= config.VADER_POS_THRESHOLD:
        return "positive"
    if score <= config.VADER_NEG_THRESHOLD:
        return "negative"
    return "neutral"


_nlp = spacy.load(config.SPACY_MODEL, disable=["parser", "ner"])

KEEP_WORDS = {"not", "no", "never", "nor", "none", "nt"}

def _normalize(text: str) -> str:
    """Lowercase and remove links, apostrophes, punctuation, numbers and emojis."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # links
    text = re.sub(r"['\u2019]", "", text)          # don't -> dont (keeps negation)
    text = re.sub(r"[^a-z\s]", " ", text)          # everything else -> space
    return re.sub(r"\s+", " ", text).strip()       # collapse extra spaces


def _lemmas(doc) -> str:
    """Keep base forms of useful words; drop stop words except negations."""
    return " ".join(
        token.lemma_ for token in doc
        if token.lemma_ in KEEP_WORDS or not token.is_stop
    )


def clean_text(text: str) -> str:
    """Clean ONE review (used by the predict script and the API)."""
    return _lemmas(_nlp(_normalize(text)))


def clean_batch(texts: list[str], batch_size: int = 200) -> list[str]:
    """Clean MANY reviews fast (used for the full dataset)."""
    normalized = [_normalize(t) for t in texts]
    return [_lemmas(doc) for doc in _nlp.pipe(normalized, batch_size=batch_size)]