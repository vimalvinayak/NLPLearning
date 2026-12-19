import re
import spacy
import config


_nlp = spacy.load(config.SPACY_MODEL, disable=["parser", "ner"])

KEEP_WORDS = {"not", "no", "never", "nor", "none", "nt"}

def _normalize(text: str) -> str:
    """Lowercase and remove the header word, links, apostrophes, punctuation, numbers and emojis."""
    text = str(text).lower()
    text = re.sub(r"^subject\s*:", " ", text)                    # every email starts with "Subject:"
    text = re.sub(r"\s'\s(t|s|re|ve|ll|d|m)\b", r"'\1", text)    # dataset writes "don ' t" -> "don't"
    text = re.sub(r"http\S+|www\.\S+", " ", text)                # links
    text = re.sub(r"['\u2019]", "", text)                        # don't -> dont (keeps negation)
    text = re.sub(r"[^a-z\s]", " ", text)                        # everything else -> space
    return re.sub(r"\s+", " ", text).strip()                     # collapse extra spaces


def _lemmas(doc) -> str:
    """Keep base forms of useful words; drop stop words except negations."""
    return " ".join(
        token.lemma_ for token in doc
        if token.lemma_ in KEEP_WORDS or not token.is_stop
    )


def clean_text(text: str) -> str:
    """Clean ONE email (used by the predictor and the API)."""
    return _lemmas(_nlp(_normalize(text)))


def clean_batch(texts: list[str], batch_size: int = 200) -> list[str]:
    """Clean MANY emails fast (used for the full dataset)."""
    normalized = [_normalize(t) for t in texts]
    return [_lemmas(doc) for doc in _nlp.pipe(normalized, batch_size=batch_size)]