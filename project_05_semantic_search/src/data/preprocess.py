"""Text cleaning: the same code runs for the articles and for the customer's question."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Puts one space between words, so extra spaces cannot hide a repeated article.
def squeeze_spaces(text: str) -> str:
    return " ".join(str(text).split())


# Turns a text into a list of clean words: small letters, no symbols, no stop words.
def tokenize(text: str) -> list[str]:
    # Numbers stay (new in this project), because "2FA" and error codes matter in a help centre
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return [word for word in words if len(word) > 1 and word not in ENGLISH_STOP_WORDS]


# Cuts a text into sentences, after every . ! or ?
def split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?]) ", text)