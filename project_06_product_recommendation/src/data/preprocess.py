"""Text cleaning: the same code runs for the products and for the customer's text."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config

# The standard list without our shop words: "the" and "for" are removed, "top" stays
STOP_WORDS = ENGLISH_STOP_WORDS - config.SHOP_WORDS


# Joins a single letter with the word after the dash, so the letter is not lost.
# Example: "t-shirt" gives "tshirt", "v-neck" gives "vneck", "a-line" gives "aline"
def join_single_letters(text: str) -> str:
    return re.sub(r"\b([a-z])-([a-z])", r"\1\2", text)


# Turns a text into a list of clean words: small letters, no symbols, no stop words.
# Example: "Men's V-Neck T-Shirt (Size-42)" gives ["men", "vneck", "tshirt", "size", "42"]
def tokenize(text: str) -> list[str]:
    small_text = str(text).lower()
    small_text = join_single_letters(small_text)
    words = re.findall(r"[a-z0-9]+", small_text)
    # len(word) > 1 also removes the lonely "s" that is left over from "men's"
    return [word for word in words if len(word) > 1 and word not in STOP_WORDS]


# Keeps every word only once, in the same order. dict.fromkeys drops the second and third copy.
# Example: ["smart", "watch", "band", "smart", "watch"] gives ["smart", "watch", "band"]
def remove_repeated_words(words: list[str]) -> list[str]:
    return list(dict.fromkeys(words))