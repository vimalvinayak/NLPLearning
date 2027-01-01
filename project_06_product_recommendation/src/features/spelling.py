"""Spelling fix: change a mistyped word to the closest word that many products use."""
from difflib import get_close_matches

import config


# Corrects one word: "moblie" gives "mobile". If no word is close enough, it stays the same.
# known_words = every word of our products, common_words = only the words that many products use
def fix_word(word: str, known_words: set[str], common_words: list[str]) -> str:
    if word in known_words:
        return word
    if len(word) < config.SPELLING_MIN_LETTERS:
        return word

    # get_close_matches gives a list with the closest word, or an empty list
    close_words = get_close_matches(word, common_words, n=1, cutoff=config.SPELLING_CLOSENESS)
    if close_words:
        return close_words[0]
    return word


# Corrects every word of the customer's text.
def fix_spelling(words: list[str], known_words: set[str], common_words: list[str]) -> list[str]:
    fixed_words = []
    for word in words:
        fixed_words.append(fix_word(word, known_words, common_words))
    return fixed_words