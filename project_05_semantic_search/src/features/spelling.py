"""Spelling fix: change a mistyped word to the closest word that our articles use."""
from difflib import get_close_matches

import config


# Corrects one word: "refnd" gives "refund". If no word is close enough, it stays the same.
def fix_word(word: str, known_words: list[str]) -> str:
    if word in known_words:
        return word
    if len(word) < config.SPELLING_MIN_LETTERS:
        return word
    # get_close_matches gives a list with the closest word, or an empty list
    close_words = get_close_matches(word, known_words, n=1, cutoff=config.SPELLING_CLOSENESS)
    if close_words:
        return close_words[0]
    return word


# Corrects every word of the question.
def fix_spelling(words: list[str], known_words: list[str]) -> list[str]:
    fixed_words = []
    for word in words:
        fixed_words.append(fix_word(word, known_words))
    return fixed_words