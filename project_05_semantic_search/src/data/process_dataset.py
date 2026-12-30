"""Build the cleaned dataset: drop bad rows, find template sentences, then get the clean words."""
from collections import Counter

import pandas as pd

import config
from src.data.load_data import load_data
from src.data.preprocess import split_sentences, squeeze_spaces, tokenize
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Removes articles we cannot use: no title, no content, or an exact copy of another one.
def remove_bad_rows(articles: pd.DataFrame) -> pd.DataFrame:
    articles = articles.dropna(subset=[config.TITLE_COLUMN, config.CONTENT_COLUMN]).copy()
    logger.info("After dropping missing text: %d", len(articles))

    for column in [config.TITLE_COLUMN, config.CONTENT_COLUMN]:
        # squeeze_spaces() is in preprocess.py | in: a text | out: the same text with single spaces
        articles[column] = articles[column].map(squeeze_spaces)

    articles = articles.drop_duplicates(subset=[config.TITLE_COLUMN, config.CONTENT_COLUMN])
    logger.info("After dropping repeated articles: %d", len(articles))
    return articles


# Finds template sentences: used in so many articles that they say nothing about the topic.
def find_common_sentences(articles: pd.DataFrame) -> set[str]:
    counts = Counter()
    for content in articles[config.CONTENT_COLUMN]:
        # split_sentences() is in preprocess.py | in: a text | out: list of sentences
        counts.update(set(split_sentences(content)))  # set: count each article only once

    limit = max(config.COMMON_SENTENCE_MIN, config.COMMON_SENTENCE_SHARE * len(articles))
    common_sentences = set()
    for sentence, count in counts.items():
        if count > limit:
            common_sentences.add(sentence)
    logger.info("Different sentences: %d, of which templates: %d", len(counts), len(common_sentences))
    return common_sentences


# Saves the clean words of title + content, without the template sentences.
# The content column itself stays complete, because the customer must read the full article.
def add_clean_words(articles: pd.DataFrame, common_sentences: set[str]) -> pd.DataFrame:
    clean_texts = []
    for title, content in zip(articles[config.TITLE_COLUMN], articles[config.CONTENT_COLUMN]):
        own_sentences = [sentence for sentence in split_sentences(content) if sentence not in common_sentences]
        # tokenize() is in preprocess.py | in: a text | out: list of clean words
        words = tokenize(title + " " + " ".join(own_sentences))
        clean_texts.append(" ".join(words))
    articles[config.CLEAN_COLUMN] = clean_texts
    return articles


# Prints facts that help us understand the articles before we build the search.
def show_facts(articles: pd.DataFrame) -> None:
    print("\nArticles per category:")
    print(articles[config.CATEGORY_COLUMN].value_counts().to_string())

    word_lists = articles[config.CLEAN_COLUMN].str.split()
    different_words = set()
    for words in word_lists:
        different_words.update(words)
    print("\nDifferent words in all articles:", len(different_words))
    print("Clean words per article (average):", round(word_lists.str.len().mean()))


# Runs all the steps and saves the result.
def process_dataset() -> pd.DataFrame:
    # load_data() is in load_data.py | in: file path | out: table with id, category, title, content
    articles = load_data(config.RAW_DATA_PATH)
    articles = remove_bad_rows(articles)
    common_sentences = find_common_sentences(articles)
    articles = add_clean_words(articles, common_sentences)
    show_facts(articles)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    articles.to_csv(config.PROCESSED_DATA_PATH, index=False)
    logger.info("Saved: %s", config.PROCESSED_DATA_PATH.name)
    return articles