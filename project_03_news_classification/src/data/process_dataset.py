"""Build the cleaned dataset: join, resolve duplicates, clean, save."""
import pandas as pd

import config
from src.data.load_data import load_data
from src.data.preprocess import clean_batch
from src.utils.logger import get_logger

logger = get_logger(__name__)


def resolve_duplicates(articles: pd.DataFrame, column: str) -> pd.DataFrame:
    """Keep one row per article: the majority label wins, exact ties are dropped."""
    votes = articles.groupby([column, config.LABEL_COLUMN]).size().rename("votes").reset_index()
    most_votes = votes.groupby(column)["votes"].transform("max")
    winners = votes[votes["votes"] == most_votes]
    return winners.drop_duplicates(subset=column, keep=False).drop(columns="votes")


def process_dataset() -> pd.DataFrame:
    articles = load_data(config.RAW_DATA_DIR, config.RAW_FILE_PATTERN)
    articles = articles.dropna(subset=[config.HEADLINE_COLUMN, config.ARTICLE_COLUMN, config.LABEL_COLUMN])
    text = articles[config.HEADLINE_COLUMN] + " " + articles[config.ARTICLE_COLUMN]
    articles[config.TEXT_COLUMN] = text.str.split().str.join(" ")  # extra spaces must not hide a duplicate
    logger.info("Unique articles: %d", articles[config.TEXT_COLUMN].nunique())

    articles = resolve_duplicates(articles, config.TEXT_COLUMN)
    logger.info("After majority label, ties dropped: %d", len(articles))

    logger.info("Cleaning text with spaCy...")
    articles[config.CLEAN_COLUMN] = clean_batch(articles[config.TEXT_COLUMN].tolist())
    articles = articles[articles[config.CLEAN_COLUMN] != ""]
    articles = articles.drop_duplicates(subset=[config.CLEAN_COLUMN])
    logger.info("After dropping empty or identical clean text: %d", len(articles))
    logger.info("Categories: %s", articles[config.LABEL_COLUMN].value_counts().to_dict())

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    articles.to_csv(config.PROCESSED_DATA_PATH, index=False)
    logger.info("Saved: %s", config.PROCESSED_DATA_PATH.name)
    return articles