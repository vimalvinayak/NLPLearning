"""Build the cleaned dataset: drop empty, repeated and too-short clauses, then tokenize."""
import pandas as pd

import config
from src.data.load_data import load_data
from src.data.preprocess import squeeze_spaces, tokenize
from src.utils.logger import get_logger

logger = get_logger(__name__)


def process_dataset() -> pd.DataFrame:
    clauses = load_data(config.RAW_DATA_PATH)
    clauses = clauses[[config.TEXT_COLUMN, config.LABEL_COLUMN]].dropna()
    logger.info("After dropping missing text: %d", len(clauses))

    clauses[config.TEXT_COLUMN] = clauses[config.TEXT_COLUMN].map(squeeze_spaces)
    clauses = clauses.drop_duplicates(subset=config.TEXT_COLUMN)  # keeps the first copy and its type
    logger.info("After dropping repeated clauses: %d", len(clauses))

    word_counts = clauses[config.TEXT_COLUMN].str.split().str.len()
    clauses = clauses[word_counts >= config.MIN_WORDS]
    logger.info("After dropping clauses under %d words: %d", config.MIN_WORDS, len(clauses))

    clauses[config.CLEAN_COLUMN] = clauses[config.TEXT_COLUMN].map(lambda text: " ".join(tokenize(text)))
    clauses = clauses[clauses[config.CLEAN_COLUMN] != ""]
    logger.info("After dropping clauses with no words left: %d", len(clauses))
    logger.info("Clause types: %d", clauses[config.LABEL_COLUMN].nunique())

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clauses.to_csv(config.PROCESSED_DATA_PATH, index=False)
    logger.info("Saved: %s", config.PROCESSED_DATA_PATH.name)
    return clauses