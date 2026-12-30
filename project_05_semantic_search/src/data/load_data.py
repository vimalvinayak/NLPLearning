"""Load the raw help articles from one CSV file."""
from pathlib import Path

import pandas as pd

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Reads the CSV and keeps only the columns the search needs.
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    columns = [config.ID_COLUMN, config.CATEGORY_COLUMN, config.TITLE_COLUMN, config.CONTENT_COLUMN]
    articles = pd.read_csv(path, usecols=columns)
    logger.info("Loaded %d articles", len(articles))
    return articles