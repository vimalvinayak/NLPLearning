"""Load the raw product catalogue from one CSV file."""
from pathlib import Path

import pandas as pd

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Reads the CSV and keeps the columns for the model and for the product card.
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    columns = [config.FILE_NUMBER_COLUMN] + config.TEXT_COLUMNS + config.CARD_COLUMNS
    products = pd.read_csv(path, usecols=columns)
    logger.info("Loaded %d products", len(products))
    return products