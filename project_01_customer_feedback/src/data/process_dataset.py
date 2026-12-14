import pandas as pd

import config
from src.data.load_data import load_data
from src.data.preprocess import clean_batch, create_sentiment
from src.utils.logger import get_logger

logger = get_logger(__name__)


def process_dataset() -> pd.DataFrame:
    """Run the full preparation pipeline once and save the result."""
    reviews = load_data(config.RAW_DATA_PATH)
    logger.info("Loaded %d rows", len(reviews))

    # Keep only the columns we need
    reviews = reviews[[config.TEXT_COLUMN, config.RATING_COLUMN]]

    # Remove empty and duplicate reviews (duplicates would leak into the test set)
    reviews = reviews.dropna(subset=[config.TEXT_COLUMN])
    reviews = reviews.drop_duplicates(subset=config.TEXT_COLUMN)
    logger.info("After removing empty/duplicate reviews: %d rows", len(reviews))

    reviews[config.LABEL_COLUMN] = reviews[config.TEXT_COLUMN].apply(create_sentiment)
    logger.info("Sentiment labels created")

    reviews[config.CLEAN_COLUMN] = clean_batch(reviews[config.TEXT_COLUMN].tolist())
    logger.info("Text cleaning completed")

    # A review can become empty after cleaning (only stop words) - drop it
    reviews = reviews[reviews[config.CLEAN_COLUMN].str.strip() != ""]
    logger.info("Final rows: %d", len(reviews))

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(config.PROCESSED_DATA_PATH, index=False)
    logger.info("Saved to %s", config.PROCESSED_DATA_PATH)
    return reviews
