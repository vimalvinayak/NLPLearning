import pandas as pd

import config
from src.data.load_data import load_data
from src.data.preprocess import clean_batch
from src.utils.logger import get_logger

logger = get_logger(__name__)


def process_dataset() -> pd.DataFrame:
    """Load, de-duplicate, clean and save the email dataset."""
    emails = load_data(config.RAW_DATA_PATH)
    emails = emails[[config.TEXT_COLUMN, config.LABEL_COLUMN]]
    logger.info("Loaded: %d emails", len(emails))

    emails = emails.dropna(subset=[config.TEXT_COLUMN])
    logger.info("After dropping missing text: %d", len(emails))

    emails = emails.drop_duplicates(subset=[config.TEXT_COLUMN])
    logger.info("After dropping duplicate emails: %d", len(emails))

    logger.info("Cleaning text with spaCy (about 1-2 minutes)...")
    emails[config.CLEAN_COLUMN] = clean_batch(emails[config.TEXT_COLUMN].tolist())

    emails = emails[emails[config.CLEAN_COLUMN].str.strip() != ""]
    logger.info("After dropping emails empty after cleaning: %d", len(emails))

    emails = emails.drop_duplicates(subset=[config.CLEAN_COLUMN])
    logger.info("After dropping emails identical after cleaning: %d", len(emails))
    logger.info("Labels: %s", emails[config.LABEL_COLUMN].value_counts().to_dict())

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    emails.to_csv(config.PROCESSED_DATA_PATH, index=False)
    logger.info("Saved: %s", config.PROCESSED_DATA_PATH.name)
    return emails