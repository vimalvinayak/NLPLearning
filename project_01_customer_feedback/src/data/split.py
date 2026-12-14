import pandas as pd
from sklearn.model_selection import train_test_split
import config


def split_reviews(reviews: pd.DataFrame) -> list[pd.Series]:
    """Return train_texts, test_texts, train_labels, test_labels (same class mix in both)."""
    return train_test_split(
        reviews[config.CLEAN_COLUMN],
        reviews[config.LABEL_COLUMN],
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=reviews[config.LABEL_COLUMN],
    )