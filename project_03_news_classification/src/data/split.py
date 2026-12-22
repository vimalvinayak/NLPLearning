"""Split articles into train and test sets (shared by training and evaluation)."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def split_articles(articles: pd.DataFrame) -> list[pd.Series]:
    """Stratified split: same category mix in train and test, same split every run."""
    return train_test_split(
        articles[config.CLEAN_COLUMN],
        articles[config.LABEL_COLUMN],
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=articles[config.LABEL_COLUMN],
    )