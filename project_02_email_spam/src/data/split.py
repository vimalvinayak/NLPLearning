"""Split emails into train and test sets (shared by training and evaluation)."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def split_emails(emails: pd.DataFrame) -> list[pd.Series]:
    """Stratified split: same spam/ham ratio in train and test, same split every run."""
    return train_test_split(
        emails[config.CLEAN_COLUMN],
        emails[config.LABEL_COLUMN],
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=emails[config.LABEL_COLUMN],
    )