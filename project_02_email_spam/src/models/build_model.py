"""Lifecycle stage 6 - Model choice: the ONE place to swap the algorithm."""
from sklearn.linear_model import LogisticRegression

import config


def build_model() -> LogisticRegression:
    """Return an untrained Logistic Regression. 'balanced' = spam mistakes weigh more (fewer spam rows)."""
    return LogisticRegression(class_weight="balanced", max_iter=config.LOGREG_MAX_ITER)