"""Choose the model. Nothing is fitted here."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

import config


def build_model() -> CalibratedClassifierCV:
    """Linear SVM picks the category; calibration turns its scores into a confidence."""
    svm = LinearSVC(
        C=config.SVM_C,
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
    )
    return CalibratedClassifierCV(svm, cv=5)