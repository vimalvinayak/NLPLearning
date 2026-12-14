import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import config
from src.data.load_data import load_data
from src.data.split import split_reviews
from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_model() -> None:
    """Load the saved model, predict the test split, print report + confusion matrix."""
    pipeline = joblib.load(config.MODEL_PATH)
    reviews = load_data(config.PROCESSED_DATA_PATH)
    _, test_texts, _, test_labels = split_reviews(reviews)  # same split as training
    predictions = pipeline.predict(test_texts)

    print(classification_report(test_labels, predictions, zero_division=0))

    matrix = confusion_matrix(test_labels, predictions, labels=config.LABELS)
    matrix_table = pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in config.LABELS],
        columns=[f"pred_{label}" for label in config.LABELS],
    )
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(matrix_table)

    # Business metric: of all real complaints, how many did we catch?
    caught = matrix[0, 0]      # row 0 = actual negative, column 0 = predicted negative
    total = matrix[0].sum()
    logger.info("Complaints caught: %d of %d (negative recall %.0f%%)",
                caught, total, 100 * caught / total)