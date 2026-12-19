"""Lifecycle stage 6 - Model Training: fit vectorizer + model together, save one file."""
import joblib
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

import config
from src.data.load_data import load_data
from src.data.split import split_emails
from src.features.vectorizer import build_vectorizer
from src.models.build_model import build_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_pipeline() -> Pipeline:
    """Vectorizer + model as ONE object, so they can never get out of sync."""
    return Pipeline([
        ("vectorizer", build_vectorizer()),
        ("classifier", build_model()),
    ])


def train_model() -> Pipeline:
    """Fit on the training split only, then save the whole pipeline."""
    emails = load_data(config.PROCESSED_DATA_PATH)
    train_texts, test_texts, train_labels, test_labels = split_emails(emails)
    logger.info("Train: %d | Test: %d", len(train_texts), len(test_texts))

    pipeline = build_pipeline()
    pipeline.fit(train_texts, train_labels)
    vocabulary = len(pipeline.named_steps["vectorizer"].vocabulary_)
    logger.info("Vocabulary: %d words and word pairs", vocabulary)
    logger.info("Train accuracy: %.3f", accuracy_score(train_labels, pipeline.predict(train_texts)))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_PATH)
    logger.info("Saved: %s", config.MODEL_PATH.name)
    return pipeline