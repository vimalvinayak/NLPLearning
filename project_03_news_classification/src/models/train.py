"""Train the vectorizer and the model together, save them as one file."""
import joblib
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

import config
from src.data.load_data import load_data
from src.data.split import split_articles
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
    """Check with cross-validation, fit on the training split, save the pipeline."""
    articles = load_data(config.PROCESSED_DIR, config.PROCESSED_DATA_PATH.name)
    train_texts, test_texts, train_labels, _ = split_articles(articles)
    logger.info("Train: %d | Test: %d", len(train_texts), len(test_texts))

    pipeline = build_pipeline()
    scores = cross_val_score(pipeline, train_texts, train_labels, cv=5, scoring="f1_macro")
    logger.info("Cross-validation macro F1: %.3f (+/- %.3f)", scores.mean(), scores.std())

    pipeline.fit(train_texts, train_labels)
    logger.info("Train accuracy: %.3f", pipeline.score(train_texts, train_labels))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_PATH)
    logger.info("Saved: %s", config.MODEL_PATH.name)
    return pipeline