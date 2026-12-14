import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

import config
from src.data.load_data import load_data
from src.data.split import split_reviews
from src.features.vectorizer import build_vectorizer
from src.utils.logger import get_logger

logger = get_logger(__name__)

def build_pipeline() -> Pipeline:
    """TF-IDF + Logistic Regression as ONE object (fitted together, saved together)."""
    return Pipeline([
        ("tfidf", build_vectorizer()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])

def train_model() -> Pipeline:
    """Train on the training split only and save the pipeline to disk."""
    reviews = load_data(config.PROCESSED_DATA_PATH)
    train_texts, test_texts, train_labels, test_labels = split_reviews(reviews)
    logger.info("Train: %d reviews | Test: %d reviews", len(train_texts), len(test_texts))

    pipeline = build_pipeline()
    pipeline.fit(train_texts, train_labels)  # TF-IDF learns its vocabulary from TRAIN only
    logger.info("Training completed")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.MODEL_PATH)
    logger.info("Model saved to %s", config.MODEL_PATH)
    return pipeline