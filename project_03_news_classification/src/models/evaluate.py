"""Score the saved model on the test split it has never seen."""
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

import config
from src.data.load_data import load_data
from src.data.split import split_articles
from src.models.predict import decide, word_weights
from src.utils.logger import get_logger

logger = get_logger(__name__)


def confusion_table(actual: pd.Series, predicted: pd.Series, labels: list[str]) -> pd.DataFrame:
    """Rows = real category, columns = predicted category."""
    matrix = confusion_matrix(actual, predicted, labels=labels)
    return pd.DataFrame(matrix, index=labels, columns=labels)


def top_words(pipeline: Pipeline, count: int = 8) -> dict[str, list[str]]:
    """The words that push an article most strongly towards each category."""
    words = pipeline.named_steps["vectorizer"].get_feature_names_out()
    return {
        category: [words[i] for i in weights.argsort()[::-1][:count]]
        for category, weights in zip(pipeline.classes_, word_weights(pipeline))
    }


def evaluate_model() -> None:
    articles = load_data(config.PROCESSED_DIR, config.PROCESSED_DATA_PATH.name)
    _, test_texts, _, test_labels = split_articles(articles)
    pipeline = joblib.load(config.MODEL_PATH)

    probabilities = pipeline.predict_proba(test_texts)
    predicted = pipeline.classes_[probabilities.argmax(axis=1)]

    print("\n", classification_report(test_labels, predicted, digits=2))
    print("Rows = real, columns = predicted")
    print(confusion_table(test_labels, predicted, list(pipeline.classes_)).to_string())

    print("\nTop words per category")
    for category, words in top_words(pipeline).items():
        print(f"{category:<14}{', '.join(words)}")

    # Business view: what readers see after unsure stories go to an editor
    result = pd.DataFrame({
        "action": [decide(round(confidence, 2)) for confidence in probabilities.max(axis=1)],
        "correct": predicted == test_labels.to_numpy(),
    })
    published = result[result["action"] == "publish"]
    in_review = result[result["action"] == "review"]
    logger.info("Published: %d, correct: %.1f%%", len(published), 100 * published["correct"].mean())
    logger.info("Sent to editor: %d, mistakes caught: %d of %d",
                len(in_review), (~in_review["correct"]).sum(), (~result["correct"]).sum())