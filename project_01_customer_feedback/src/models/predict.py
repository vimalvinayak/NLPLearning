from pathlib import Path

import joblib

import config
from src.data.preprocess import clean_text

class SentimentPredictor:
    """Loads the saved pipeline ONCE, then predicts many reviews (used by CLI and API)."""

    def __init__(self, model_path: Path = config.MODEL_PATH) -> None:
        self.pipeline = joblib.load(model_path)

    def predict(self, review: str) -> dict:
        """Return the sentiment and the model's confidence for one review."""
        cleaned = clean_text(review)  # SAME cleaning as training
        probabilities = self.pipeline.predict_proba([cleaned])[0]
        best = probabilities.argmax()
        return {
            "sentiment": str(self.pipeline.classes_[best]),
            "confidence": round(float(probabilities[best]), 2),
        }


def run_cli() -> None:
    """Type reviews in the terminal and see predictions. Type 'quit' to stop."""
    predictor = SentimentPredictor()
    while True:
        review = input("\nEnter review (or 'quit'): ").strip()
        if review.lower() == "quit":
            break
        if not review:
            continue
        print("Prediction:", predictor.predict(review))
