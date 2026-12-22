"""Predict one article: category, confidence, and publish or review."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

import config
from src.data.preprocess import clean_text


def decide(confidence: float) -> str:
    """Business rule: sure stories go to their feed, unsure ones to an editor."""
    return "publish" if confidence >= config.REVIEW_THRESHOLD else "review"


def word_weights(pipeline: Pipeline) -> np.ndarray:
    """One row per category, one column per word (average of the 5 calibrated SVMs)."""
    copies = pipeline.named_steps["classifier"].calibrated_classifiers_
    return np.mean([copy.estimator.coef_ for copy in copies], axis=0)


class NewsPredictor:
    """Loads the saved pipeline ONCE, then classifies many articles (used by the API)."""

    def __init__(self, model_path: Path = config.MODEL_PATH) -> None:
        pipeline = joblib.load(model_path)
        self.vectorizer = pipeline.named_steps["vectorizer"]
        self.classifier = pipeline.named_steps["classifier"]
        self.words = self.vectorizer.get_feature_names_out()
        self.weights = word_weights(pipeline)

    def key_words(self, vector, category: int, count: int = 5) -> list[str]:
        """Words in THIS article that pushed it most towards the category."""
        contributions = vector.toarray()[0] * self.weights[category]
        top = contributions.argsort()[::-1][:count]
        return [str(self.words[i]) for i in top if contributions[i] > 0]

    def predict(self, text: str) -> dict:
        vector = self.vectorizer.transform([clean_text(text)])  # SAME cleaning as training
        if vector.nnz == 0:  # no word the model knows, so an editor decides
            return {"category": "unknown", "confidence": 0.0, "action": "review",
                    "top_categories": [], "key_words": []}

        probabilities = self.classifier.predict_proba(vector)[0]
        ranked = probabilities.argsort()[::-1]
        top_categories = [
            {"category": str(self.classifier.classes_[i]), "confidence": round(float(probabilities[i]), 2)}
            for i in ranked[:3]
        ]
        best = top_categories[0]
        return {
            "category": best["category"],
            "confidence": best["confidence"],
            "action": decide(best["confidence"]),
            "top_categories": top_categories,  # helps the editor choose quickly
            "key_words": self.key_words(vector, ranked[0]),
        }


def run_cli() -> None:
    """Try the model by typing news (press Enter on an empty line to stop)."""
    predictor = NewsPredictor()
    while text := input("\nEnter news: ").strip():
        for name, value in predictor.predict(text).items():
            print(f"  {name}: {value}")


if __name__ == "__main__":
    run_cli()