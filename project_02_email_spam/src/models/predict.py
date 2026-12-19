"""Lifecycle stage 9 - Inference: model verdict + rule guard + 'why' words -> where each email goes."""
import re
from pathlib import Path

import joblib

import config
from src.data.preprocess import clean_text

# One pattern from all phrases; "s?" also catches plurals (otps, card details)
CREDENTIAL_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase) for phrase in config.CREDENTIAL_PHRASES) + r")s?\b"
)


def decide(spam_probability: float) -> str:
    """Business rule: turn a spam probability into an action."""
    if spam_probability >= config.QUARANTINE_THRESHOLD:
        return "quarantine"
    if spam_probability >= config.REVIEW_THRESHOLD:
        return "review"
    return "inbox"


def find_credential_request(email: str) -> str | None:
    """Rule guard: return the first credential phrase found (e.g. 'otp'), or None."""
    text = re.sub(r"[^a-z0-9]+", " ", email.lower())  # 'One-Time  Password!' -> 'one time password'
    match = CREDENTIAL_PATTERN.search(text)
    return match.group(0) if match else None


class SpamPredictor:
    """Loads the saved pipeline ONCE, then classifies many emails (used by the API)."""

    def __init__(self, model_path: Path = config.MODEL_PATH) -> None:
        self.pipeline = joblib.load(model_path)
        self.spam_column = list(self.pipeline.classes_).index("spam")
        self.vectorizer = self.pipeline.named_steps["vectorizer"]
        self.words = self.vectorizer.get_feature_names_out()
        self.weights = self.pipeline.named_steps["classifier"].coef_[0]  # classes_ = ['ham', 'spam']: + pushes to spam

    def spam_words(self, cleaned: str, count: int = 5) -> list[str]:
        """Words in THIS email that pushed it most towards spam: TF-IDF value x model weight."""
        values = self.vectorizer.transform([cleaned]).toarray()[0]  # 0 for words not in this email
        contributions = values * self.weights
        top = contributions.argsort()[::-1][:count]
        return [str(self.words[i]) for i in top if contributions[i] > 0]

    def predict(self, email: str) -> dict:
        """Return label, spam probability, action, reason (if a rule fired) and the why-spam words."""
        cleaned = clean_text(email)  # SAME cleaning as training
        if not cleaned:  # only links/numbers/symbols: no words to judge, so a human decides
            return {"label": "unknown", "spam_probability": None, "action": "review",
                    "reason": "No words to judge", "spam_words": []}

        spam_probability = float(self.pipeline.predict_proba([cleaned])[0][self.spam_column])
        action = decide(spam_probability)
        reason = None

        credential = find_credential_request(email)
        if credential:  # rule guard: only makes the decision stricter, never weaker
            reason = f"Asks for sensitive details: {credential}"
            if action == "inbox":
                action = "review"

        return {
            "label": "spam" if spam_probability >= config.REVIEW_THRESHOLD else "ham",
            "spam_probability": round(spam_probability, 2),
            "action": action,
            "reason": reason,
            "spam_words": self.spam_words(cleaned),
        }