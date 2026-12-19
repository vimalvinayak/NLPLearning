"""Lifecycle stage 8 - Model Evaluation: how good is the model on emails it never saw?"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

import config
from src.data.load_data import load_data
from src.data.split import split_emails
from src.models.predict import decide


def top_words(pipeline: Pipeline, count: int = 15) -> tuple[list[str], list[str]]:
    """Words that push the model most towards spam and most towards ham."""
    words = pipeline.named_steps["vectorizer"].get_feature_names_out()
    model = pipeline.named_steps["classifier"]
    spam_score = model.coef_[0]  # classes_ = ['ham', 'spam']: positive weight pushes to spam
    order = np.argsort(spam_score)
    return list(words[order[::-1][:count]]), list(words[order[:count]])


def evaluate_model() -> None:
    """Score the saved pipeline on the test split and show what it learned."""
    pipeline = joblib.load(config.MODEL_PATH)
    emails = load_data(config.PROCESSED_DATA_PATH)
    _, test_texts, _, test_labels = split_emails(emails)  # same split as training
    predictions = pipeline.predict(test_texts)

    print(classification_report(test_labels, predictions, zero_division=0))

    matrix = confusion_matrix(test_labels, predictions, labels=config.LABELS)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in config.LABELS],
        columns=[f"pred_{label}" for label in config.LABELS],
    ))

    # Business view: where test emails really land with the decision band (model only, before the rule guard)
    spam_column = list(pipeline.classes_).index("spam")
    actions = [decide(probability) for probability in pipeline.predict_proba(test_texts)[:, spam_column]]
    landing = pd.crosstab(test_labels.to_numpy(), actions, rownames=["actual"], colnames=["action"])
    print("Where test emails land:")
    print(landing.reindex(index=config.LABELS, columns=["inbox", "review", "quarantine"], fill_value=0))

    spam_words, ham_words = top_words(pipeline)
    print("Top spam words:", spam_words)
    print("Top ham words:", ham_words)