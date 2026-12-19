"""Quality gate: FAIL the run if a retrained model is worse than the business accepts."""
import pytest
from sklearn.metrics import recall_score

import config
from src.data.load_data import load_data
from src.data.split import split_emails

pytestmark = pytest.mark.model

MIN_SPAM_RECALL = 0.95             # catch at least 95% of spam (today: 0.99)
MAX_REAL_MAIL_QUARANTINED = 0.02   # at most 2% of real mail auto-quarantined (today: 0.6%)


@pytest.fixture(scope="module")
def holdout():
    """The SAME test split as training/evaluation (random_state 42)."""
    if not config.PROCESSED_DATA_PATH.exists():
        pytest.skip("Processed data missing: run main.py first")
    _, test_texts, _, test_labels = split_emails(load_data(config.PROCESSED_DATA_PATH))
    return test_texts, test_labels


def test_spam_recall(predictor, holdout):
    texts, labels = holdout
    recall = recall_score(labels, predictor.pipeline.predict(texts), pos_label="spam")
    assert recall >= MIN_SPAM_RECALL, f"spam recall {recall:.3f} < {MIN_SPAM_RECALL}"


def test_real_mail_auto_quarantine_rate(predictor, holdout):
    texts, labels = holdout
    real_mail = texts[labels == "ham"]
    spam_probabilities = predictor.pipeline.predict_proba(real_mail)[:, predictor.spam_column]
    rate = (spam_probabilities >= config.QUARANTINE_THRESHOLD).mean()
    assert rate <= MAX_REAL_MAIL_QUARANTINED, f"{rate:.1%} of real mail auto-quarantined"
