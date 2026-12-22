"""Quality gate: FAIL the run if a retrained model is worse than the business accepts."""
import pytest
from sklearn.metrics import f1_score, recall_score

import config
from src.data.load_data import load_data
from src.data.split import split_articles

pytestmark = pytest.mark.model

MIN_MACRO_F1 = 0.87            # all categories together (today: 0.90)
MIN_CATEGORY_RECALL = 0.65     # no category may be ignored (today: 0.75, science)
MIN_PUBLISHED_ACCURACY = 0.95  # what readers see (today: 0.97)
MAX_REVIEW_SHARE = 0.15        # the editor's workload (today: 0.11)


@pytest.fixture(scope="module")
def split():
    """The SAME split as training and evaluation (random_state 42)."""
    if not config.PROCESSED_DATA_PATH.exists():
        pytest.skip("Processed data missing: run main.py first")
    return split_articles(load_data(config.PROCESSED_DIR, config.PROCESSED_DATA_PATH.name))


@pytest.fixture(scope="module")
def scored(predictor, split):
    """Real labels, predicted labels and confidence for the test articles."""
    _, texts, _, labels = split
    probabilities = predictor.classifier.predict_proba(predictor.vectorizer.transform(texts))
    predicted = predictor.classifier.classes_[probabilities.argmax(axis=1)]
    return labels.to_numpy(), predicted, probabilities.max(axis=1).round(2)


def test_no_article_is_in_both_train_and_test(split):
    train_texts, test_texts, _, _ = split
    assert set(train_texts).isdisjoint(test_texts)


def test_macro_f1(scored):
    labels, predicted, _ = scored
    assert f1_score(labels, predicted, average="macro") >= MIN_MACRO_F1


def test_no_category_is_ignored(scored):
    labels, predicted, _ = scored
    recalls = recall_score(labels, predicted, average=None, labels=config.CATEGORIES)
    weak = {name: round(recall, 2) for name, recall in zip(config.CATEGORIES, recalls) if recall < MIN_CATEGORY_RECALL}
    assert not weak, f"Recall below {MIN_CATEGORY_RECALL}: {weak}"


def test_published_stories_are_correct(scored):
    labels, predicted, confidence = scored
    published = confidence >= config.REVIEW_THRESHOLD
    assert (labels == predicted)[published].mean() >= MIN_PUBLISHED_ACCURACY


def test_editor_is_not_overloaded(scored):
    _, _, confidence = scored
    assert (confidence < config.REVIEW_THRESHOLD).mean() <= MAX_REVIEW_SHARE