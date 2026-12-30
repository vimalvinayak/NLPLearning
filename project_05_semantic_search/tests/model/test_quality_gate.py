"""Quality gate: FAIL the run if a retrained model is worse than the business accepts."""
import pytest

from src.models.evaluate import score_questions

pytestmark = pytest.mark.model

MIN_ALL = 0.80     # all 37 questions (today: 0.84)
MIN_EXACT = 0.95   # product words like "SSO" (today: 1.00)
MIN_TYPO = 0.90    # typos (today: 1.00)


# score_questions() is in evaluate.py | in: search engine | out: one row per question, one column per search
@pytest.fixture(scope="module")
def scores(engine):
    return score_questions(engine)


def test_all_questions(scores):
    assert scores["hybrid"].mean() >= MIN_ALL


@pytest.mark.parametrize("kind, minimum", [("exact", MIN_EXACT), ("typo", MIN_TYPO)])
def test_each_kind(scores, kind, minimum):
    assert scores.loc[scores["kind"] == kind, "hybrid"].mean() >= minimum


# If one search alone were better, the hybrid would only add work.
@pytest.mark.parametrize("method", ["keyword", "meaning"])
def test_hybrid_is_better_than_one_search(scores, method):
    assert scores["hybrid"].mean() > scores[method].mean()
