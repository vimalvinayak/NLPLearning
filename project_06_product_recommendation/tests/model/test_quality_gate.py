"""Quality gate: FAIL the run if a retrained model is worse than the business accepts."""
import pytest

import config
from src.models.evaluate import score_all

pytestmark = pytest.mark.model

MIN_TYPED = 0.80    # all 46 typed searches (today: 0.87)
MIN_CLICKED = 0.75  # 160 clicked products (today: 0.81)
MIN_TYPO = 0.90     # typos (today: 1.00)

OUR_WEIGHT = f"key {config.KEYWORD_WEIGHT:.0%}"  # the column of the weight we use: "key 25%"


# score_all() is in evaluate.py | in: recommender | out: one row per search, one column per keyword weight
@pytest.fixture(scope="module")
def scores(recommender):
    return score_all(recommender)


# Only the typed searches.
@pytest.fixture(scope="module")
def typed(scores):
    return scores[scores["kind"] != "clicked"]


def test_typed_searches(typed):
    assert typed[OUR_WEIGHT].mean() >= MIN_TYPED


@pytest.mark.parametrize("kind, minimum", [("clicked", MIN_CLICKED), ("typed: typo", MIN_TYPO)])
def test_each_kind(scores, kind, minimum):
    assert scores.loc[scores["kind"] == kind, OUR_WEIGHT].mean() >= minimum


# If keyword alone or meaning alone were better, mixing them would only add work.
@pytest.mark.parametrize("one_search", ["key 100%", "key 0%"])
def test_hybrid_is_better_than_one_search(typed, one_search):
    assert typed[OUR_WEIGHT].mean() > typed[one_search].mean()
