"""Model: behaviour on hand-written news (data-driven from tests/data/articles.json)."""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.model

TEST_DATA = json.loads((Path(__file__).parents[1] / "data" / "articles.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", TEST_DATA["published"], ids=lambda case: case["text"][:30])
def test_clear_story_is_published(predictor, case):
    result = predictor.predict(case["text"])
    assert (result["category"], result["action"]) == (case["category"], "publish"), result["top_categories"]


@pytest.mark.parametrize("text", TEST_DATA["needs_editor"], ids=lambda text: text[:30])
def test_unclear_story_goes_to_the_editor(predictor, text):
    assert predictor.predict(text)["action"] == "review"


def test_unknown_words_go_to_the_editor(predictor):
    result = predictor.predict("asdfgh qwerty")
    assert (result["category"], result["action"]) == ("unknown", "review")


def test_output_contract(predictor):
    result = predictor.predict("Virat Kohli hits a century")
    assert set(result) == {"category", "confidence", "action", "top_categories", "key_words"}
    assert 0 <= result["confidence"] <= 1
    assert len(result["top_categories"]) == 3


@pytest.mark.xfail(strict=True, reason="Known issue: the model has no 'not news' category")
def test_small_talk_is_not_published(predictor):
    assert predictor.predict("The weather is nice today")["action"] == "review"