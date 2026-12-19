"""Model: behaviour on hand-written emails (data-driven from tests/data/emails.json)."""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.model

TEST_DATA = json.loads((Path(__file__).parents[1] / "data" / "emails.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", TEST_DATA["expected_actions"], ids=lambda case: case["id"])
def test_expected_action(predictor, case):
    result = predictor.predict(case["text"])
    assert result["action"] == case["action"], f"p(spam) = {result['spam_probability']}"


@pytest.mark.parametrize("email", TEST_DATA["real_mail"])
def test_real_mail_is_never_quarantined(predictor, email):
    assert predictor.predict(email)["action"] != "quarantine"


def test_output_contract(predictor):
    result = predictor.predict("Win a free prize now")
    assert set(result) == {"label", "spam_probability", "action", "reason", "spam_words"}
    assert 0 <= result["spam_probability"] <= 1


def test_spam_words_explain_the_decision(predictor):
    result = predictor.predict("Win a free prize now")
    assert {"free", "prize"} <= set(result["spam_words"])
