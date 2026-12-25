"""Quality gate: FAIL the run if a retrained model is worse than the business accepts."""
import pytest

from src.models.evaluate import precision_at_k

pytestmark = pytest.mark.model

MIN_PRECISION_AT_5 = 0.82       # results with the right clause type (today: 0.86)
MIN_GOOD_ANSWERED = 0.85        # good questions that get an answer (today: 0.91)
MIN_TYPO_ANSWERED = 0.90        # typos that get an answer (today: 1.00)
MIN_UNRELATED_REJECTED = 0.80   # unrelated questions we refuse (today: 0.89)


# Gives the share of questions that got an answer: 0.9 = 9 of 10.
def answered_share(engine, questions: list[str]) -> float:
    answered = [question for question in questions if engine.ask(question)["found"]]
    return len(answered) / len(questions)


# precision_at_k() is in evaluate.py | in: search engine | out: Precision@5 (0 to 1)
def test_precision_at_5(engine):
    assert precision_at_k(engine) >= MIN_PRECISION_AT_5


def test_good_questions_get_an_answer(engine, questions):
    assert answered_share(engine, questions["good"]) >= MIN_GOOD_ANSWERED


def test_typos_get_an_answer(engine, questions):
    assert answered_share(engine, questions["typo"]) >= MIN_TYPO_ANSWERED


def test_unrelated_questions_are_rejected(engine, questions):
    rejected = 1 - answered_share(engine, questions["unrelated"])
    assert rejected >= MIN_UNRELATED_REJECTED