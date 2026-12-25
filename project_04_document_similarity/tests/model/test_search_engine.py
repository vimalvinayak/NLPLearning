"""Model tests: does the search behave the way a lawyer expects?"""
import pytest

import config

pytestmark = pytest.mark.model


# Collects the clause types of an answer, for example {"base-salary", "payment"}.
def found_types(answer: dict) -> set[str]:
    return {result["clause_type"] for result in answer["results"]}


# ask() is in search_engine.py | in: question text | out: found, unknown_words, results
@pytest.mark.parametrize("question, expected_type", [
    ("How much will the employee earn every year?", "base-salary"),   # different words, same meaning
    ("Protection against fire, theft and accidents", "Insurance"),
    ("salaryy", "base-salary"),                                       # typos
    ("insurence", "Insurance"),
])
def test_finds_the_right_clause_type(engine, question, expected_type):
    assert expected_type in found_types(engine.ask(question))


def test_unrelated_question_gets_no_match(engine):
    answer = engine.ask("best pizza in town")
    assert answer == {"found": False, "unknown_words": ["pizza"], "results": []}


# These leave no words after cleaning. The search must say "not found", not crash.
@pytest.mark.parametrize("question", ["", "???", "the is of"])
def test_question_without_real_words(engine, question):
    assert engine.ask(question)["found"] is False


# If a lawyer pastes one of our own clauses, that clause must come first.
def test_a_clause_finds_itself(engine):
    clause = engine.clauses[config.TEXT_COLUMN].iloc[100]
    first_result = engine.ask(clause)["results"][0]
    assert first_result["clause_text"] == clause
    assert first_result["score"] == 1.0


def test_best_result_comes_first(engine):
    scores = [result["score"] for result in engine.ask("employee salary")["results"]]
    assert len(scores) == config.TOP_K
    assert scores == sorted(scores, reverse=True)


# A mistake we know about: our clauses say "terminate", almost never "walk".
@pytest.mark.xfail(reason="'walk' is not a common word in our clauses", strict=True)
def test_known_mistake_walk_away(engine):
    assert engine.ask("When can we walk away from the deal?")["found"] is True