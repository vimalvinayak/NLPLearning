"""Model tests: does the search behave the way a customer expects?"""
import pytest

import config

pytestmark = pytest.mark.model


# ask() is in search_engine.py | in: question, top_k, category | out: searched_for, found, results
@pytest.mark.parametrize("question, expected_category", [
    ("my money has not come back", "Refunds"),       # normal sentence
    ("SSO", "Authentication"),                       # exact product word
    ("refnd status", "Refunds"),                     # typo
    ("how do I cancle my order", "Orders"),          # typo inside a sentence
])
def test_first_article_has_the_right_category(engine, question, expected_category):
    assert engine.ask(question)["results"][0]["category"] == expected_category


def test_answer_shows_the_corrected_words(engine):
    assert engine.ask("refnd status")["searched_for"] == "refund status"


# Our articles use none of these words, so the search must not guess.
@pytest.mark.parametrize("question", ["best pizza in town", "", "???", "the is of"])
def test_no_good_match(engine, question):
    answer = engine.ask(question)
    assert answer["found"] is False
    assert answer["results"] == []


def test_category_filter(engine):
    results = engine.ask("refund status", category="Orders")["results"]
    assert len(results) == config.TOP_K
    assert {result["category"] for result in results} == {"Orders"}


def test_user_chooses_how_many_and_best_comes_first(engine):
    scores = [result["score"] for result in engine.ask("refund status", top_k=10)["results"]]
    assert len(scores) == 10
    assert scores == sorted(scores, reverse=True)


# A mistake we know about: our articles say "refund", never "reimbursed".
@pytest.mark.xfail(reason="'reimbursed' is not in our articles", strict=True)
def test_known_mistake_reimbursed(engine):
    assert engine.ask("how long until I get reimbursed")["found"] is True
