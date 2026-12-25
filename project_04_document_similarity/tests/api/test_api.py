"""API tests: every endpoint, good input and bad input."""
import pytest

import config

pytestmark = pytest.mark.api


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_home_shows_the_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Clause Finder" in response.text


def test_search_returns_clauses(client):
    response = client.post("/search", json={"question": "salaryy"})
    answer = response.json()
    assert response.status_code == 200
    assert answer["found"] is True
    assert len(answer["results"]) == config.TOP_K
    assert set(answer["results"][0]) == {"score", "clause_type", "clause_text"}


# Not an error: the question was fine, there is just nothing to show.
def test_unrelated_question_is_200_not_an_error(client):
    response = client.post("/search", json={"question": "best pizza in town"})
    assert response.status_code == 200
    assert response.json() == {"found": False, "unknown_words": ["pizza"], "results": []}


# The request itself is wrong, so the search must not run.
@pytest.mark.parametrize("body", [
    {},                                                         # no question at all
    {"question": ""},
    {"question": "   "},
    {"question": "x" * (config.QUESTION_MAX_CHARS + 1)},        # too long
])
def test_bad_request_is_422(client, body):
    assert client.post("/search", json=body).status_code == 422