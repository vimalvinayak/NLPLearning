"""API tests: every endpoint, good input and bad input."""
import pytest

import config

pytestmark = pytest.mark.api


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_home_shows_the_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Help Centre" in response.text


def test_categories(client):
    categories = client.get("/categories").json()
    assert len(categories) == 15
    assert "Refunds" in categories


def test_search_returns_articles(client):
    response = client.post("/search", json={"question": "refnd status"})
    answer = response.json()
    assert response.status_code == 200
    assert answer["found"] is True
    assert len(answer["results"]) == config.TOP_K
    assert set(answer["results"][0]) == {"score", "document_id", "category", "title", "content"}


def test_category_and_top_k_reach_the_search(client):
    body = {"question": "refund status", "category": "Orders", "top_k": 3}
    results = client.post("/search", json=body).json()["results"]
    assert [result["category"] for result in results] == ["Orders"] * 3


# Not an error: the question was fine, there is just nothing to show.
def test_no_match_is_200_not_an_error(client):
    response = client.post("/search", json={"question": "best pizza in town"})
    assert response.status_code == 200
    assert response.json() == {"searched_for": "best pizza town", "found": False, "results": []}


# The first and last allowed values must work.
@pytest.mark.parametrize("top_k", [1, config.MAX_TOP_K])
def test_top_k_limits_are_allowed(client, top_k):
    response = client.post("/search", json={"question": "refund", "top_k": top_k})
    assert len(response.json()["results"]) == top_k


# The request itself is wrong, so the search must not run.
@pytest.mark.parametrize("body", [
    {},                                                         # no question at all
    {"question": "   "},
    {"question": "x" * (config.QUESTION_MAX_CHARS + 1)},        # too long
    {"question": "refund", "top_k": 0},
    {"question": "refund", "top_k": config.MAX_TOP_K + 1},
    {"question": "refund", "category": "Cars"},                 # checked by our own code
])
def test_bad_request_is_422(client, body):
    assert client.post("/search", json=body).status_code == 422
