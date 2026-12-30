"""API tests: every endpoint, good input and bad input."""
import pytest

import config

pytestmark = pytest.mark.api


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_home_shows_the_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Product Finder" in response.text


# The customer types a text
def test_search_returns_products(client):
    response = client.post("/search", json={"text": "moblie cover"})
    answer = response.json()
    assert response.status_code == 200
    assert answer["searched_for"] == "mobile cover"
    assert len(answer["results"]) == config.TOP_K
    assert set(answer["results"][0]) == {"product_id", "name", "category", "image", "score"}


# Not an error: the text was fine, there is just nothing to show.
def test_nothing_found_is_200_not_an_error(client):
    response = client.post("/search", json={"text": "the for"})
    assert response.status_code == 200
    assert response.json() == {"searched_for": "", "results": []}


# The first and last allowed values must work.
@pytest.mark.parametrize("top_k", [1, config.MAX_TOP_K])
def test_top_k_limits_are_allowed(client, top_k):
    typed = client.post("/search", json={"text": "shirt", "top_k": top_k})
    clicked = client.get("/products/0/similar", params={"top_k": top_k})
    assert len(typed.json()["results"]) == top_k
    assert len(clicked.json()["results"]) == top_k


# The request itself is wrong, so the search must not run.
@pytest.mark.parametrize("body", [
    {},                                                   # no text at all
    {"text": "   "},
    {"text": "x" * (config.TEXT_MAX_CHARS + 1)},          # too long
    {"text": "shirt", "top_k": 0},
    {"text": "shirt", "top_k": config.MAX_TOP_K + 1},
])
def test_bad_search_is_422(client, body):
    assert client.post("/search", json=body).status_code == 422


# The customer clicks a product
def test_first_and_last_product_can_be_clicked(client, recommender):
    last_id = len(recommender.products) - 1
    for product_id in [0, last_id]:
        response = client.get(f"/products/{product_id}/similar")
        assert response.status_code == 200
        assert response.json()["searched_for"] == recommender.products.iloc[product_id][config.NAME_COLUMN]


def test_unknown_product_is_404(client, recommender):
    one_too_many = len(recommender.products)
    for product_id in [-1, one_too_many]:
        assert client.get(f"/products/{product_id}/similar").status_code == 404


def test_id_that_is_not_a_number_is_422(client):
    assert client.get("/products/abc/similar").status_code == 422
