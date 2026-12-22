"""API tests: every endpoint, the happy path and the bad input."""
import pytest

pytestmark = pytest.mark.api

SPORTS = "Virat Kohli hits a century as India beat Australia by six wickets"
VACCINE = "Scientists find a new Covid vaccine works in 90% of patients, says WHO"


def add(client, text):
    response = client.post("/articles", json={"text": text})
    assert response.status_code == 201
    return response.json()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_sure_story_is_published(client):
    story = add(client, SPORTS)
    assert (story["feed"], story["decided_by"]) == ("sports", "model")
    assert "kohli" in story["key_words"]
    assert [item["id"] for item in client.get("/feeds/sports").json()] == [story["id"]]


def test_unsure_story_goes_to_review_then_editor_publishes_it(client):
    story = add(client, VACCINE)
    assert story["feed"] is None
    assert len(client.get("/review").json()) == 1

    response = client.patch(f"/articles/{story['id']}", json={"feed": "science"})
    assert response.status_code == 200
    assert response.json()["decided_by"] == "editor"
    assert client.get("/review").json() == []


def test_same_story_twice_is_saved_once(client):
    assert add(client, SPORTS)["id"] == add(client, SPORTS)["id"]
    assert client.get("/stats").json()["sports"] == 1


@pytest.mark.parametrize("text", ["", "   ", "x" * 5001])
def test_bad_text_is_rejected(client, text):
    assert client.post("/articles", json={"text": text}).status_code == 422


def test_unknown_feed_and_unknown_article(client):
    assert client.get("/feeds/cooking").status_code == 422
    assert client.patch("/articles/1", json={"feed": "cooking"}).status_code == 422
    assert client.patch("/articles/999", json={"feed": "sports"}).status_code == 404