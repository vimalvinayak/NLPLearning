"""Unit tests for the news database. The store fixture (conftest.py) is a new empty file each time."""
import pytest

pytestmark = pytest.mark.unit

SURE = {"category": "sports", "confidence": 0.98, "action": "publish",
        "top_categories": [{"category": "sports", "confidence": 0.98}]}
UNSURE = {"category": "science", "confidence": 0.51, "action": "review",
          "top_categories": [{"category": "science", "confidence": 0.51},
                             {"category": "world", "confidence": 0.48}]}


def test_sure_story_goes_to_its_feed(store):
    story_id = store.add("India win the match", SURE)
    assert [story["id"] for story in store.list_feed("sports")] == [story_id]
    assert store.get(story_id)["decided_by"] == "model"
    assert store.review_queue() == []


def test_unsure_story_waits_for_the_editor(store):
    store.add("New vaccine works", UNSURE)
    assert store.list_feed("science") == []
    assert store.review_queue()[0]["top_categories"] == UNSURE["top_categories"]


def test_editor_decision_moves_story_and_becomes_a_label(store):
    story_id = store.add("New vaccine works", UNSURE)
    assert store.assign(story_id, "world") is True
    assert store.review_queue() == []
    assert store.list_feed("world")[0]["decided_by"] == "editor"
    assert store.editor_labels() == [
        {"text": "New vaccine works", "model_category": "science", "feed": "world"}]


def test_same_story_is_saved_once_and_keeps_the_editor_decision(store):
    first_id = store.add("New vaccine works", UNSURE)
    store.assign(first_id, "world")
    assert store.add("  New   vaccine works ", UNSURE) == first_id
    assert store.get(first_id)["feed"] == "world"


def test_wrong_feed_or_unknown_id(store):
    story_id = store.add("India win the match", SURE)
    with pytest.raises(ValueError):
        store.assign(story_id, "cooking")
    assert store.assign(999, "sports") is False
    assert store.get(999) is None


def test_counts(store):
    store.add("India win the match", SURE)
    store.add("New vaccine works", UNSURE)
    store.assign(store.add("Boil pasta", UNSURE), "rejected")
    counts = store.counts()
    assert (counts["sports"], counts["review"], counts["rejected"], counts["world"]) == (1, 1, 1, 0)


def test_dangerous_text_is_stored_as_plain_text(store):
    text = "'); DROP TABLE articles; --"
    assert store.get(store.add(text, SURE))["text"] == text