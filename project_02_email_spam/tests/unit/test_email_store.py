"""Unit: the SQLite store, each test on its own empty temp database."""
import pytest

pytestmark = pytest.mark.unit

REVIEW_PREDICTION = {"label": "spam", "spam_probability": 0.6, "action": "review", "reason": None}


def test_add_then_get(store):
    email_id = store.add("Win a prize", REVIEW_PREDICTION)
    email = store.get(email_id)
    assert email["text"] == "Win a prize"
    assert email["status"] == "review"
    assert email["user_label"] is None


def test_get_unknown_id_returns_none(store):
    assert store.get(999) is None


def test_release_moves_to_inbox_and_keeps_model_decision(store):
    email_id = store.add("Win a prize", REVIEW_PREDICTION)
    assert store.release(email_id) is True
    email = store.get(email_id)
    assert (email["status"], email["user_label"], email["action"]) == ("inbox", "ham", "review")


def test_report_spam_moves_to_quarantine(store):
    email_id = store.add("Win a prize", REVIEW_PREDICTION)
    assert store.report_spam(email_id) is True
    assert store.get(email_id)["status"] == "quarantine"


@pytest.mark.parametrize("action", ["release", "report_spam"])
def test_update_unknown_id_returns_false(store, action):
    assert getattr(store, action)(999) is False


def test_list_by_status_newest_first(store):
    first = store.add("first", REVIEW_PREDICTION)
    second = store.add("second", REVIEW_PREDICTION)
    assert [email["id"] for email in store.list_by_status("review")] == [second, first]
    assert store.list_by_status("inbox") == []


def test_counts_and_feedback(store):
    store.add("one", REVIEW_PREDICTION)
    corrected = store.add("two", REVIEW_PREDICTION)
    store.release(corrected)
    assert store.counts() == {"inbox": 1, "review": 1, "quarantine": 0, "corrections": 1}
    assert store.feedback() == [{"text": "two", "user_label": "ham"}]
