"""API: every endpoint through TestClient, on a temp database (no uvicorn, no real data touched)."""
import pytest

pytestmark = pytest.mark.api

SPAM = "Congratulations! You have won a free iPhone. Click here to claim your prize now."
HAM = "Hi team, the sprint review is moved to Thursday 3 PM. Please update your Jira tickets before the meeting."
PHISHING = "Your account has been suspended. Verify your password immediately at this link."


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_web_page_and_static_files(client):
    assert "text/html" in client.get("/").headers["content-type"]
    assert client.get("/static/app.js").status_code == 200


def test_predict_classifies_without_saving(client, store):
    response = client.post("/predict", json={"text": SPAM})
    assert response.status_code == 200
    assert response.json()["action"] == "quarantine"
    assert store.counts()["quarantine"] == 0  # /predict never writes to the database


def test_receive_email_is_saved_on_its_shelf(client):
    response = client.post("/emails", json={"text": HAM})
    assert response.status_code == 201
    email = response.json()
    assert (email["action"], email["status"], email["user_label"]) == ("inbox", "inbox", None)
    assert client.get(f"/emails/{email['id']}").json()["text"] == HAM


def test_release_flow(client):
    email = client.post("/emails", json={"text": PHISHING}).json()
    assert email["status"] == "review"
    assert "password" in email["reason"]

    released = client.post(f"/emails/{email['id']}/release").json()
    assert (released["status"], released["user_label"], released["action"]) == ("inbox", "ham", "review")
    assert client.get("/emails", params={"status": "review"}).json() == []
    assert client.get("/stats").json() == {"inbox": 1, "review": 0, "quarantine": 0, "corrections": 1}


def test_report_spam_flow(client):
    email = client.post("/emails", json={"text": HAM}).json()
    reported = client.post(f"/emails/{email['id']}/report-spam").json()
    assert (reported["status"], reported["user_label"]) == ("quarantine", "spam")


def test_html_is_stored_as_plain_text(client):
    """The API returns text unchanged; the page shows it with textContent (XSS-safe)."""
    attack = "<img src=x onerror=alert('hacked')>"
    email = client.post("/emails", json={"text": attack}).json()
    assert client.get(f"/emails/{email['id']}").json()["text"] == attack


@pytest.mark.parametrize("method, path", [
    ("get", "/emails/999"),
    ("post", "/emails/999/release"),
    ("post", "/emails/999/report-spam"),
])
def test_unknown_email_returns_404(client, method, path):
    response = client.request(method, path)
    assert response.status_code == 404
    assert response.json()["detail"] == "Email 999 not found"


@pytest.mark.parametrize("payload", [
    {"text": ""},           # empty
    {},                     # missing field
    {"text": "a" * 20001},  # longer than EMAIL_MAX_CHARS
])
def test_bad_email_returns_422(client, payload):
    assert client.post("/emails", json=payload).status_code == 422


@pytest.mark.parametrize("params", [{"status": "junk"}, {}])
def test_bad_shelf_returns_422(client, params):
    assert client.get("/emails", params=params).status_code == 422
