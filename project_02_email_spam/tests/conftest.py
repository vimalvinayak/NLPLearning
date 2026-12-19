"""Shared fixtures: pytest finds this file automatically and gives these to any test that asks by name."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
from src.storage.email_store import EmailStore


@pytest.fixture(scope="session")
def predictor():
    """The real trained model, loaded ONCE for the whole run."""
    if not config.MODEL_PATH.exists():
        pytest.skip("Model not trained yet: run main.py first")
    from src.models.predict import SpamPredictor
    return SpamPredictor()


@pytest.fixture
def store(tmp_path: Path) -> EmailStore:
    """A fresh, empty database for EACH test, in a temp folder (never the real data/emails.db)."""
    return EmailStore(tmp_path / "test_emails.db")


@pytest.fixture
def client(store: EmailStore, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The API wired to the temp database. Imported here so unit-only runs never load the model."""
    import src.api.app as api
    monkeypatch.setattr(api, "store", store)  # swap the real DB for the temp one; undone after the test
    return TestClient(api.app)
