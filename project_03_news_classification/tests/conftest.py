"""Shared fixtures: pytest gives these to any test that asks by name."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
from src.storage.feed_store import FeedStore


@pytest.fixture
def store(tmp_path: Path) -> FeedStore:
    """A fresh, empty database for EACH test, in a temp folder (never the real data/news.db)."""
    return FeedStore(tmp_path / "test_news.db")


@pytest.fixture(scope="session")
def predictor():
    """The real trained model, loaded ONCE for the whole run. Unit tests never load it."""
    if not config.MODEL_PATH.exists():
        pytest.skip("Model not trained yet: run main.py first")
    from src.models.predict import NewsPredictor
    return NewsPredictor()


@pytest.fixture
def client(store: FeedStore, predictor):
    """The API with the temporary database and the shared model."""
    from src.api.app import app, get_predictor, get_store
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_predictor] = lambda: predictor
    yield TestClient(app)
    app.dependency_overrides.clear()