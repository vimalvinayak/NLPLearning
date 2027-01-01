"""Shared fixtures: pytest gives these to any test that asks by name."""
import pytest
from fastapi.testclient import TestClient

import config


# The real recommender, loaded ONCE for the whole run. Unit tests never load it.
@pytest.fixture(scope="session")
def recommender():
    if not config.INDEX_PATH.exists():
        pytest.skip("Models not trained yet: run main.py first")
    from src.models.recommender import Recommender
    return Recommender()


# The API without a real server, using the recommender that is already loaded.
@pytest.fixture
def client(recommender):
    from src.api.app import app, get_recommender
    app.dependency_overrides[get_recommender] = lambda: recommender
    yield TestClient(app)
    app.dependency_overrides.clear()
