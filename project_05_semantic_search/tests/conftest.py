"""Shared fixtures: pytest gives these to any test that asks by name."""
import pytest
from fastapi.testclient import TestClient

import config


# The real search engine, loaded ONCE for the whole run. Unit tests never load it.
@pytest.fixture(scope="session")
def engine():
    if not config.MEANING_MODEL_PATH.exists():
        pytest.skip("Models not trained yet: run main.py first")
    from src.models.search_engine import SearchEngine
    return SearchEngine()


# The API without a real server, using the engine that is already loaded.
@pytest.fixture
def client(engine):
    from src.api.app import app, get_engine
    app.dependency_overrides[get_engine] = lambda: engine
    yield TestClient(app)
    app.dependency_overrides.clear()
