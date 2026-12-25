"""Shared fixtures: pytest gives these to any test that asks by name."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config

QUESTIONS_PATH = Path(__file__).parent / "data" / "questions.json"


# The real search engine, loaded ONCE for the whole run. Unit tests never load it.
@pytest.fixture(scope="session")
def engine():
    if not (config.MODELS_DIR / f"{config.SEARCH_MODEL}.kv").exists():
        pytest.skip("Model not trained yet: run main.py first")
    from src.models.search_engine import SearchEngine
    return SearchEngine()


# Our 84 test questions in three groups: good, typo, unrelated.
@pytest.fixture(scope="session")
def questions() -> dict[str, list[str]]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


# The API without a real server, using the engine that is already loaded.
@pytest.fixture
def client(engine):
    from src.api.app import app, get_engine
    app.dependency_overrides[get_engine] = lambda: engine
    yield TestClient(app)
    app.dependency_overrides.clear()