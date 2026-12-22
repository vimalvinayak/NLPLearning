"""FastAPI service: classify a story, save it, and let the editor decide the unsure ones."""
from contextlib import asynccontextmanager
from enum import StrEnum
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

import config
from src.models.predict import NewsPredictor
from src.storage.feed_store import FEEDS, FeedStore

Feed = StrEnum("Feed", FEEDS)  # only these names are accepted, anything else gets a 422


@lru_cache
def get_predictor() -> NewsPredictor:
    """Load the model once, then reuse it."""
    return NewsPredictor()


@lru_cache
def get_store() -> FeedStore:
    """The real database. Tests swap this for a temporary one."""
    return FeedStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()  # load before the first visitor arrives
    yield


app = FastAPI(title="News Classification API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")


class ArticleRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=config.ARTICLE_MAX_CHARS)


class AssignRequest(BaseModel):
    feed: Feed


class CategoryScore(BaseModel):
    category: str
    confidence: float


class ArticleResponse(BaseModel):
    id: int
    text: str
    model_category: str
    confidence: float
    top_categories: list[CategoryScore]
    feed: str | None  # None = waiting for the editor
    decided_by: str | None
    created_at: str
    key_words: list[str] = []


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/articles", response_model=ArticleResponse, status_code=201)
def add_article(
    request: ArticleRequest,
    predictor: NewsPredictor = Depends(get_predictor),
    store: FeedStore = Depends(get_store),
):
    """Classify a story and save it: sure ones go to a feed, unsure ones to review."""
    prediction = predictor.predict(request.text)
    article_id = store.add(request.text, prediction)
    return {**store.get(article_id), "key_words": prediction["key_words"]}


@app.get("/feeds/{feed}", response_model=list[ArticleResponse])
def list_feed(feed: Feed, store: FeedStore = Depends(get_store)):
    return store.list_feed(feed)


@app.get("/review", response_model=list[ArticleResponse])
def review_queue(store: FeedStore = Depends(get_store)):
    return store.review_queue()


@app.patch("/articles/{article_id}", response_model=ArticleResponse)
def assign_feed(article_id: int, request: AssignRequest, store: FeedStore = Depends(get_store)):
    """The editor chooses the feed."""
    if not store.assign(article_id, request.feed):
        raise HTTPException(status_code=404, detail="Article not found")
    return store.get(article_id)


@app.get("/stats")
def stats(store: FeedStore = Depends(get_store)) -> dict[str, int]:
    return store.counts()