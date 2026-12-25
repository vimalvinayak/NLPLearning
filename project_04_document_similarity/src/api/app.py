"""The API: a lawyer's question comes in, the closest clauses go out."""
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

import config
from src.models.search_engine import SearchEngine


# Gives the search engine. lru_cache remembers it, so the model loads only once.
@lru_cache
def get_engine() -> SearchEngine:
    return SearchEngine()


# Runs when the server starts: loads the model before the first question arrives.
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()
    yield


app = FastAPI(title="Legal Clause Search API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")


# What the user must send. Empty or too long gives a 422 error.
class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # "  " becomes "", so it is rejected too
    question: str = Field(min_length=1, max_length=config.QUESTION_MAX_CHARS)


# One clause in the answer.
class ClauseResult(BaseModel):
    score: float
    clause_type: str
    clause_text: str


# The full answer we send back.
class SearchResponse(BaseModel):
    found: bool
    unknown_words: list[str]
    results: list[ClauseResult]


# Shows the web page.
@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")


# Tells a monitoring tool that the server is alive.
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Finds the closest clauses for one question.
@app.post("/search", response_model=SearchResponse)
def search_clauses(request: SearchRequest, engine: SearchEngine = Depends(get_engine)):
    # ask() is in search_engine.py | in: question text | out: found, unknown_words, results
    return engine.ask(request.question)