"""The API: a customer's question comes in, the best help articles go out."""
from contextlib import asynccontextmanager  # for code that runs at server start and stop
from functools import lru_cache              # remembers a function's result

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse   # sends a file, here the web page
from fastapi.staticfiles import StaticFiles  # serves the CSS and JS files
from pydantic import BaseModel, ConfigDict, Field  # check the data that comes in

import config
from src.models.search_engine import SearchEngine


# Gives the search engine. lru_cache remembers it, so the models load only once.
@lru_cache
def get_engine() -> SearchEngine:
    return SearchEngine()


# Runs when the server starts: loads the models before the first question arrives.
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()  # before yield = at the start
    yield         # the server runs here; code after yield would run at the stop


app = FastAPI(title="Help Centre Search API", lifespan=lifespan)  # creates the API
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")  # /static/... = frontend folder


# What the user must send.
# Field() = the rules for one value. If a rule is broken, FastAPI answers 422 and our code never runs.
class SearchRequest(BaseModel):
    # Removes spaces at both ends: "  " becomes "", so it is rejected too
    model_config = ConfigDict(str_strip_whitespace=True)

    # Required, because it has no default. min_length = not empty, max_length = not too long
    question: str = Field(min_length=1, max_length=config.QUESTION_MAX_CHARS)

    # Optional: a text or None. None = search in all categories
    category: str | None = None

    # Optional: 5 if not sent. ge = greater or equal, le = less or equal, so 1 to 20
    top_k: int = Field(default=config.TOP_K, ge=1, le=config.MAX_TOP_K)


# One article in the answer.
class ArticleResult(BaseModel):
    score: float      # how well it matches, higher is better
    document_id: str  # the article's number, like KB000001
    category: str     # the topic, like Refunds
    title: str        # the heading the customer sees
    content: str      # the full article text


# The full answer we send back.
class SearchResponse(BaseModel):
    searched_for: str             # the words we really used, after the spelling fix
    found: bool                   # False = no good match
    results: list[ArticleResult]  # the articles, best first


# GET / shows the web page. include_in_schema=False hides it from /docs.
@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")


# GET /health tells a monitoring tool that the server is alive.
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# GET /categories gives all category names, so the web page can fill its category list.
# Depends(get_engine) = FastAPI calls get_engine() and passes the engine in. Tests can pass a fake one.
@app.get("/categories")
def list_categories(engine: SearchEngine = Depends(get_engine)) -> list[str]:
    return engine.categories


# POST /search finds the best articles. response_model = the answer must look like SearchResponse.
@app.post("/search", response_model=SearchResponse)
def search_articles(request: SearchRequest, engine: SearchEngine = Depends(get_engine)):
    # Field() cannot know our category names, so we check this one ourselves
    if request.category is not None and request.category not in engine.categories:
        raise HTTPException(status_code=422, detail=f"Unknown category: {request.category}")
    # ask() is in search_engine.py | in: question, top_k, category | out: searched_for, found, results
    return engine.ask(request.question, request.top_k, request.category)
