"""The API: a typed text or a clicked product comes in, the most similar products go out."""
from contextlib import asynccontextmanager  # for code that runs at server start and stop
from functools import lru_cache              # remembers a function's result

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse   # sends a file, here the web page
from fastapi.staticfiles import StaticFiles  # serves the CSS and JS files
from pydantic import BaseModel, ConfigDict, Field  # check the data that comes in

import config
from src.models.recommender import Recommender


# Gives the recommender. lru_cache remembers it, so the models load only once.
@lru_cache
def get_recommender() -> Recommender:
    return Recommender()


# Runs when the server starts: loads the models before the first customer arrives.
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_recommender()  # before yield = at the start
    yield              # the server runs here


app = FastAPI(title="Product Recommendation API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")  # /static/... = frontend folder


# What the customer must send for a text search. If a rule is broken, FastAPI answers 422.
class SearchRequest(BaseModel):
    # Removes spaces at both ends: "  " becomes "", so it is rejected too
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=config.TEXT_MAX_CHARS)
    top_k: int = Field(default=config.TOP_K, ge=1, le=config.MAX_TOP_K)  # 5 if not sent, 1 to 20


# One product in the answer. Only these 5 values go out, FastAPI drops everything else.
class SimilarProduct(BaseModel):
    product_id: int
    name: str
    category: str
    image: str    # link to the picture
    score: float  # how similar it is, 1.0 = the closest


# The full answer we send back.
class SimilarProductsResponse(BaseModel):
    searched_for: str              # the words after the spelling fix, or the name of the clicked product
    results: list[SimilarProduct]  # best first, an empty list = nothing found


# GET / shows the web page. include_in_schema=False hides it from /docs.
@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(config.FRONTEND_DIR / "index.html")


# GET /health tells a monitoring tool that the server is alive.
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# POST /search: the customer typed a text.
@app.post("/search", response_model=SimilarProductsResponse)
def search_products(request: SearchRequest, recommender: Recommender = Depends(get_recommender)):
    # prepare_text() is in recommender.py | in: a text | out: clean words, typos corrected
    words = recommender.prepare_text(request.text)
    # recommend_for_text() is in recommender.py | in: text, how many | out: list of products
    results = recommender.recommend_for_text(request.text, request.top_k)
    return {"searched_for": " ".join(words), "results": results}


# GET /products/25/similar: the customer clicked product 25.
@app.get("/products/{product_id}/similar", response_model=SimilarProductsResponse)
def similar_products(
    product_id: int,
    top_k: int = Query(default=config.TOP_K, ge=1, le=config.MAX_TOP_K),
    recommender: Recommender = Depends(get_recommender),
):
    # Our IDs go from 0 to 64,986. Without this check, -1 would silently give the last product.
    if product_id < 0 or product_id >= len(recommender.products):
        raise HTTPException(status_code=404, detail=f"There is no product with the ID {product_id}")

    clicked = recommender.products.iloc[product_id]
    # recommend_for_product() is in recommender.py | in: product ID, how many | out: list of products
    results = recommender.recommend_for_product(product_id, top_k)
    return {"searched_for": clicked[config.NAME_COLUMN], "results": results}
