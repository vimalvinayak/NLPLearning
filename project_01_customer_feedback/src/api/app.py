from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from src.models.predict import SentimentPredictor


app = FastAPI(title="Customer Feedback Sentiment API", version="1.0")
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")
predictor = SentimentPredictor()

class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                      examples=["Battery died in two days, very disappointed"])


class PredictionResponse(BaseModel):
    """The dish: what the API sends back."""
    sentiment: str
    confidence: float

@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """The dining hall: send the web page."""
    return FileResponse(config.FRONTEND_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    """Is the restaurant open? Used by monitoring tools."""
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
def predict(review: ReviewRequest) -> dict:
    """Take one review, return its sentiment + confidence."""
    return predictor.predict(review.text)