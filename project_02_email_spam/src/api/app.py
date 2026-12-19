"""Lifecycle stage 10 - Model Deployment: serve the spam filter + mailbox with FastAPI."""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
from src.models.predict import SpamPredictor
from src.storage.email_store import EmailStore

app = FastAPI(title="Email Spam Detection API", version="1.0")
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")
predictor = SpamPredictor()  # load the model ONCE at startup, not per request
store = EmailStore()         # opens (or creates) data/emails.db once at startup

Shelf = Literal["inbox", "review", "quarantine"]  # one name, reused everywhere


class EmailRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=config.EMAIL_MAX_CHARS, description="Full email text")


class PredictionResponse(BaseModel):
    label: Literal["spam", "ham", "unknown"]
    spam_probability: float | None  # None when the email has no words to judge
    action: Shelf  # the model + rule decision (never changes)
    reason: str | None = None  # why a rule changed the decision (shown in the UI)
    spam_words: list[str] = []  # words in THIS email that pushed it towards spam


class EmailRecord(PredictionResponse):
    """A stored email = the prediction + where it is NOW + the user's correction."""
    id: int
    text: str
    status: Shelf
    user_label: Literal["spam", "ham"] | None
    created_at: str


def _not_found(email_id: int) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Email {email_id} not found")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """The web page (frontend/index.html)."""
    return FileResponse(config.FRONTEND_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    """Liveness check: is the server up, and which model is loaded?"""
    return {"status": "ok", "model": config.MODEL_PATH.name}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: EmailRequest) -> PredictionResponse:
    """Classify only (nothing saved) - quick checks and other services."""
    return PredictionResponse(**predictor.predict(request.text))


@app.post("/emails", response_model=EmailRecord, status_code=201)
def receive_email(request: EmailRequest) -> dict:
    """An email arrives: classify it, save it on the right shelf, return the record + why-spam words."""
    prediction = predictor.predict(request.text)
    email_id = store.add(request.text, prediction)
    return {**store.get(email_id), "spam_words": prediction["spam_words"]}


@app.get("/emails", response_model=list[EmailRecord])
def list_emails(status: Shelf) -> list[dict]:
    """All emails on one shelf, newest first: /emails?status=quarantine"""
    return store.list_by_status(status)


@app.get("/emails/{email_id}", response_model=EmailRecord)
def get_email(email_id: int) -> dict:
    """One stored email by id."""
    email = store.get(email_id)
    if email is None:
        raise _not_found(email_id)
    return email


@app.post("/emails/{email_id}/release", response_model=EmailRecord)
def release_email(email_id: int) -> dict:
    """User says 'not spam': move to inbox, human label = ham."""
    if not store.release(email_id):
        raise _not_found(email_id)
    return store.get(email_id)


@app.post("/emails/{email_id}/report-spam", response_model=EmailRecord)
def report_spam(email_id: int) -> dict:
    """User says 'this is spam': move to quarantine, human label = spam."""
    if not store.report_spam(email_id):
        raise _not_found(email_id)
    return store.get(email_id)


class Stats(BaseModel):
    inbox: int
    review: int
    quarantine: int
    corrections: int  # emails the user released or reported = new training labels


@app.get("/stats", response_model=Stats)
def stats() -> dict:
    """Counts for the Overview tab."""
    return store.counts()