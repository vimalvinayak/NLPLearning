# Project 01 - Customer Feedback Sentiment Analysis

Classifies a customer review as **positive**, **negative** or **neutral**, so complaints can be found without
reading every review. The project goes end to end: data cleaning, a TF-IDF + Logistic Regression model, a FastAPI
service, a web page and automated tests, all running locally.

![Demo: positive, negative and a low-confidence review flagged for manual check, plus empty-input validation](demo.gif)

## Architecture

![Architecture: web page, API, predictor, saved model, training, tests](architecture.png)

## Summary

| Item | Value |
|---|---|
| Data | 1,597 Amazon product reviews (Datafiniti, Kaggle) -> 1,047 after removing duplicates |
| Labels | VADER compound score: >= 0.05 positive, <= -0.05 negative, otherwise neutral |
| Text cleaning | Lowercase, remove links, punctuation -> space, spaCy lemmas, stop words removed (negations kept) |
| Model | scikit-learn `Pipeline`: TF-IDF (10,000 features, 1-2 grams) + Logistic Regression (`class_weight="balanced"`) |
| Test result | Accuracy 0.84, **negative recall 0.35 (7 of 20 complaints caught)**, macro F1 0.42 |
| Serving | FastAPI (`/predict`, `/health`) + HTML/CSS/JS page on the same server |
| Tests | 19 pytest tests (cleaning, model, API) - all passing |

## How it works

```
BUILD (offline, run once)
  data/raw/amazon_product_reviews.csv
    -> process_dataset()  : de-duplicate, VADER labels, clean text
    -> data/processed/cleaned_reviews.csv
    -> train_model()      : stratified 80/20 split, fit TF-IDF + LogReg on train only
    -> models/sentiment_pipeline.pkl
    -> evaluate_model()   : classification report + confusion matrix on the test split

SERVE (online)
  Browser (frontend/) --fetch POST /predict--> FastAPI (src/api/app.py)
    -> SentimentPredictor: clean_text() -> pipeline.predict_proba() -> {"sentiment", "confidence"}
```

Training and serving use the same `clean_text` logic; a test checks that batch cleaning (training) and single
cleaning (API) give identical output, to prevent train/serve skew.

## Project structure

```
project_01_customer_feedback/
├── config.py                  # all paths and settings in one place
├── main.py                    # interactive CLI: type a review, get a prediction
├── pytest.ini                 # test settings (tests folder, import path)
├── demo.gif                   # the web page in action (shown above)
├── architecture.png           # the architecture picture (shown above)
├── data/
│   ├── raw/                   # original CSV (not committed)
│   └── processed/             # cleaned_reviews.csv (generated)
├── models/                    # sentiment_pipeline.pkl (generated)
├── frontend/                  # index.html, style.css, app.js
├── src/
│   ├── data/
│   │   ├── load_data.py       # read a CSV, clear error if missing
│   │   ├── preprocess.py      # VADER labelling + text cleaning (clean_text / clean_batch)
│   │   ├── process_dataset.py # raw -> cleaned_reviews.csv
│   │   └── split.py           # stratified train/test split (shared by train + evaluate)
│   ├── features/
│   │   └── vectorizer.py      # unfitted TfidfVectorizer
│   ├── models/
│   │   ├── train.py           # build + fit the Pipeline, save the .pkl
│   │   ├── evaluate.py        # report, confusion matrix, complaints caught
│   │   └── predict.py         # SentimentPredictor (loads the model once) + CLI loop
│   ├── api/
│   │   └── app.py             # FastAPI app: "/", "/health", "/predict"
│   └── utils/
│       └── logger.py          # timestamped logging
└── tests/
    ├── test_preprocess.py     # labelling and cleaning
    ├── test_predict.py        # model output shape + sanity cases
    └── test_api.py            # endpoints and input validation
```

## How to run

Tested on Windows 11, Python 3.11, PowerShell. One virtual environment and one `requirements.txt` are shared by
all projects in the `NLP` folder.

### 1. Setup (once, from the `NLP` folder)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The VADER lexicon downloads automatically the first time `preprocess.py` is imported.

### 2. Data

Place the Datafiniti Amazon consumer reviews file (original name `7817_1.csv`) at:

```
data/raw/amazon_product_reviews.csv
```

### 3. Build the model (from `project_01_customer_feedback`)

```powershell
python -c "from src.data.process_dataset import process_dataset; process_dataset()"
python -c "from src.models.train import train_model; train_model()"
python -c "from src.models.evaluate import evaluate_model; evaluate_model()"
```

### 4. Use it

| Option | Command | Where |
|---|---|---|
| Web page | `uvicorn src.api.app:app --reload` | http://127.0.0.1:8000/ |
| API docs (Swagger) | same server | http://127.0.0.1:8000/docs |
| Command line | `python main.py` | type a review, `quit` to exit |

API call from PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType "application/json" -Body '{"text": "Terrible product, waste of money"}'
# sentiment: negative, confidence: 0.65
```

### 5. Tests

```powershell
pytest -v
# 19 passed
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web page |
| GET | `/health` | Returns `{"status": "ok"}` |
| POST | `/predict` | Body `{"text": "..."}` (1-5,000 characters) -> `{"sentiment": "...", "confidence": 0.0-1.0}` |

Empty, missing or too-long text returns HTTP 422 (Pydantic validation). The web page flags predictions below 50%
confidence for manual review.

## Data pipeline

| Step | Rows | Note |
|---|---|---|
| Raw file | 1,597 | 27 columns; text column `reviews.text` |
| Drop missing text | 1,597 | none missing |
| Drop duplicate texts | 1,048 | 549 duplicates (34%) removed |
| Drop reviews empty after cleaning | 1,047 | final dataset |

Labels on the final dataset: positive 906, negative 102, neutral 39 (87% positive).
Split (stratified, `random_state=42`): 837 train / 210 test (182 positive, 20 negative, 8 neutral).

## Results (test set, 210 reviews)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.35 | 0.35 | 0.35 | 20 |
| neutral | 0.00 | 0.00 | 0.00 | 8 |
| positive | 0.89 | 0.93 | 0.91 | 182 |
| **accuracy** | | | **0.84** | 210 |
| macro avg | | | 0.42 | |
| weighted avg | | | 0.83 | |

Confusion matrix (rows = actual, columns = predicted):

| | pred negative | pred neutral | pred positive |
|---|---|---|---|
| actual negative | **7** | 0 | 13 |
| actual neutral | 1 | 0 | 7 |
| actual positive | 12 | 0 | 170 |

**Reading the result:** accuracy is misleading here. A model that always answers "positive" scores 0.87 on this
test set. The business metric is **negative recall** (complaints caught): 7 of 20, or 35%.

## Key decisions

| Decision | Reason |
|---|---|
| Removed duplicate review texts before splitting | With duplicates kept, 39% of test reviews (125 of 320) also appear in training; those are predicted 100% correctly, which inflates accuracy to 0.90. On truly unseen reviews the result matches this version (about 0.84) |
| TF-IDF fitted inside a `Pipeline` on the training split only | Avoids leaking test vocabulary and IDF weights into training |
| Punctuation replaced with a space instead of deleted | Deleting it glues words together (`screen.Battery` -> `screenbattery`); apostrophes are removed first so `don't` -> `not` survives |
| Stratified split | Keeps the 87/10/4 class ratio in both train and test |
| One cleaning function shared by training and serving, with a test | Prevents train/serve skew |
| No alert when a complaint arrives | Out of scope; in a company this would be one `notify()` call to Slack, Teams or email |

## Limitations and next steps

1. **Labels are VADER's guesses, not ground truth.** VADER agrees with the star ratings 81% overall, but it labels
   46% of 1-2 star reviews as positive. The model learns VADER's mistakes, so this caps quality.
   Next step: a human-checked label sample, or an LLM labeller validated against humans.
2. **Small, imbalanced data.** Only 82 negative and 31 neutral training reviews; neutral is never predicted.
   Most "neutral" labels are VADER blind spots (non-English reviews, unknown words such as "overpriced").
3. **Overfitting.** Train accuracy is about 0.98 vs 0.84 on test: 10,000 features for 837 reviews.
4. **No context.** Bag-of-words cannot read context: "hate" appears in 17 reviews, 15 of them positive
   ("I used to hate reading, now I love my Kindle"), so "I hate it" is not seen as negative.
5. **Stop-word list drops meaning.** "nothing" is removed, so "It's okay, nothing special" is predicted negative.
6. **Empty input after cleaning** (for example `!!!`) still gets a prediction (positive, 0.47); the API should
   reject it instead.

## Tech stack

Python 3.11, pandas, NLTK (VADER), spaCy (`en_core_web_sm`), scikit-learn, joblib, FastAPI, Uvicorn, Pydantic,
HTML/CSS/JavaScript, pytest, httpx.
