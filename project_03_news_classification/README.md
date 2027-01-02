# Project 03 - News Classification

Reads a news story and files it in one of seven sections: automobile, entertainment, politics, science, sports,
technology or world. When the model is less than 70% sure, the story waits for a **human editor**, and every editor
decision is saved as a labelled example for the next training. End to end: data cleaning, a calibrated Linear SVM,
a FastAPI service with a SQLite database, a web app and 47 automated tests, all running locally.

![Demo: a clear story is published, an unclear one waits for the editor, then appears in its feed](demo.gif)

## Architecture

![Architecture: web page, API, SQLite database, predictor, saved model, training, tests](architecture.png)

## Summary

| Item | Value |
|---|---|
| Data | 12,120 news rows (Kaggle, 7 CSV files) -> **5,010** stories after removing duplicates and unclear labels |
| Text cleaning | spaCy: headline + article, lowercase, links / numbers / symbols removed, lemmas, stop words removed |
| Model | scikit-learn `Pipeline`: TF-IDF (10,000 words and word pairs) + Linear SVM (`class_weight="balanced"`), calibrated to give a confidence |
| Test result (1,002 stories) | Accuracy **0.93**, macro F1 **0.90** over 7 categories |
| Decision rule | 70% sure or more -> published, below 70% -> editor |
| What readers see | **894** of 1,002 stories published automatically, **96.9% correct**; 108 go to the editor, including 43 of the model's 71 mistakes |
| Serving | FastAPI (7 endpoints) + SQLite (`data/news.db`) + HTML/CSS/JS web app on the same server |
| Tests | **47 pytest tests** (unit, model, API) with a quality gate: 46 pass, 1 is a documented known issue |

## What you see in the web app

| Tab | What it does |
|---|---|
| **New story** | Paste a headline or story (or click a sample) and press **Classify story** (or Ctrl+Enter). Shows the section, the model's top guesses against the 70% line, and the words that decided it |
| **Feeds** | The stories in each section, with a count per section. **Move to...** corrects a story in the wrong section |
| **Review** | Stories the model was not sure about. The editor picks one of the model's best guesses, another section, or **Not news** |
| **Overview** | Stories per section and how a story is filed |

## How it works

```
BUILD (offline: python main.py)
  data/raw/inshort_news_data-1..7.csv
    -> process_dataset() : join 7 files, one row per story (majority label, ties dropped), clean text with spaCy
    -> data/processed/cleaned_news.csv
    -> train_model()     : stratified 80/20 split, cross-validation, fit on the train split only
    -> models/news_pipeline.pkl
    -> evaluate_model()  : report, confusion table, top words per category, published / editor view

SERVE (online: uvicorn)
  Browser (frontend/) --fetch--> FastAPI (src/api/app.py)
    POST /articles       -> NewsPredictor.predict() : clean_text() -> confidence per category -> publish or review
                         -> FeedStore.add()         : SQLite data/news.db (feed = NULL while waiting for the editor)
    PATCH /articles/{id} -> FeedStore.assign()      : editor's section + decided_by = editor (a label for retraining)
```

Training and serving use the same `clean_text`, so the model sees the same kind of text in production as in training.

## Project structure

```
project_03_news_classification/
├── config.py                  # all paths, settings and the 70% review rule
├── main.py                    # one command rebuilds everything: process -> train -> evaluate
├── pytest.ini                 # test settings: markers unit / model / api
├── demo.gif                   # the web app in action (shown above)
├── architecture.png           # the architecture picture (shown above)
├── data/
│   ├── raw/                   # the 7 original CSV files (not committed)
│   ├── processed/             # cleaned_news.csv (generated, not committed)
│   └── news.db                # SQLite database, created on the first request (not committed)
├── models/
│   └── news_pipeline.pkl      # trained Pipeline (vectorizer + model in one file, 3 MB)
├── frontend/
│   ├── index.html             # page structure: 4 tabs
│   ├── style.css              # look: one color per section, light / dark theme
│   └── app.js                 # behaviour: calls the API, renders text only (XSS-safe)
├── src/
│   ├── data/
│   │   ├── load_data.py       # find all matching CSV files and join them
│   │   ├── preprocess.py      # clean_text (one story) / clean_batch (many) with spaCy
│   │   ├── process_dataset.py # duplicates, majority label, cleaning; logs the row count after every step
│   │   └── split.py           # stratified train/test split, shared by train + evaluate
│   ├── features/
│   │   └── vectorizer.py      # unfitted TF-IDF vectorizer
│   ├── models/
│   │   ├── build_model.py     # Linear SVM (balanced) + calibration
│   │   ├── train.py           # cross-validation, fit, save the .pkl
│   │   ├── evaluate.py        # report, confusion table, top words, published / editor view
│   │   └── predict.py         # the 70% rule and NewsPredictor (loads the model once)
│   ├── storage/
│   │   └── feed_store.py      # FeedStore: SQLite table + add / get / feeds / review queue / assign / counts
│   ├── api/
│   │   └── app.py             # FastAPI app: web page + endpoints, Pydantic request/response models
│   └── utils/
│       └── logger.py          # timestamped logging
└── tests/
    ├── conftest.py            # fixtures: real model (loaded once), temporary database per test, API client
    ├── data/articles.json     # hand-written news with the expected result
    ├── unit/                  # cleaning, duplicate rule, SQLite store (13 tests)
    ├── model/                 # expected sections, editor cases, known issue, quality gate (26 tests)
    └── api/                   # endpoints, bad input, the full review flow (8 tests)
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

### 2. Start the web app (from `project_03_news_classification`)

The trained model is included, so the app runs without downloading any data.

```powershell
uvicorn src.api.app:app --reload
```

| Open | Address |
|---|---|
| Web app | http://127.0.0.1:8000/ |
| API docs (Swagger) | http://127.0.0.1:8000/docs |

### 3. Rebuild the model (optional)

Download the Kaggle **"News Classification"** dataset (Inshorts news by Kishan Yadav, CC0 public domain):
https://www.kaggle.com/datasets/kishanyadav/inshort-news - unzip it and put the 7 CSV files in `data/raw/`. Then:

```powershell
python main.py    # about 1-2 minutes: process -> train -> evaluate
```

### 4. Tests

```powershell
python -m pytest            # 46 passed, 1 xfailed (the known issue)
python -m pytest -m unit    # only the fast unit layer (13 tests)
```

The quality gate needs `data/processed/cleaned_news.csv`, so without step 3 those 5 tests are skipped.

API call from PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/articles -Method Post `
  -ContentType "application/json" -Body '{"text": "Virat Kohli hits a century as India beat Australia by six wickets"}'
# feed: sports, confidence: 0.98, decided_by: model, key_words: australia, kohli, virat, wicket, virat kohli
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web app |
| GET | `/health` | `{"status": "ok"}` |
| POST | `/articles` | Classify **and save** a story (201). Body `{"text": "..."}` (1-5,000 characters) |
| GET | `/feeds/{feed}` | Stories in one section, newest first |
| GET | `/review` | Stories waiting for the editor, oldest first |
| PATCH | `/articles/{id}` | The editor chooses the section. Body `{"feed": "science"}` (404 if the story does not exist) |
| GET | `/stats` | Stories per section + how many are waiting |

Each story has `model_category`, `confidence`, `top_categories` (the three best guesses), `feed` (`null` while it
waits), `decided_by` (model / editor) and `key_words`. Empty or too-long text and unknown sections return HTTP 422.

## Data pipeline

| Step | Stories | Note |
|---|---|---|
| 7 raw CSV files | 12,120 | no missing values, 7 categories that look balanced |
| One row per story | 5,122 | 6,998 copies removed (58%); one advert appeared 41 times |
| Majority label, ties dropped | 5,012 | some stories had two or more categories; 110 were exact ties |
| Identical after cleaning | 5,010 | 2 more copies |

| Category | Raw rows | Unique stories |
|---|---|---|
| entertainment | 2,036 | 1,133 |
| world | 2,067 | 1,101 |
| sports | 1,900 | 996 |
| technology | 1,791 | 782 |
| politics | 1,596 | 575 |
| science | 1,437 | 258 |
| automobile | 1,293 | 165 |

The copies were hiding a real imbalance: automobile has 7 times fewer stories than entertainment.
Split (stratified, `random_state=42`): 4,008 train / 1,002 test.

## Choosing the model

Compared with 5-fold cross-validation on the training split only. The metric is **macro F1**, because every section
of a news app matters equally:

| Option | Accuracy | Macro F1 | Automobile recall |
|---|---|---|---|
| Naive Bayes | 0.858 | 0.675 | 0.02 |
| Logistic Regression (balanced) | 0.916 | 0.897 | 0.91 |
| Linear SVM | 0.930 | 0.908 | 0.80 |
| Linear SVM + oversampling | 0.930 | 0.911 | 0.83 |
| **Linear SVM + class weights** | **0.931** | **0.913** | **0.86** |

Naive Bayes shows why accuracy alone misleads: 86% accuracy, but it finds only 2% of automobile stories.

## Results (test set, 1,002 stories)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| automobile | 0.79 | 0.82 | 0.81 | 33 |
| entertainment | 0.95 | 0.96 | 0.96 | 227 |
| politics | 0.96 | 0.96 | 0.96 | 115 |
| science | 0.80 | 0.75 | 0.77 | 52 |
| sports | 0.98 | 0.93 | 0.95 | 199 |
| technology | 0.93 | 0.88 | 0.91 | 156 |
| world | 0.90 | 0.97 | 0.93 | 220 |
| **macro average** | **0.90** | **0.90** | **0.90** | 1,002 |

**Reading the result:** the weakest section is science. 10 of its 52 stories go to world, and they are about Covid
vaccines, a climate deal or an Antarctica expedition: stories that fit both sections. Automobile and technology mix
for the same reason (Tesla, self-driving cars). A different model cannot settle that, so a person does.

**Choosing the 70% limit** (training split, cross-validation):

| Send to the editor below | Editor's work per 1,000 stories | Published correctly | Mistakes caught |
|---|---|---|---|
| never | 0 | 93.0% | 0% |
| 60% | 75 | 95.8% | 44% |
| **70%** | **123** | **96.9%** | **61%** |
| 80% | 196 | 98.3% | 80% |

## Key decisions

| # | I saw | I did | Result |
|---|---|---|---|
| 1 | 58% of the rows were copies of other rows | Kept one row per story **before** the split | Honest score: macro F1 **0.90**. With the copies it would have been 0.95, because 79% of the test stories were also in training |
| 2 | Copies of the same story had different categories | Majority vote, exact ties dropped | No story is taught with two different answers |
| 3 | After removing copies, two categories were small | Class weights instead of oversampling | Same score as oversampling, no copied rows, no extra library |
| 4 | Tesla stories mix automobile and technology | Tried three-word tokens | No gain (0.911 vs 0.912): 96% of them appear in only one story, so I kept one and two words |
| 5 | Many mistakes are stories that fit two sections | Calibrated the model and send stories below 70% to an editor | Published stories 93% -> **96.9%** correct |
| 6 | Nothing stopped the source from saving a story twice | `UNIQUE` text in SQLite | A repeated story is saved once and keeps the editor's decision |
| 7 | A retrained model could silently get worse | Quality gate on four measures | A model trained on only 300 stories fails 3 of the 4 |

## Production issues I hit

1. **Duplicates hid two problems at once:** leakage between train and test, and the real imbalance.
2. **Extra spaces hid more duplicates:** 63 copies differed only by spaces, so exact matching missed them.
3. **A linear SVM gives no confidence:** its raw scores are not percentages. `CalibratedClassifierCV` fixes that
   for almost no cost (macro F1 0.912 -> 0.909).
4. **One metric can fool the release check:** the weak 300-story model still passed "published stories are correct",
   because it sent 46% of all stories to the editor. The gate therefore also limits the editor's workload.

## Limitations and next steps

1. **No "not news" category.** "The weather is nice today" is published as entertainment (71%). It is recorded as an
   expected failure in the tests. Next step: train on the stories that editors mark as "Not news".
2. **Old, mostly Indian news** (collected up to January 2021). New names and topics need retraining.
3. **Few automobile and science stories** (33 and 52 in the test set), so their scores move 2-3 points per story.
4. **One label per story,** although some fit two sections. Multi-label classification would be the next design.
5. **Editor decisions are saved but not used automatically.** Retraining with `FeedStore.editor_labels()` is manual.
6. **Local only:** SQLite, no login. PostgreSQL, authentication, Docker and cloud deployment come later.

## Tech stack

Python 3.11, pandas, spaCy (`en_core_web_sm`), scikit-learn, joblib, FastAPI, Uvicorn, Pydantic, SQLite (`sqlite3`),
HTML/CSS/JavaScript, pytest, httpx.
