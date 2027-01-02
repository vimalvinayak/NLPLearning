# Project 02 - Email Spam Detection

Classifies an incoming email and puts it on one of three shelves: **Inbox**, **Review** (a human decides) or
**Quarantine**. Users can release or report emails, and every correction is saved as a labelled example for the
next retrain. End to end: data cleaning, a TF-IDF + Logistic Regression model, a rule guard for credential requests,
a FastAPI service with a SQLite database, a web app and 67 automated tests, all running locally.

![Demo: classify spam, phishing and work emails, review, report spam, overview, dark mode](demo.gif)

## Architecture

![Architecture: web page, API, SQLite database, predictor, saved model, training, tests](architecture.png)

## Summary

| Item | Value |
|---|---|
| Data | 5,171 real Enron emails (Kaggle) -> **4,608** after removing duplicates and empty texts (3,155 ham / 1,453 spam) |
| Text cleaning | spaCy: lowercase, remove links / numbers / symbols, lemmas, stop words removed (negations kept) |
| Model | scikit-learn `Pipeline`: TF-IDF (5,000 words and word pairs, dataset-shortcut words removed) + Logistic Regression (`class_weight="balanced"`) |
| Test result (922 emails) | Accuracy **0.97**, spam recall **0.99** (289 of 291 caught), spam precision **0.93** |
| Decision band | below 0.50 -> Inbox, 0.50-0.75 -> Review, from 0.75 -> Quarantine: only **4 of 631** real test emails are auto-quarantined (19 go to review) |
| Rule guard | Emails asking for an OTP, password, card or bank details never land in the inbox unchecked |
| Serving | FastAPI (9 endpoints) + SQLite (`data/emails.db`) + HTML/CSS/JS web app on the same server |
| Tests | **67 pytest tests** (unit, model, API) + a quality gate, all passing in about 5 seconds |

## What you see in the web app

| Tab | What it does |
|---|---|
| **Classifier** | Paste an email (or click a Spam / Ham / Phishing sample) and press **Classify** (or Ctrl+Enter). Shows the verdict, the spam probability bar, the rule-guard reason and the words that pushed it towards spam |
| **Inbox / Review / Quarantine** | The emails on each shelf, newest first, with a count on every tab. **Release** = "not spam" (moves to Inbox), **Report spam** = "this is spam" (moves to Quarantine) |
| **Overview** | Emails per shelf, the number of human corrections, and how decisions are made |
| Light / dark button | Switches the theme; the choice is remembered |

Every classified email is saved, so the shelves survive a server restart.

## How it works

```
BUILD (offline: python main.py)
  data/raw/enron_spam_emails.csv
    -> process_dataset() : drop duplicates, clean text with spaCy, drop empty / identical-after-cleaning emails
    -> data/processed/cleaned_emails.csv
    -> train_model()     : stratified 80/20 split, fit TF-IDF + LogReg on the train split only
    -> models/spam_pipeline.pkl
    -> evaluate_model()  : report, confusion matrix, where test emails land, top spam / ham words

SERVE (online: uvicorn)
  Browser (frontend/) --fetch--> FastAPI (src/api/app.py)
    POST /emails -> SpamPredictor.predict()
                      clean_text() -> spam probability -> decision band -> rule guard -> "why spam" words
                 -> EmailStore.add()  -> SQLite data/emails.db  (shelf = model decision)
    POST /emails/{id}/release | report-spam -> EmailStore -> new shelf + human label (training data for retrain)
```

Training and serving use the same `clean_text`, so the model sees the same words in production as in training.

## Project structure

```
project_02_email_spam/
├── config.py                  # all paths, settings and business rules (thresholds, shortcut words, credential phrases)
├── main.py                    # one command rebuilds everything: process -> train -> evaluate
├── pytest.ini                 # test settings: markers unit / model / api
├── demo.gif                   # the web app in action (shown above)
├── architecture.png           # the architecture picture (shown above)
├── data/
│   ├── raw/                   # original CSV (not committed)
│   ├── processed/             # cleaned_emails.csv (generated, not committed)
│   └── emails.db              # SQLite database, created on first server start (not committed)
├── models/
│   └── spam_pipeline.pkl      # trained Pipeline (vectorizer + model in one file, 229 KB)
├── frontend/
│   ├── index.html             # page structure: header, 5 tabs, classifier card, shelves, overview
│   ├── style.css              # look: colors as CSS variables, light / dark theme
│   └── app.js                 # behaviour: calls the API, renders results (text only, XSS-safe)
├── src/
│   ├── data/
│   │   ├── load_data.py       # read a CSV, clear error if the file is missing
│   │   ├── preprocess.py      # clean_text (one email) / clean_batch (many) with spaCy
│   │   ├── process_dataset.py # raw -> cleaned_emails.csv, logs the row count after every step
│   │   └── split.py           # stratified train/test split, shared by train + evaluate
│   ├── features/
│   │   └── vectorizer.py      # unfitted TF-IDF vectorizer that ignores dataset-shortcut words
│   ├── models/
│   │   ├── build_model.py     # Logistic Regression (balanced)
│   │   ├── train.py           # build + fit the Pipeline, save the .pkl
│   │   ├── evaluate.py        # report, confusion matrix, shelf view, top words
│   │   └── predict.py         # decision band, rule guard, SpamPredictor (loads the model once)
│   ├── storage/
│   │   └── email_store.py     # EmailStore: SQLite table + add / get / list / release / report / feedback / counts
│   ├── api/
│   │   └── app.py             # FastAPI app: web page + 9 endpoints, Pydantic request/response models
│   └── utils/
│       └── logger.py          # timestamped logging
└── tests/
    ├── conftest.py            # fixtures: real model (loaded once), temp database per test, API client
    ├── data/emails.json       # hand-written test emails with the expected shelf
    ├── unit/                  # cleaning, decision band edges, rule guard, SQLite store (26 tests)
    ├── model/                 # expected shelves, real mail never quarantined, quality gate (26 tests)
    └── api/                   # every endpoint, 404 / 422 cases, HTML stored as plain text (15 tests)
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

### 2. Start the web app (from `project_02_email_spam`)

The trained model is included, so the app runs without downloading any data.

```powershell
uvicorn src.api.app:app --reload
```

| Open | Address |
|---|---|
| Web app | http://127.0.0.1:8000/ |
| API docs (Swagger) | http://127.0.0.1:8000/docs |

### 3. Rebuild the model (optional)

Download the Kaggle **"Spam Mails Dataset"** (venky73, Enron emails):
https://www.kaggle.com/datasets/venky73/spam-mails-dataset - unzip it and save the CSV as
`data/raw/enron_spam_emails.csv`. Then:

```powershell
python main.py    # about 1-2 minutes: process -> train -> evaluate
```

### 4. Tests

```powershell
python -m pytest            # 67 passed
python -m pytest -m unit    # only the fast unit layer (26 tests)
```

API call from PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType "application/json" -Body '{"text": "Congratulations! You have won a free iPhone. Click here to claim your prize now."}'
# label: spam, spam_probability: 0.87, action: quarantine, spam_words: free, click, claim, prize, win
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web app |
| GET | `/health` | `{"status": "ok", "model": "spam_pipeline.pkl"}` |
| POST | `/predict` | Classify only, nothing saved. Body `{"text": "..."}` (1-20,000 characters) |
| POST | `/emails` | Classify **and save** on its shelf (201). Returns the stored record + "why spam" words |
| GET | `/emails?status=review` | All emails on one shelf (inbox / review / quarantine), newest first |
| GET | `/emails/{id}` | One stored email (404 if it does not exist) |
| POST | `/emails/{id}/release` | User says "not spam": move to Inbox, human label = ham |
| POST | `/emails/{id}/report-spam` | User says "spam": move to Quarantine, human label = spam |
| GET | `/stats` | Emails per shelf + number of human corrections |

Each result has `label` (spam / ham / unknown), `spam_probability`, `action` (the model's shelf, never changes),
`reason` (why a rule changed the decision) and `spam_words`. Stored records add `id`, `text`, `status` (the shelf
now) and `user_label`. Empty, missing or too-long text returns HTTP 422 (Pydantic validation).

## Data pipeline

| Step | Emails | Note |
|---|---|---|
| Raw file | 5,171 | ham 3,672 / spam 1,499, no missing text |
| Drop duplicate texts | 4,993 | 178 duplicates removed |
| Drop emails empty after cleaning | 4,989 | only links / numbers / symbols |
| Drop emails identical after cleaning | 4,608 | 381 more: they would otherwise sit in both train and test (leakage) |

Final labels: ham 3,155 / spam 1,453. Split (stratified, `random_state=42`): 3,686 train / 922 test
(631 ham / 291 spam). Vocabulary: 5,000 words and word pairs. Train accuracy 0.982 vs test 0.97: no overfitting.

## Results (test set, 922 emails)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ham | 1.00 | 0.96 | 0.98 | 631 |
| spam | 0.93 | 0.99 | 0.96 | 291 |
| **accuracy** | | | **0.97** | 922 |

Confusion matrix (model view, cut at 0.5; rows = actual, columns = predicted):

| | pred spam | pred ham |
|---|---|---|
| actual spam | **289** | 2 |
| actual ham | 23 | **608** |

Where the test emails really land (business view, with the decision band):

| | Inbox | Review | Quarantine |
|---|---|---|---|
| actual spam | 2 | 52 | **237** |
| actual ham | **608** | 19 | 4 |

**Reading the result:** the model flags 23 real emails, but the decision band sends 19 of them to a human, so only
4 of 631 real emails are quarantined without a check.

## Key decisions

| # | I saw | I did | Result |
|---|---|---|---|
| 1 | A small sample file had about 320 emails, nearly balanced, not realistic | Trained on 5,171 real Enron emails | Realistic 68 / 32 ham / spam mix |
| 2 | The model's top words were Enron office codes (ham) and HTML code (spam): "enron" is in 40% of ham and 0% of spam. It judged **where** an email came from, not what it said | Removed these shortcut words with a stop list (`SHORTCUT_WORDS`) | Top spam words became real spam words (money, cheap, remove, online) |
| 3 | Bag-of-words + Naive Bayes blocked 38 real emails | Compared 5 options; picked TF-IDF + Logistic Regression (balanced) + stop list, no oversampling | Real emails wrongly flagged **38 -> 23**, accuracy 0.954 -> 0.97 |
| 4 | Every flagged email would be quarantined, even uncertain ones | Decision band: 0.5-0.75 goes to human review | Real emails auto-quarantined **23 -> 4** |
| 5 | "I need your number, also need OTP" scored 0.36 (inbox): "otp" appears **0 times** in the training data | Rule guard for credential phrases (OTP, password, card / bank details): it can only move an email from Inbox to Review, with a reason | Credential requests always get a human check |
| 6 | A CSV file of results cannot track what happens to each email | SQLite with a status per email + Release / Report spam | Every correction is a new training label |
| 7 | A retrained model could silently get worse | 67 tests + a quality gate: spam recall >= 0.95, real mail auto-quarantined <= 2% | A worse model fails the test run |

Two more choices: the TF-IDF vectorizer is fitted inside the `Pipeline` on the training split only (never on all data)
and saved with the model as one file. I also tried oversampling but did not use it (recall was already 0.99; the weak
spot was false alarms).

## Production issues I hit

1. **Shortcut learning:** high accuracy, but for the wrong reason (Enron office words and HTML code). Found by
   printing the model's top words, fixed with the stop list.
2. **Domain shift:** on 10 everyday emails written outside the dataset (team updates, invoices, birthday wishes),
   the model flags 3 as spam. The decision band sends them to review instead of quarantine (0 of 10 quarantined).
3. **Out-of-vocabulary / concept drift:** new scam words ("otp") never appear in 2000s Enron emails, so the model
   cannot learn them. A rule covers the gap until retraining.
4. **Short emails carry little evidence:** a short compliment ("you are really appreciate for you good work, keep it
   up") is only 3 words after cleaning and scores 0.55, so it goes to review, the right place for an uncertain email.
5. **Stale metric:** after adding the decision band, the evaluation still reported "23 wrongly quarantined"; it now
   also prints where emails really land (4 quarantined, 19 to review).

## Limitations and next steps

1. **Old, single-company data.** The emails are from a 2000s natural-gas company; modern phishing looks different.
   Next step: retrain with the saved user corrections plus modern data, and replace the model only if the quality
   gate passes.
2. **Leftover dataset fingerprint.** "paliourg" (a dataset author's username) is still a top spam word.
3. **Keyword rule guard** can be bypassed by spelling tricks ("0TP"); it is a safety net, not a full phishing detector.
4. **Feedback is saved but not used automatically.** Retraining with `EmailStore.feedback()` is a manual next step.
5. **Local only:** SQLite, no login, English only. PostgreSQL, authentication, Docker and cloud deployment come later.

## Tech stack

Python 3.11, pandas, spaCy (`en_core_web_sm`), scikit-learn, joblib, FastAPI, Uvicorn, Pydantic, SQLite (`sqlite3`),
HTML/CSS/JavaScript, pytest, httpx.
