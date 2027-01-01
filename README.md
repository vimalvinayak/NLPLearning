# NLP Learning - 14 Projects

Hands-on Natural Language Processing projects, from text cleaning and TF-IDF to Transformers.
Each project is built end to end with the same reusable structure: data pipeline, model, evaluation,
FastAPI service, web page and automated tests. Every finished project has its own README with a demo GIF.

## Projects

| # | Project | Tech | Key result | Status |
|---|---|---|---|---|
| 01 | [Customer Feedback Sentiment Analysis](project_01_customer_feedback/) | spaCy, VADER, TF-IDF, Logistic Regression, FastAPI | Accuracy 0.84 on 210 unseen reviews · 19 tests | Done |
| 02 | [Email Spam Detection](project_02_email_spam/) | spaCy, TF-IDF, Logistic Regression, FastAPI, SQLite | Spam recall 0.99, precision 0.93 on 922 emails · 67 tests | Done |
| 03 | [News Classification](project_03_news_classification/) | spaCy, TF-IDF, Linear SVM, FastAPI, SQLite | Macro F1 0.90 over 7 categories, 97% of auto-published stories correct · 47 tests | Done |
| 04 | [Legal Clause Search (Document Similarity)](project_04_document_similarity/) | Word2Vec, FastText, cosine similarity, FastAPI | Precision@5 0.86 on 20,894 clauses, handles typos, says "no good match" · 35 tests | Done |
| 05 | [Help Centre Search (Semantic Search)](project_05_semantic_search/) | TF-IDF + FastText hybrid search, spelling fix, FastAPI | Precision@5 0.84 on 50,000 articles, typos 0.40 -> 1.00 after the spelling fix · 52 tests | Done |
| 06 | [Product Finder (Product Recommendation Similarity)](project_06_product_recommendation/) | TF-IDF + FastText hybrid search, FAISS, spelling fix, FastAPI | Precision@5 0.87 on 46 typed searches and 0.81 on 160 clicks, over 65,000 products · 57 tests | Done |
| 07 | Sentiment Classification | RNN / LSTM | | Planned |
| 08 | Next Word Prediction | LSTM / GRU | | Planned |
| 09 | Language Translation | Transformers | | Planned |
| 10 | Text Summarization | Transformers | | Planned |
| 11 | Named Entity Recognition | Fine-tuning for NER | | Planned |
| 12 | Resume Screening | Entity extraction | | Planned |
| 13 | Question Answering | Transformers | | Planned |
| 14 | Fake News Detection | Transformers | | Planned |

## What every project includes

- **A clean data pipeline:** duplicates removed before the split, and the vectorizer fitted on training data only
  (one scikit-learn `Pipeline`, saved as one file), so test scores are honest.
- **Evaluation by the business metric,** not only accuracy (complaints caught, real mail never blocked).
- **A FastAPI service** with Pydantic input validation, plus a web page to try it.
- **A database where the product needs one** (SQLite from Project 02).
- **Automated tests** with pytest: unit, model and API layers, plus a quality gate from Project 02.
- **A README** with the key decisions, the production issues I hit, the limitations and a demo GIF.

## Common structure

Every project follows the same layout, so each one is easy to read and extend:

```
project_xx_name/
├── config.py        # all paths and settings
├── main.py          # one command: data -> model -> report
├── src/
│   ├── data/        # load, label, clean, split
│   ├── features/    # vectorizers
│   ├── models/      # train, evaluate, predict
│   ├── storage/     # database layer (when the product needs one)
│   ├── api/         # FastAPI app
│   └── utils/       # logging
├── frontend/        # web page
├── tests/           # pytest: unit / model / api
├── README.md
└── demo.gif
```

## Setup

One virtual environment and one `requirements.txt` (pinned versions) are shared by all projects:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Then, inside a project folder:

```powershell
uvicorn src.api.app:app --reload   # start the API + web page at http://127.0.0.1:8000
python -m pytest                   # run the tests
```

Datasets are not included in this repository. Each project's README explains where to download its data.
