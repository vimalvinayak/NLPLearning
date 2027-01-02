# Project 05 - Help Centre Search (Semantic Search)

A customer asks a question in their own words and gets the **best help articles out of 50,000**. The search joins
**keyword search** and **meaning search**, corrects typos, and says **"No good match"** instead of guessing.

![Demo: a question, a typo, a category filter and an unrelated question](demo.gif)

## Architecture

![Architecture: web page, API, search engine, keyword and meaning search, training, tests](architecture.png)

## The project in one minute

| Item | In short |
|---|---|
| **Problem** | Customers don't use the same words as the help articles, and they make typos. Bad search = more support tickets |
| **Data** | 50,000 help articles in 15 categories (Refunds, Orders, Security...) |
| **Keyword search** | TF-IDF: finds articles with the **same words**. Best for product words like "SSO" |
| **Meaning search** | FastText, trained on our articles: finds **similar words** ("hacked" and "stolen") |
| **Hybrid search** | The average of both scores: 0.5 keyword + 0.5 meaning |
| **Spelling fix** | "refnd" -> "refund", before the search starts |
| **Result** | Precision@5 **0.84**: about 4 of the 5 articles shown are from the right category |
| **App** | FastAPI + one web page, with a category filter and 3 to 20 results |
| **Tests** | 52 pytest tests: 51 pass, 1 is a documented known mistake |

## How it works

```
BUILD (python main.py)
  knowledge_base.csv
    -> process_dataset.py   find template sentences, keep only the words that tell the topic
    -> train.py             TF-IDF + FastText -> models/

SEARCH (uvicorn)
  question -> app.py -> SearchEngine.ask()
    1. tokenize()           small letters, no stop words, numbers stay ("2FA")
    2. fix_spelling()       "refnd" -> "refund"
    3. known words?         none of them in our articles -> "No good match"
    4. hybrid_scores()      0.5 x keyword + 0.5 x meaning, one score per article
    5. keep_category()      only if the customer chose a category
    6. best 5 -> JSON
```

## Key decisions

| I saw | I did | Result |
|---|---|---|
| 35 sentences like "Make sure your app or browser is updated to the latest version." appear in more than 2% of the articles, on many topics | Left them out of the search words. The customer still reads the full article | Meaning search improved from 0.53 to 0.61 on plain questions |
| Keyword search is perfect on "SSO" but fails on typos. Meaning search is the opposite | Joined both scores (hybrid) | 0.68 and 0.71 alone -> **0.76** together |
| The average hid a problem: hybrid got only 0.40 on typos | Corrected the spelling before the search | Typos 0.40 -> 1.00, all questions **0.84** |
| "best pizza in town" got a score of 0.65 from meaning search | If our articles use none of the words, don't search | "No good match" instead of a wrong article |

**Precision@5 on 37 questions, after the spelling fix:**

| Questions | Keyword | Meaning | Hybrid |
|---|---|---|---|
| 24 plain ("my money has not come back") | 0.71 | 0.62 | **0.75** |
| 8 exact ("SSO") | 1.00 | 0.85 | **1.00** |
| 5 typos ("refnd status") | 1.00 | 0.96 | **1.00** |
| **All** | 0.81 | 0.72 | **0.84** |

The spelling rule was chosen with these same questions, so expect slightly lower numbers in real use.

## Run it

Setup (one `.venv` for all projects) is in the [main README](../README.md). The articles are not in the repository. Any
help-centre export works: save it as `data/raw/knowledge_base.csv` with the columns `document_id`, `category`, `title` and
`content` (other names: change them in `config.py`). The evaluation questions expect the category names listed in
`src/models/evaluate.py`.

```powershell
python main.py                      # clean the articles, train both models (1 to 2 minutes)
python -m src.models.evaluate       # Precision@5 of the three searches
uvicorn src.api.app:app             # web page: http://127.0.0.1:8000   API docs: /docs
python -m pytest                    # 51 passed, 1 xfailed   (fast ones only: -m unit)
```

| Request to `POST /search` | Answer |
|---|---|
| `{"question": "refnd status"}` | 200, `searched_for: "refund status"`, 5 articles |
| `{"question": "refund status", "category": "Orders", "top_k": 3}` | 200, 3 articles, only from Orders |
| `{"question": "best pizza in town"}` | 200, `found: false` |
| `{"question": "refund", "top_k": 21}` | 422 from Pydantic: a fixed rule |
| `{"question": "refund", "category": "Cars"}` | 422 from our code: only our data knows the categories |

## Where to look in the code

| File | What it does |
|---|---|
| `config.py` | All settings: weights, spelling rule, limits |
| `src/data/process_dataset.py` | Finds the template sentences, saves the clean words |
| `src/features/spelling.py` | `fix_word()`: typo -> closest known word |
| `src/models/search_engine.py` | `ask()` and `hybrid_scores()`. The heart of the project |
| `src/models/evaluate.py` | The 37 questions with their right categories, and Precision@5 |
| `src/api/app.py`, `frontend/` | API and web page |
| `tests/` | Unit, model (with a quality gate) and API tests |

## Limitations and next steps

1. **Words that our articles never use can't be found.** "How long until I get reimbursed" gives no match, because the
   articles say "refund". A ready-made sentence model (Sentence-BERT) would help. This is the known mistake in the tests.
2. **One known word is enough to search.** "Flight tickets to Dubai" still gets articles about support tickets.
3. **The spelling fix can be wrong:** "sending" becomes "ending". The page shows "Searched for: ...", so the customer can see it.
4. **The top results can look alike,** because many articles have almost the same text. Next step: show each topic once.
5. **Every question is compared with every article.** Fine for 50,000; for millions, use FAISS or pgvector.
6. **It finds articles, it does not write answers.** This is the search half of RAG; an LLM would be the other half.

**Tech:** Python 3.11, pandas, scikit-learn, gensim, FastAPI, Pydantic, HTML/CSS/JavaScript, pytest.
