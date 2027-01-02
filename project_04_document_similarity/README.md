# Project 04 - Legal Clause Search (Document Similarity)

Ask a question in your own words and get the **5 closest contract clauses, found by meaning**, not by exact words.
If the question has nothing to do with the documents, it says **"No good match"** instead of guessing.

![Demo: a question, a typo and an unrelated question](demo.gif)

## Architecture

![Architecture: web page, API, search engine, word vectors, training, tests](architecture.png)

## The project in one minute

| Item | In short |
|---|---|
| **Problem** | A lawyer searches thousands of clauses. Ctrl+F misses clauses that use other words ("earn" vs "base salary") and gives too many unranked hits |
| **Data** | 21,187 clauses of 42 types -> **20,894** after cleaning |
| **Idea** | Every word becomes 100 numbers. A clause = the average of its words. Close numbers = close meaning |
| **Models** | Word2Vec and FastText, trained on our own clauses. **FastText chosen, because it handles typos** |
| **Search** | Cosine similarity between the question and every clause -> top 5 |
| **"No good match" rule** | At least **70%** of the question's words must be known in our clauses |
| **Result** | Precision@5 **0.86**: about 4 of the 5 clauses shown have the right type |
| **App** | FastAPI (`POST /search`) + one web page |
| **Tests** | 35 pytest tests: 34 pass, 1 is a documented known mistake |

## How it works

```
BUILD (python main.py)
  legal_docs.csv
    -> process_dataset.py   drop empty, repeated and very short clauses, then tokenize
    -> train.py             Word2Vec + FastText learn the word vectors -> models/*.kv
    -> evaluate.py          Precision@5 + good / typo / unrelated questions, side by side

SEARCH (uvicorn)
  question -> app.py -> SearchEngine.ask()
    1. tokenize()           same cleaning as in training
    2. is_known()           fewer than 70% known words -> "No good match"
    3. words_to_vector()    average of the word vectors
    4. cosine_similarity()  one score per clause -> 5 best -> JSON
```

## Key decisions

| I saw | I did | Result |
|---|---|---|
| Word2Vec learns from the words next to each other | Kept the word order and the repeated words (no `sorted(set())`) | Correct neighbours, useful vectors |
| Both models had the same Precision@5 (0.86) | Compared typos too | FastText answered 3 of 3, Word2Vec 0 of 3 -> **FastText** |
| "best pizza in town" scored about 0.70, close to real questions | Tested a minimum score: it rejected only 7 of 20 unrelated questions | A score limit is not enough |
| Unrelated questions use words our clauses rarely use | Checked the **words**, not the score | 19 of 20 rejected, and the good questions did not suffer |
| The default FastText file is huge | Fewer slots for word pieces (`bucket=50_000`) | 24 MB, same quality |

**Final check on 84 questions:** 32 of 35 good questions answered, 14 of 14 typos answered, 31 of 35 unrelated
questions rejected. The limits were chosen with these questions, so expect slightly lower numbers in real use.

## Data cleaning

| Step | Clauses left |
|---|---|
| Raw file | 21,187 |
| Empty text removed | 21,144 |
| Repeated clauses removed | 21,073 |
| Headings under 5 words removed | **20,894** |

There is no train/test split, because nothing is predicted: the model only learns word meanings. The clause type is not
used for training. It is the answer key for Precision@5.

## Run it

Setup (one `.venv` for all projects) is in the [main README](../README.md). The dataset and the trained models are not in
the repository, so build them once:

1. Download [`legal_docs.csv`](https://github.com/mohammedar95/NLP_legal_contracs_text_classification/blob/main/Data/legal_docs.csv)
   (clauses collected from lawinsider.com, MIT-licensed repository) into `data/raw/`.
2. In this folder:

```powershell
python main.py                      # clean, train both models, compare them
uvicorn src.api.app:app --reload    # web page: http://127.0.0.1:8000   API docs: /docs
python -m pytest                    # 34 passed, 1 xfailed
```

| Request | Answer |
|---|---|
| `POST /search` with `{"question": "salaryy"}` | 200, `found: true`, 5 clauses with score, type and text |
| `{"question": "best pizza in town"}` | 200, `found: false`, `unknown_words: ["pizza"]` |
| `{"question": ""}` | 422, the request itself is wrong |

## Where to look in the code

| File | What it does |
|---|---|
| `config.py` | All settings: vector size, top 5, the 70% rule |
| `src/data/preprocess.py` | `tokenize()`: text -> clean words |
| `src/features/embeddings.py` | `words_to_vector()`: words -> one vector |
| `src/models/train.py`, `evaluate.py` | Train and compare the two models |
| `src/models/search_engine.py` | `ask()` = check the words, then search. The heart of the project |
| `src/api/app.py`, `frontend/` | API and web page |
| `tests/` | Unit, model (with a quality gate) and API tests; questions in `tests/data/questions.json` |

## Limitations and next steps

1. **Good questions with unusual words are rejected.** "When can we walk away from the deal?" fails, because contracts
   say "terminate". This is the known mistake in the tests.
2. **Some unrelated questions pass.** "Why is the sky blue" gets an answer, because contracts mention "blue sky" laws.
3. **One fixed vector per word, and word order is lost in the average.** The stop list also removes "not", "may" and
   "must", which matter in law. A sentence model (Sentence-BERT) would help with both.
4. **Every question is compared with every clause.** Fine for 21,000; for millions, use FAISS or pgvector.
5. **It finds clauses, it does not write answers.** This is the retrieval half of RAG; an LLM would be the other half.

**Tech:** Python 3.11, pandas, gensim, scikit-learn, FastAPI, Pydantic, HTML/CSS/JavaScript, pytest.
