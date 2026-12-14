# NLP Learning - 14 Projects

Hands-on Natural Language Processing projects, from text cleaning and TF-IDF to Transformers.
Each project is built end to end with the same reusable structure: data pipeline, model, evaluation,
FastAPI service, web page and automated tests.

## Projects

| # | Project | Topic | Status |
|---|---|---|---|
| 01 | [Customer Feedback Sentiment Analysis](project_01_customer_feedback/) | spaCy, VADER, TF-IDF, Logistic Regression, FastAPI | Done |
| 02 | Email Spam Detection | Text classification | Planned |
| 03 | News Classification | Text classification | Planned |
| 04 | Document Similarity Engine | Word embeddings, cosine similarity | Planned |
| 05 | Semantic Search | Word embeddings | Planned |
| 06 | Product Recommendation Similarity | Word embeddings | Planned |
| 07 | Sentiment Classification | RNN / LSTM | Planned |
| 08 | Next Word Prediction | LSTM / GRU | Planned |
| 09 | Language Translation | Transformers | Planned |
| 10 | Text Summarization | Transformers | Planned |
| 11 | Named Entity Recognition | Fine-tuning for NER | Planned |
| 12 | Resume Screening | Entity extraction | Planned |
| 13 | Question Answering | Transformers | Planned |
| 14 | Fake News Detection | Transformers | Planned |

## Common structure

Every project follows the same layout, so each one is easy to read and extend:

```
project_xx_name/
├── config.py        # all paths and settings
├── main.py          # entry point
├── src/
│   ├── data/        # load, label, clean, split
│   ├── features/    # vectorizers
│   ├── models/      # train, evaluate, predict
│   ├── api/         # FastAPI app
│   └── utils/       # logging
├── frontend/        # web page
└── tests/           # pytest
```

## Setup

One virtual environment and one `requirements.txt` (pinned versions) are shared by all projects:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Datasets are not included in this repository. Each project's README explains where to download its data.
