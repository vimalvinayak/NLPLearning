"""Project settings: all paths and constants in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "knowledge_base.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_articles.csv"

# Column names. For another document collection, change only these.
ID_COLUMN = "document_id"
CATEGORY_COLUMN = "category"
TITLE_COLUMN = "title"
CONTENT_COLUMN = "content"
CLEAN_COLUMN = "tokens"  # cleaned words of title + content, saved as one text

# A sentence used in more than 2% of the articles is a template: it says nothing about the topic
COMMON_SENTENCE_SHARE = 0.02
COMMON_SENTENCE_MIN = 10  # for small collections: never remove a sentence used in 10 articles or fewer

# Trained models
MODELS_DIR = BASE_DIR / "models"
KEYWORD_MODEL_PATH = MODELS_DIR / "tfidf.pkl"
MEANING_MODEL_PATH = MODELS_DIR / "fasttext.kv"

# FastText settings (same meaning as in Project 4)
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 2
SKIP_GRAM = 1
EPOCHS = 5                # fewer than in Project 4, because we have more text
WORKERS = 4
RANDOM_STATE = 42
FASTTEXT_BUCKET = 50_000  # keeps the model file small

# Search
TOP_K = 5             # results shown when the user does not choose a number
MAX_TOP_K = 20        # the most results a user can ask for
KEYWORD_WEIGHT = 0.5  # hybrid search: half of the score from keyword, half from meaning

# Spelling fix
SPELLING_CLOSENESS = 0.83  # 1.0 = same spelling; 0.83 still corrects two swapped letters: "cancle", "cancel"
SPELLING_MIN_LETTERS = 5   # shorter words are not corrected: "cash" must not become "crash"

# API and web page
FRONTEND_DIR = BASE_DIR / "frontend"
QUESTION_MAX_CHARS = 300