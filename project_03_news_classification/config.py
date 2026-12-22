"""Project settings: all paths and constants in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
RAW_FILE_PATTERN = "inshort_news_data-*.csv"

HEADLINE_COLUMN = "news_headline"
ARTICLE_COLUMN = "news_article"
LABEL_COLUMN = "news_category"

SPACY_MODEL = "en_core_web_sm"
TEXT_COLUMN = "text"          # headline + article
CLEAN_COLUMN = "clean_text"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_news.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TFIDF_MAX_FEATURES = 10000
NGRAM_RANGE = (1, 2)
SVM_C = 1.0
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "news_pipeline.pkl"
REVIEW_THRESHOLD = 0.70  # below this confidence, an editor decides

CATEGORIES = ["automobile", "entertainment", "politics", "science", "sports", "technology", "world"]
REJECTED_FEED = "rejected"  # the editor says: this is not news
DB_PATH = BASE_DIR / "data" / "news.db"

FRONTEND_DIR = BASE_DIR / "frontend"
ARTICLE_MAX_CHARS = 5000  # reject huge payloads (protects the server)