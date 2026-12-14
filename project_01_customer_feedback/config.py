from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "amazon_product_reviews.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODELS_DIR = BASE_DIR / "models"

TEXT_COLUMN = "reviews.text"

RANDOM_STATE = 42

# Labels
LABEL_COLUMN = "sentiment"
VADER_POS_THRESHOLD = 0.05    # compound >= 0.05  -> positive
VADER_NEG_THRESHOLD = -0.05   # compound <= -0.05 -> negative

# Text cleaning
SPACY_MODEL = "en_core_web_sm"
CLEAN_COLUMN = "clean_review"

RATING_COLUMN = "reviews.rating"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_reviews.csv"

# TF-IDF features
TFIDF_MAX_FEATURES = 10000      # keep the 10,000 most frequent words/phrases
TFIDF_NGRAM_RANGE = (1, 2)      # single words + two-word phrases ("not good")

# Training
TEST_SIZE = 0.2
MODEL_PATH = MODELS_DIR / "sentiment_pipeline.pkl"

LABELS = ["negative", "neutral", "positive"]

FRONTEND_DIR = BASE_DIR / "frontend"