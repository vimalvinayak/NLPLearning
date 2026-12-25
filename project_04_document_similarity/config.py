"""Project settings: all paths and constants in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "legal_docs.csv"

TEXT_COLUMN = "clause_text"
LABEL_COLUMN = "clause_type"

MIN_WORDS = 5              # shorter rows are headings like "SECTION 7.1."
CLEAN_COLUMN = "tokens"    # cleaned words, saved as one space-separated string
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_clauses.csv"

# Word vectors (same settings for Word2Vec and FastText, so the comparison is fair)
VECTOR_SIZE = 100   # numbers per word
WINDOW = 5          # words looked at on EACH side of the middle word
MIN_COUNT = 2       # ignore words seen only once (typos, names)
SKIP_GRAM = 1       # 1 = skip-gram (better for rare words), 0 = CBOW
EPOCHS = 10         # passes over all clauses
WORKERS = 4         # CPU cores used for training
RANDOM_STATE = 42
FASTTEXT_BUCKET = 50_000  # room for word pieces (the default 2 million makes a huge file)
MODELS_DIR = BASE_DIR / "models"

# Search
SEARCH_MODEL = "fasttext"  # same Precision@5 as Word2Vec, but it also handles typos
TOP_K = 5                  # clauses shown for one question
EVAL_SAMPLE = 500          # clauses used as test questions for Precision@5

# "No good match" rule: is the question about our documents?
MIN_KNOWN_COUNT = 10       # a word is "known" when our clauses use it at least 10 times
MIN_KNOWN_SHARE = 0.7      # at least 70% of the question's words must be known
SPELLING_CLOSENESS = 0.85  # 1.0 = same spelling; 0.85 lets small typos pass

# API and web page
FRONTEND_DIR = BASE_DIR / "frontend"
QUESTION_MAX_CHARS = 3000  # room for a whole pasted clause (our longest one has 2,519 characters)