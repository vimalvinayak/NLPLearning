"""Project settings: all paths and constants in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "enron_spam_emails.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
RANDOM_STATE = 42

SPACY_MODEL = "en_core_web_sm"
CLEAN_COLUMN = "clean_email"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_emails.csv"

VECTORIZER_MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)
LOGREG_MAX_ITER = 1000
TEST_SIZE = 0.2
MODEL_PATH = MODELS_DIR / "spam_pipeline.pkl"

LABELS = ["spam", "ham"]  # spam first: the class we care about sits top-left

# Words that reveal WHERE an email came from (Enron offices, HTML code), not whether it is spam
SHORTCUT_WORDS = [
    "enron", "ect", "hou", "hpl", "daren", "farmer", "ena", "corp", "sitara", "mmbtu", "cc", "pm", "com",
    "font", "td", "nbsp", "href", "src", "width", "height", "br", "tr", "div", "html", "body", "img", "align",
    "http", "www",
]

# Decision band on the spam probability: below REVIEW -> inbox, in between -> human review, from QUARANTINE -> quarantine
REVIEW_THRESHOLD = 0.5
QUARANTINE_THRESHOLD = 0.75

EMAIL_MAX_CHARS = 20000  # reject huge payloads (protects the server)

# Rule guard: credential requests are never delivered unchecked (phrases, not single words -> fewer false flags)
CREDENTIAL_PHRASES = [
    "otp", "one time password", "password", "passcode", "pin number", "upi pin", "atm pin", "cvv",
    "card number", "card detail", "bank detail", "bank account detail", "account number",
    "login detail", "login credential",
]

DB_PATH = BASE_DIR / "data" / "emails.db"
FRONTEND_DIR = BASE_DIR / "frontend"