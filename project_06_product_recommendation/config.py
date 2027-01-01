"""Project settings: all paths and constants in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "products.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "cleaned_products.csv"

# Column names. For another product catalogue, change only these.
FILE_NUMBER_COLUMN = "Unnamed: 0"  # the number that came with the file
NAME_COLUMN = "name"
MAIN_CATEGORY_COLUMN = "main_category"
SUB_CATEGORY_COLUMN = "sub_category"

# These 3 columns are joined into one text for the model
TEXT_COLUMNS = [NAME_COLUMN, MAIN_CATEGORY_COLUMN, SUB_CATEGORY_COLUMN]

# These columns are only shown on the product card, the model never sees them
CARD_COLUMNS = ["image", "link", "ratings", "no_of_ratings", "discount_price", "actual_price"]

# One third of the picture links have an old extra part, and those pictures do not open.
# We cut it out: /images/W/ANYTHING/images/I/71We.jpg becomes /images/I/71We.jpg
IMAGE_COLUMN = "image"
OLD_IMAGE_PART = r"/images/W/[^/]+/images/"
NEW_IMAGE_PART = "/images/"

# Columns that we create
ID_COLUMN = "product_id"
CLEAN_COLUMN = "product_text"  # cleaned words of the 3 text columns

# These words are in the standard English stop word list, but in a shop they describe a product.
# Example: women's top, iPhone back cover, full sleeve shirt, home theatre system, Fire TV
SHOP_WORDS = {"top", "bottom", "full", "back", "front", "side", "system", "fire"}

# Trained models
MODELS_DIR = BASE_DIR / "models"
KEYWORD_MODEL_PATH = MODELS_DIR / "tfidf.pkl"
MEANING_MODEL_PATH = MODELS_DIR / "fasttext.kv"

# FastText settings (same as Project 5, only EPOCHS and WORKERS are different)
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 2
SKIP_GRAM = 1
EPOCHS = 20               # 5 rounds gave fridge = "ridge, bridge"; 20 rounds gave fridge = "refrigerator"
WORKERS = 8               # how many parts of the processor work at the same time
RANDOM_STATE = 42
FASTTEXT_BUCKET = 50_000  # keeps the model file small

# After training we look at the closest words of these. The last one is a typing mistake on purpose.
CHECK_WORDS = ["tshirt", "fridge", "laptop", "refrigrator"]

# FAISS index: the numbers of all products, ready for a fast search
INDEX_PATH = MODELS_DIR / "products.faiss"

# After building the index we search these texts, to see if the results make sense
CHECK_TEXTS = ["women top", "smart tv", "refrigrator"]
TOP_K = 5  # products shown when the customer does not choose a number

# Recommender
CANDIDATES = 100       # FAISS brings its best 100 products, TF-IDF brings its best 100
KEYWORD_WEIGHT = 0.25  # hybrid = 25% keyword score + 75% meaning score, the best weight in evaluate.py

# Spelling fix
SPELLING_CLOSENESS = 0.83   # 1.0 = same spelling
SPELLING_MIN_LETTERS = 5    # shorter words are not corrected
SPELLING_MIN_PRODUCTS = 5   # correct only into words that 5 or more products use, because product names have typos too

# API and web page
MAX_TOP_K = 20        # the most products a customer can ask for
TEXT_MAX_CHARS = 300  # a longer text is rejected
FRONTEND_DIR = BASE_DIR / "frontend"
