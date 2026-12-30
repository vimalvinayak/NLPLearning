"""Train both searches on the cleaned articles and save them."""
import joblib
import pandas as pd
from gensim.models import FastText

import config
from src.features.vectorizer import build_vectorizer
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Reads the clean words of every article (one text per article).
def load_clean_texts() -> pd.Series:
    articles = pd.read_csv(config.PROCESSED_DATA_PATH, usecols=[config.CLEAN_COLUMN])
    return articles[config.CLEAN_COLUMN]


# Keyword search: TF-IDF learns how rare each word is. A rare word counts more.
def train_keyword_model(texts: pd.Series) -> None:
    # build_vectorizer() is in vectorizer.py | in: nothing | out: empty TF-IDF vectorizer
    vectorizer = build_vectorizer()
    vectorizer.fit(texts)
    joblib.dump(vectorizer, config.KEYWORD_MODEL_PATH)
    logger.info("Keyword model: %d words", len(vectorizer.vocabulary_))


# Meaning search: FastText learns 100 numbers for each word, from the words around it.
def train_meaning_model(texts: pd.Series) -> None:
    model = FastText(
        texts.str.split().tolist(),
        vector_size=config.VECTOR_SIZE,
        window=config.WINDOW,
        min_count=config.MIN_COUNT,
        sg=config.SKIP_GRAM,
        epochs=config.EPOCHS,
        workers=config.WORKERS,
        seed=config.RANDOM_STATE,
        bucket=config.FASTTEXT_BUCKET,
    )
    model.wv.save(str(config.MEANING_MODEL_PATH))  # only the word vectors: all that search needs
    logger.info("Meaning model: %d words, %d numbers each", len(model.wv), config.VECTOR_SIZE)


# Trains and saves both models.
def train_models() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    texts = load_clean_texts()
    train_keyword_model(texts)
    train_meaning_model(texts)