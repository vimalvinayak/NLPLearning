"""Train word vectors on the cleaned clauses and save them."""
from functools import partial

import pandas as pd
from gensim.models import FastText, Word2Vec
from gensim.models.keyedvectors import KeyedVectors

import config
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_TYPES = {
    "word2vec": Word2Vec,
    "fasttext": partial(FastText, bucket=config.FASTTEXT_BUCKET),  # FastText with one setting already filled in
}


def load_sentences() -> list[list[str]]:
    """Each cleaned clause becomes one list of words, in its original order."""
    clauses = pd.read_csv(config.PROCESSED_DATA_PATH)
    return clauses[config.CLEAN_COLUMN].str.split().tolist()


def train_model(model_type: str) -> KeyedVectors:
    sentences = load_sentences()
    model = MODEL_TYPES[model_type](
        sentences,
        vector_size=config.VECTOR_SIZE,
        window=config.WINDOW,
        min_count=config.MIN_COUNT,
        sg=config.SKIP_GRAM,
        epochs=config.EPOCHS,
        workers=config.WORKERS,
        seed=config.RANDOM_STATE,
    )
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MODELS_DIR / f"{model_type}.kv"
    model.wv.save(str(path))  # only the word vectors: all that search needs
    logger.info("%s: %d clauses, %d words learned, saved %s", model_type, len(sentences), len(model.wv), path.name)
    return model.wv