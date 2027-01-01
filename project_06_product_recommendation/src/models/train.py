"""Train the keyword model and the meaning model, then put all product vectors into a FAISS index."""
import logging

import faiss
import joblib
import pandas as pd
from gensim.models import FastText
from gensim.models.keyedvectors import KeyedVectors

import config
from src.data.preprocess import tokenize
from src.features.embeddings import texts_to_vectors, words_to_vector
from src.features.vector_index import build_index, find_closest, save_index
from src.features.vectorizer import build_vectorizer
from src.utils.logger import get_logger

logger = get_logger(__name__)
logging.getLogger("gensim").setLevel(logging.WARNING)  # hides the long progress messages of FastText


# Reads the clean words of every product (one text per product).
def load_clean_texts() -> pd.Series:
    products = pd.read_csv(config.PROCESSED_DATA_PATH, usecols=[config.CLEAN_COLUMN])
    return products[config.CLEAN_COLUMN]


# Keyword model: TF-IDF learns how rare each word is. A rare word counts more.
def train_keyword_model(texts: pd.Series) -> None:
    # build_vectorizer() is in vectorizer.py | in: nothing | out: empty TF-IDF vectorizer
    vectorizer = build_vectorizer()
    vectorizer.fit(texts)
    joblib.dump(vectorizer, config.KEYWORD_MODEL_PATH)
    logger.info("Keyword model: %d words", len(vectorizer.vocabulary_))


# Meaning model: FastText learns 100 numbers for each word, from the words around it.
def train_meaning_model(texts: pd.Series) -> KeyedVectors:
    logger.info("Training FastText, please wait 1 to 4 minutes ...")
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
    return model.wv


# Prints the closest words, so we can see if the model learned the meaning.
def show_similar_words(word_vectors: KeyedVectors) -> None:
    print("\nClosest words:")
    for word in config.CHECK_WORDS:
        closest = word_vectors.most_similar(word, topn=5)  # gives pairs: (word, score)
        closest_words = [pair[0] for pair in closest]
        print(f"  {word:12} -> {', '.join(closest_words)}")


# Turns every product into a vector and saves all of them in one FAISS index.
def build_product_index(texts: pd.Series, word_vectors: KeyedVectors) -> faiss.IndexFlatIP:
    # texts_to_vectors() is in embeddings.py | in: all product texts, word vectors | out: table, one row per product
    vectors = texts_to_vectors(texts, word_vectors)
    # build_index() is in vector_index.py | in: table of vectors | out: FAISS index
    index = build_index(vectors)
    # save_index() is in vector_index.py | in: index, file path | out: nothing (writes the file)
    save_index(index, config.INDEX_PATH)
    logger.info("FAISS index: %d products, %d numbers each", index.ntotal, index.d)
    return index


# Searches a few texts, so we can see if the closest products make sense.
def show_similar_products(index: faiss.IndexFlatIP, word_vectors: KeyedVectors) -> None:
    products = pd.read_csv(config.PROCESSED_DATA_PATH, usecols=[config.NAME_COLUMN])
    names = products[config.NAME_COLUMN]

    for text in config.CHECK_TEXTS:
        # tokenize() is in preprocess.py | in: a text | out: list of clean words
        words = tokenize(text)
        # words_to_vector() is in embeddings.py | in: words, word vectors | out: one vector
        vector = words_to_vector(words, word_vectors)
        # find_closest() is in vector_index.py | in: index, vector, how many | out: product IDs, scores
        product_ids, scores = find_closest(index, vector, config.TOP_K)

        print(f"\nClosest products for '{text}':")
        for product_id, score in zip(product_ids, scores):
            print(f"  {score:.2f} | {product_id:5} | {names[product_id][:80]}")


# Runs all the training steps.
def train_models() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    texts = load_clean_texts()
    train_keyword_model(texts)
    word_vectors = train_meaning_model(texts)
    show_similar_words(word_vectors)
    index = build_product_index(texts, word_vectors)
    show_similar_products(index, word_vectors)