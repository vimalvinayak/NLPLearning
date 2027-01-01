"""Meaning search: turn words into ONE vector, the average of their word vectors."""
import numpy as np
import pandas as pd
from gensim.models.keyedvectors import KeyedVectors


# Same as in Project 5. No known word gives a vector of zeros.
def words_to_vector(words: list[str], word_vectors: KeyedVectors) -> np.ndarray:
    known_words = [word for word in words if word in word_vectors]
    if not known_words:
        return np.zeros(word_vectors.vector_size, dtype="float32")
    return np.mean(word_vectors[known_words], axis=0)


# Turns every product text into a vector. Result: one row per product, 100 numbers in each row.
def texts_to_vectors(texts: pd.Series, word_vectors: KeyedVectors) -> np.ndarray:
    vectors = []
    for text in texts:
        words = text.split()
        vectors.append(words_to_vector(words, word_vectors))
    return np.array(vectors, dtype="float32")  # FAISS accepts only float32 numbers