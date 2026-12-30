"""Meaning search: turn many words into ONE vector, the average of their word vectors."""
import numpy as np
from gensim.models.keyedvectors import KeyedVectors


# Same as in Project 4. No known word gives a vector of zeros.
def words_to_vector(words: list[str], word_vectors: KeyedVectors) -> np.ndarray:
    known_words = [word for word in words if word in word_vectors]
    if not known_words:
        return np.zeros(word_vectors.vector_size, dtype="float32")
    return np.mean(word_vectors[known_words], axis=0)