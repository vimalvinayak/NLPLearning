"""Turn a text into ONE vector: the average of its word vectors."""
import numpy as np
from gensim.models.keyedvectors import KeyedVectors


def words_to_vector(words: list[str], word_vectors: KeyedVectors) -> np.ndarray:
    known = [word for word in words if word in word_vectors]
    if not known:
        return np.zeros(word_vectors.vector_size, dtype="float32")  # nothing the model knows
    return np.mean(word_vectors[known], axis=0)