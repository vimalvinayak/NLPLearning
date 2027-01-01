"""Unit tests: many word vectors become one vector."""
import pandas as pd
import pytest
from gensim.models.keyedvectors import KeyedVectors

from src.features.embeddings import texts_to_vectors, words_to_vector

pytestmark = pytest.mark.unit


# A tiny fake model with 2 words, so we can check the result by hand.
@pytest.fixture
def tiny_model() -> KeyedVectors:
    model = KeyedVectors(vector_size=2)
    model.add_vectors(["mobile", "cover"], [[1, 2], [3, 6]])
    return model


# words_to_vector() is in embeddings.py | in: list of words, model | out: one vector (the average)
@pytest.mark.parametrize("words, expected", [
    (["mobile"], [1, 2]),
    (["mobile", "cover"], [2, 4]),      # the average of both
    (["cover", "mobile"], [2, 4]),      # the word order does not matter
    (["mobile", "pizza"], [1, 2]),      # an unknown word is ignored
    ([], [0, 0]),                       # no words = all zeros, no crash
])
def test_words_to_vector(tiny_model, words, expected):
    assert words_to_vector(words, tiny_model).tolist() == expected


# texts_to_vectors() is in embeddings.py | in: product texts, model | out: one row of numbers per product
def test_every_product_gets_one_row(tiny_model):
    vectors = texts_to_vectors(pd.Series(["mobile", "mobile cover"]), tiny_model)
    assert vectors.tolist() == [[1, 2], [2, 4]]
    assert vectors.dtype == "float32"  # FAISS accepts nothing else
