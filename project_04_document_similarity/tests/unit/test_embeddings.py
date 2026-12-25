"""Unit tests: many word vectors become one vector."""
import pytest
from gensim.models.keyedvectors import KeyedVectors

from src.features.embeddings import words_to_vector

pytestmark = pytest.mark.unit


# A tiny fake model with 2 words, so we can check the result by hand.
@pytest.fixture
def tiny_model() -> KeyedVectors:
    model = KeyedVectors(vector_size=2)
    model.add_vectors(["salary", "bonus"], [[1, 2], [3, 6]])
    return model


# words_to_vector() is in embeddings.py | in: list of words, model | out: one vector (the average)
@pytest.mark.parametrize("words, expected", [
    (["salary"], [1, 2]),
    (["salary", "bonus"], [2, 4]),            # the average of both
    (["salary", "pizza"], [1, 2]),            # an unknown word is ignored
    (["pizza"], [0, 0]),                      # nothing known = all zeros, no crash
    ([], [0, 0]),
])
def test_words_to_vector(tiny_model, words, expected):
    assert words_to_vector(words, tiny_model).tolist() == expected