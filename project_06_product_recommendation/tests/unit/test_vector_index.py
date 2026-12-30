"""Unit tests: FAISS finds the products that point in the same direction."""
import numpy as np
import pytest

from src.features.vector_index import build_index, find_closest, get_product_vector, load_index, save_index, score_products

pytestmark = pytest.mark.unit


# 3 small products. Product 0 points right, product 1 points up, product 2 is in the middle.
@pytest.fixture
def index():
    return build_index(np.array([[5, 0], [0, 1], [1, 1]], dtype="float32"))


# find_closest() is in vector_index.py | in: index, vector, how many | out: product IDs, scores
def test_closest_product_comes_first(index):
    product_ids, scores = find_closest(index, np.array([1, 0]), 3)
    assert product_ids.tolist() == [0, 2, 1]
    assert scores.tolist() == pytest.approx([1.0, 0.707, 0.0], abs=0.001)


# [1, 0] and [100, 0] have the same direction, so they must get the same scores.
def test_only_the_direction_counts_not_the_length(index):
    _, short_scores = find_closest(index, np.array([1, 0]), 3)
    _, long_scores = find_closest(index, np.array([100, 0]), 3)
    assert short_scores.tolist() == pytest.approx(long_scores.tolist())


# get_product_vector() is in vector_index.py | in: index, product ID | out: its saved vector, length 1
def test_get_product_vector(index):
    assert get_product_vector(index, 0).tolist() == [1, 0]


# score_products() is in vector_index.py | in: index, vector, product IDs | out: one score per product, same order
def test_score_products_keeps_our_order(index):
    scores = score_products(index, np.array([1, 0]), np.array([1, 0]))
    assert scores.tolist() == pytest.approx([0.0, 1.0])


# tmp_path = an empty folder from pytest, so our real index is never touched
def test_saved_index_gives_the_same_answer(index, tmp_path):
    save_index(index, tmp_path / "test.faiss")
    loaded = load_index(tmp_path / "test.faiss")
    assert find_closest(loaded, np.array([1, 0]), 3)[0].tolist() == [0, 2, 1]
