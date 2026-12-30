"""Model tests: does the recommender behave the way a customer expects?"""
import pytest

import config
from src.data.preprocess import tokenize

pytestmark = pytest.mark.model


# recommend_for_text() is in recommender.py | in: text, how many | out: list of products, best first
@pytest.mark.parametrize("text, expected_word", [
    ("women top", "top"),                      # kind of product
    ("moblie cover", "cover"),                 # typo
    ("fastrack sunglasses", "fastrack"),       # brand
])
def test_first_product_is_what_the_customer_typed(recommender, text, expected_word):
    first_product = recommender.recommend_for_text(text)[0]
    assert expected_word in tokenize(first_product["name"])


def test_word_order_does_not_matter(recommender):
    one_way = recommender.recommend_for_text("women top")
    other_way = recommender.recommend_for_text("top women")
    assert [product["product_id"] for product in one_way] == [product["product_id"] for product in other_way]


# prepare_text() is in recommender.py | in: a text | out: clean words, typos corrected
@pytest.mark.parametrize("text, expected", [
    ("moblie cover", ["mobile", "cover"]),
    ("refrigrator", ["refrigerator"]),
    ("women top", ["women", "top"]),           # correct words stay the same
])
def test_typos_are_corrected(recommender, text, expected):
    assert recommender.prepare_text(text) == expected


@pytest.mark.parametrize("text", ["", "???", "the for"])
def test_text_without_a_useful_word_gives_nothing(recommender, text):
    assert recommender.recommend_for_text(text) == []


# recommend_for_product() is in recommender.py | in: product ID, how many | out: list of products, best first
@pytest.mark.parametrize("product_id", [0, 1884, 33087])
def test_clicked_product_and_repeated_names_are_never_shown(recommender, product_id):
    clicked_name = recommender.products.iloc[product_id][config.NAME_COLUMN].lower()
    names = [product["name"].lower() for product in recommender.recommend_for_product(product_id)]
    assert len(names) == config.TOP_K
    assert clicked_name not in names
    assert len(set(names)) == len(names)  # a set keeps every name once, so the count must stay the same


def test_customer_chooses_how_many_and_best_comes_first(recommender):
    scores = [product["score"] for product in recommender.recommend_for_text("smart tv", top_k=10)]
    assert len(scores) == 10
    assert scores == sorted(scores, reverse=True)


# A mistake we know about: many products are written "earings", so our fix thinks the word is correct.
@pytest.mark.xfail(reason="the typo 'earings' is also in our product names", strict=True)
def test_known_mistake_earings(recommender):
    assert recommender.prepare_text("earings") == ["earrings"]
