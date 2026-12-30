"""Measure the accuracy: how many of the 5 products are right, for different keyword weights?"""
import numpy as np
import pandas as pd

import config
from src.data.preprocess import tokenize
from src.features.embeddings import words_to_vector
from src.features.vector_index import get_product_vector
from src.models.answer_key import SEARCHES
from src.models.recommender import Recommender

# Column name -> weight of the keyword score. The rest is the meaning score.
WEIGHTS = {"key 100%": 1.0, "key 75%": 0.75, "key 50%": 0.5, "key 25%": 0.25, "key 0%": 0.0}
CLICKS_PER_SEARCH = 10


# Checks one product name with the answer key.
def is_right(name: str, right_words: str, wrong_words: str) -> bool:
    # tokenize() is in preprocess.py | in: a text | out: list of clean words
    words = tokenize(name)
    for group in right_words.split("+"):  # "fastrack + sunglasses" has 2 groups, the name needs a word of each
        if not any(word in words for word in group.split()):
            return False
    return not any(word in words for word in wrong_words.split())


# Precision@5: the share of the 5 products that are right. 1.0 = all five are right.
def precision_at_k(results: list[dict], right_words: str, wrong_words: str) -> float:
    correct = 0
    for result in results:
        if is_right(result["name"], right_words, wrong_words):
            correct += 1
    return correct / config.TOP_K


# Scores one search with every weight. Gives one number per weight.
def score_search(recommender: Recommender, words: list[str], vector: np.ndarray, clicked_name: str, answer: tuple) -> dict:
    right_words, wrong_words = answer
    # rank_products() is in recommender.py | in: words, vector | out: table with the scores of every candidate
    ranked = recommender.rank_products(words, vector)

    scores = {}
    for column, weight in WEIGHTS.items():
        ranked["score"] = weight * ranked["keyword"] + (1 - weight) * ranked["meaning"]
        best_first = ranked.sort_values("score", ascending=False)
        # pick_products() is in recommender.py | in: table, how many, names to skip | out: list of products
        results = recommender.pick_products(best_first, config.TOP_K, {clicked_name.lower()})
        scores[column] = precision_at_k(results, right_words, wrong_words)
    return scores


# The customer types a text.
def score_typed_text(recommender: Recommender, text: str, answer: tuple) -> dict:
    words = recommender.prepare_text(text)
    vector = words_to_vector(words, recommender.word_vectors)
    return score_search(recommender, words, vector, "", answer)


# The customer clicks a product. We take 10 random products of the same kind.
def score_clicks(recommender: Recommender, mixed_products: pd.DataFrame, answer: tuple) -> list[dict]:
    rows = []
    for product in mixed_products.itertuples():
        if is_right(product.name, *answer):  # * opens the pair: right words, wrong words
            words = product.product_text.split()
            vector = get_product_vector(recommender.index, product.product_id)
            rows.append(score_search(recommender, words, vector, product.name, answer))
        if len(rows) == CLICKS_PER_SEARCH:
            break
    return rows


# Runs all the searches. Gives one row per test, one column per weight.
def score_all(recommender: Recommender) -> pd.DataFrame:
    mixed_products = recommender.products.sample(frac=1, random_state=config.RANDOM_STATE)  # random order
    rows = []
    for kind, searches in SEARCHES.items():
        for text, answer in searches.items():
            scores = score_typed_text(recommender, text, answer)
            rows.append({"kind": "typed: " + kind, "search": text, **scores})  # ** adds the scores to the row
            if kind == "product":
                for scores in score_clicks(recommender, mixed_products, answer):
                    rows.append({"kind": "clicked", "search": text, **scores})
    return pd.DataFrame(rows)


# Prints the accuracy for every weight, then the weak searches.
def evaluate_recommender() -> None:
    recommender = Recommender()
    print("Testing, please wait about 30 seconds ...")
    table = score_all(recommender)
    columns = list(WEIGHTS)

    averages = table.groupby("kind")[columns].mean()
    averages["tests"] = table["kind"].value_counts()
    print(f"\nPrecision@{config.TOP_K} (1.0 = every product is right)")
    print(averages.round(2).to_string())

    typed = table[table["kind"] != "clicked"]
    our_column = f"key {config.KEYWORD_WEIGHT:.0%}"  # the weight we use now: 0.25 gives "key 25%"
    print(f"\nTyped searches that are not perfect with {our_column}:")
    print(typed[typed[our_column] < 1][["search"] + columns].to_string(index=False))


if __name__ == "__main__":
    evaluate_recommender()