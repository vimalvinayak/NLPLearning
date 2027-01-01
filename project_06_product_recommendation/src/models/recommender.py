"""Recommend similar products: by keyword (TF-IDF) and by meaning (FastText + FAISS) together."""
import logging

import joblib
import numpy as np
import pandas as pd
from gensim.models.keyedvectors import KeyedVectors
from sklearn.metrics.pairwise import linear_kernel

import config
from src.data.preprocess import tokenize
from src.features.embeddings import words_to_vector
from src.features.spelling import fix_spelling
from src.features.vector_index import find_closest, get_product_vector, load_index, score_products
from src.utils.logger import get_logger

logger = get_logger(__name__)
logging.getLogger("gensim").setLevel(logging.WARNING)  # hides the long loading messages of FastText


class Recommender:

    # Runs once at the start: loads everything that train.py saved. Nothing is trained here.
    def __init__(self) -> None:
        self.products = pd.read_csv(config.PROCESSED_DATA_PATH)
        self.vectorizer = joblib.load(config.KEYWORD_MODEL_PATH)
        self.word_vectors = KeyedVectors.load(str(config.MEANING_MODEL_PATH))
        # load_index() is in vector_index.py | in: file path | out: FAISS index
        self.index = load_index(config.INDEX_PATH)

        # One row per product, one column per word
        self.keyword_matrix = self.vectorizer.transform(self.products[config.CLEAN_COLUMN])
        self.known_words = set(self.vectorizer.vocabulary_)
        self.common_words = self.find_common_words()
        logger.info("Recommender ready: %d products", len(self.products))

    # Words that many products use. The spelling fix corrects only into these words.
    def find_common_words(self) -> list[str]:
        all_words = self.vectorizer.get_feature_names_out()
        products_per_word = self.keyword_matrix.getnnz(axis=0)  # for every word: how many products use it
        return all_words[products_per_word >= config.SPELLING_MIN_PRODUCTS].tolist()

    # Cleans the customer's text and corrects typos: "Moblie Cover" gives ["mobile", "cover"].
    def prepare_text(self, text: str) -> list[str]:
        # tokenize() is in preprocess.py | in: a text | out: list of clean words
        words = tokenize(text)
        # fix_spelling() is in spelling.py | in: words, all words, common words | out: the same list, typos corrected
        return fix_spelling(words, self.known_words, self.common_words)

    # Keyword score of every product: high = it uses the SAME words.
    def keyword_scores(self, words: list[str]) -> np.ndarray:
        question = self.vectorizer.transform([" ".join(words)])
        # linear_kernel = multiply and add. TF-IDF rows already have length 1, so this is cosine similarity.
        return linear_kernel(question, self.keyword_matrix)[0]

    # Hybrid: both searches bring their best products, then the two scores become one score.
    def rank_products(self, words: list[str], vector: np.ndarray) -> pd.DataFrame:
        # 1. TF-IDF brings its best 100 products
        all_keyword_scores = self.keyword_scores(words)
        keyword_ids = all_keyword_scores.argsort()[::-1][:config.CANDIDATES]

        # 2. FAISS brings its best 100 products
        # find_closest() is in vector_index.py | in: index, vector, how many | out: product IDs, scores
        meaning_ids, _ = find_closest(self.index, vector, config.CANDIDATES)

        # 3. Put both lists together. union1d keeps every ID only once.
        product_ids = np.union1d(keyword_ids, meaning_ids)

        # 4. Every product gets both scores, then one mixed score (the weight is in config.py)
        keyword = all_keyword_scores[product_ids]
        # score_products() is in vector_index.py | in: index, vector, product IDs | out: one score per product
        meaning = score_products(self.index, vector, product_ids)
        weight = config.KEYWORD_WEIGHT
        hybrid = weight * keyword + (1 - weight) * meaning

        ranked = pd.DataFrame({
            "product_id": product_ids,
            "keyword": keyword,
            "meaning": meaning,
            "score": hybrid,
        })
        return ranked.sort_values("score", ascending=False)

    # Rule: the same name is never shown twice. Takes products from the top until we have enough.
    def pick_products(self, ranked: pd.DataFrame, top_k: int, shown_names: set[str]) -> list[dict]:
        results = []
        for row in ranked.itertuples():
            product = self.products.iloc[row.product_id]
            name = product[config.NAME_COLUMN]
            if name.lower() in shown_names:
                continue
            shown_names.add(name.lower())

            results.append({
                "product_id": int(row.product_id),
                "name": name,
                "category": product[config.SUB_CATEGORY_COLUMN],
                "image": product[config.IMAGE_COLUMN],
                "score": round(float(row.score), 2),
                "keyword": round(float(row.keyword), 2),
                "meaning": round(float(row.meaning), 2),
            })
            if len(results) == top_k:
                break
        return results

    # The customer typed a text. An empty list means the text has no usable word.
    def recommend_for_text(self, text: str, top_k: int = config.TOP_K) -> list[dict]:
        words = self.prepare_text(text)
        if not words:
            return []
        # words_to_vector() is in embeddings.py | in: words, word vectors | out: one vector
        vector = words_to_vector(words, self.word_vectors)
        ranked = self.rank_products(words, vector)
        return self.pick_products(ranked, top_k, shown_names=set())

    # The customer clicked a product. Its numbers are already in the index, so we only take them.
    def recommend_for_product(self, product_id: int, top_k: int = config.TOP_K) -> list[dict]:
        product = self.products.iloc[product_id]
        words = product[config.CLEAN_COLUMN].split()
        # get_product_vector() is in vector_index.py | in: index, product ID | out: its saved vector
        vector = get_product_vector(self.index, product_id)
        ranked = self.rank_products(words, vector)
        # The clicked name counts as "already shown", so the product itself never comes back
        return self.pick_products(ranked, top_k, shown_names={product[config.NAME_COLUMN].lower()})


# Prints the products as a small table.
def show_results(results: list[dict]) -> None:
    if not results:
        print("  No product found.")
        return
    # :.0% turns 0.25 into "25%"
    print(f"  score = {config.KEYWORD_WEIGHT:.0%} keyword + {1 - config.KEYWORD_WEIGHT:.0%} meaning")
    for result in results:
        scores = f"{result['score']:.2f} (keyword {result['keyword']:.2f}, meaning {result['meaning']:.2f})"
        print(f"  {scores} | {result['product_id']:5} | {result['name'][:70]}")


# Lets us try it in the terminal. A number is a clicked product ID, everything else is a text.
def run_cli() -> None:
    recommender = Recommender()
    while True:
        text = input("\nType a product, or a product ID (empty = stop): ").strip()
        if text == "":
            break

        if text.isdigit():
            product_id = int(text)
            if product_id >= len(recommender.products):
                print("  There is no product with this ID.")
                continue
            print("  Clicked:", recommender.products.iloc[product_id][config.NAME_COLUMN])
            show_results(recommender.recommend_for_product(product_id))
        else:
            print("  Searched for:", " ".join(recommender.prepare_text(text)))
            show_results(recommender.recommend_for_text(text))


if __name__ == "__main__":
    run_cli()
