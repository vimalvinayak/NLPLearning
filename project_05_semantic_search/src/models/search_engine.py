"""Search the help articles by keyword (TF-IDF), by meaning (FastText), or with both (hybrid)."""
import joblib
import numpy as np
import pandas as pd
from gensim.models.keyedvectors import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity

import config
from src.data.preprocess import tokenize
from src.features.embeddings import words_to_vector
from src.features.spelling import fix_spelling
from src.utils.logger import get_logger

logger = get_logger(__name__)

METHODS = ["keyword", "meaning", "hybrid"]


class SearchEngine:

    # Runs once at the start: loads the articles and both models, and gets everything ready.
    def __init__(self) -> None:
        self.articles = pd.read_csv(config.PROCESSED_DATA_PATH)
        self.vectorizer = joblib.load(config.KEYWORD_MODEL_PATH)
        self.word_vectors = KeyedVectors.load(str(config.MEANING_MODEL_PATH))

        self.known_words = sorted(self.vectorizer.vocabulary_)  # every word our articles use
        self.categories = sorted(self.articles[config.CATEGORY_COLUMN].unique())

        texts = self.articles[config.CLEAN_COLUMN]
        self.keyword_matrix = self.vectorizer.transform(texts)
        self.meaning_matrix = self.make_meaning_matrix(texts)
        logger.info("Search ready: %d articles", len(self.articles))

    # Turns every article into one meaning vector (100 numbers).
    def make_meaning_matrix(self, texts: pd.Series) -> np.ndarray:
        vectors = []
        for text in texts:
            # words_to_vector() is in embeddings.py | in: list of words, model | out: one vector (the average)
            vectors.append(words_to_vector(text.split(), self.word_vectors))
        return np.array(vectors)

    # Keyword search: a high score means the article uses the SAME words as the question.
    def keyword_scores(self, words: list[str]) -> np.ndarray:
        question_vector = self.vectorizer.transform([" ".join(words)])
        return cosine_similarity(question_vector, self.keyword_matrix)[0]

    # Meaning search: a high score means the article talks about a SIMILAR thing.
    def meaning_scores(self, words: list[str]) -> np.ndarray:
        question_vector = words_to_vector(words, self.word_vectors)
        return cosine_similarity([question_vector], self.meaning_matrix)[0]

    # Hybrid search: the average of both scores, so an article that both like goes to the top.
    def hybrid_scores(self, words: list[str]) -> np.ndarray:
        weight = config.KEYWORD_WEIGHT
        return weight * self.keyword_scores(words) + (1 - weight) * self.meaning_scores(words)

    # Picks the right scoring. method is one of METHODS.
    def get_scores(self, words: list[str], method: str) -> np.ndarray:
        if method == "keyword":
            return self.keyword_scores(words)
        if method == "meaning":
            return self.meaning_scores(words)
        return self.hybrid_scores(words)

    # Cleans the question and corrects typos: "my refnd status" gives ["refund", "status"].
    def prepare_question(self, question: str) -> list[str]:
        # tokenize() is in preprocess.py | in: a text | out: list of clean words
        words = tokenize(question)
        # fix_spelling() is in spelling.py | in: words, known words | out: the same list, typos corrected
        return fix_spelling(words, self.known_words)

    # Category filter: articles of all other categories get 0, so only the chosen category is left.
    def keep_category(self, scores: np.ndarray, category: str) -> np.ndarray:
        is_chosen = self.articles[config.CATEGORY_COLUMN] == category
        return np.where(is_chosen, scores, 0)

    # Finds the best articles for one question. An empty list means "no good match".
    def search(
        self,
        question: str,
        method: str = "hybrid",
        top_k: int = config.TOP_K,
        category: str | None = None,
    ) -> list[dict]:
        words = self.prepare_question(question)
        known = [word for word in words if word in self.known_words]
        if not known:  # like "best pizza in town": our articles use none of these words
            return []

        scores = self.get_scores(words, method)
        if category is not None:
            scores = self.keep_category(scores, category)

        rows_best_first = scores.argsort()[::-1]  # row numbers, highest score first
        results = []
        for row in rows_best_first[:top_k]:
            if scores[row] <= 0:  # 0 = nothing in common with the question
                break
            article = self.articles.iloc[row]
            results.append({
                "score": round(float(scores[row]), 2),
                "document_id": article[config.ID_COLUMN],
                "category": article[config.CATEGORY_COLUMN],
                "title": article[config.TITLE_COLUMN],
                "content": article[config.CONTENT_COLUMN],
            })
        return results

    # The full answer for the API: the words we searched for, found or not, and the articles.
    def ask(self, question: str, top_k: int = config.TOP_K, category: str | None = None) -> dict:
        results = self.search(question, top_k=top_k, category=category)
        return {
            "searched_for": " ".join(self.prepare_question(question)),
            "found": len(results) > 0,
            "results": results,
        }


# Lets us type questions in the terminal. An empty line stops it.
def run_cli() -> None:
    engine = SearchEngine()
    while True:
        question = input("\nQuestion: ").strip()
        if question == "":
            break
        answer = engine.ask(question)
        print("  Searched for:", answer["searched_for"])
        if not answer["found"]:
            print("  No good match in our articles.")
        for result in answer["results"]:
            print(f"  {result['score']:.2f} [{result['category']}] {result['title']}")


if __name__ == "__main__":
    run_cli()