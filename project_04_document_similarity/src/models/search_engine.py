"""Search the clauses by meaning: question -> vector -> closest clauses."""
from difflib import get_close_matches

import numpy as np
import pandas as pd
from gensim.models.keyedvectors import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity

import config
from src.data.preprocess import tokenize
from src.features.embeddings import words_to_vector
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SearchEngine:

    # Runs once at the start: loads the model and the clauses, and gets everything ready.
    def __init__(self, model_type: str = config.SEARCH_MODEL) -> None:
        self.word_vectors = KeyedVectors.load(str(config.MODELS_DIR / f"{model_type}.kv"))
        self.clauses = pd.read_csv(config.PROCESSED_DATA_PATH)
        self.clause_vectors = self.make_clause_vectors()
        self.common_words = self.find_common_words()
        logger.info("Search ready: %s, %d clauses, %d common words",
                    model_type, len(self.clauses), len(self.common_words))

    # Turns every clause into one vector (100 numbers).
    def make_clause_vectors(self) -> np.ndarray:
        vectors = []
        for text in self.clauses[config.CLEAN_COLUMN]:
            vectors.append(words_to_vector(text.split(), self.word_vectors))
        return np.array(vectors)

    # Collects the words our clauses use at least 10 times.
    def find_common_words(self) -> set[str]:
        common_words = set()
        for word in self.word_vectors.key_to_index:               # every word the model learned
            count = self.word_vectors.get_vecattr(word, "count")  # how often the clauses use it
            if count >= config.MIN_KNOWN_COUNT:
                common_words.add(word)
        return common_words

    # True if the word is common in our clauses, or a small typo of a common word.
    def is_known(self, word: str) -> bool:
        if word in self.common_words:
            return True
        # Example: "salaryy" gives ["salary"], "pizza" gives an empty list
        similar_words = get_close_matches(word, self.common_words, n=1, cutoff=config.SPELLING_CLOSENESS)
        return len(similar_words) > 0

    # Finds the closest clauses. It always returns something, even for "pizza".
    def search(self, query: str, top_k: int = config.TOP_K) -> list[dict]:
        query_vector = words_to_vector(tokenize(query), self.word_vectors)
        if not query_vector.any():  # all zeros = the model knows none of these words
            return []

        # Compare the question with every clause: one score per clause
        scores = cosine_similarity([query_vector], self.clause_vectors)[0]

        # argsort gives row numbers from lowest to highest score, [::-1] turns the order around
        rows_best_first = scores.argsort()[::-1]

        results = []
        for row in rows_best_first[:top_k]:
            clause = self.clauses.iloc[row]
            results.append({
                "score": round(float(scores[row]), 2),
                "clause_type": clause[config.LABEL_COLUMN],
                "clause_text": clause[config.TEXT_COLUMN],
            })
        return results

    # Checks the words first, and searches only if at least 70% of them are known.
    def ask(self, query: str, top_k: int = config.TOP_K) -> dict:
        words = tokenize(query)
        if not words:  # empty question, or only words like "the" and "is"
            return {"found": False, "unknown_words": [], "results": []}

        unknown_words = [word for word in words if not self.is_known(word)]
        known_share = 1 - len(unknown_words) / len(words)
        if known_share < config.MIN_KNOWN_SHARE:
            return {"found": False, "unknown_words": unknown_words, "results": []}

        return {"found": True, "unknown_words": unknown_words, "results": self.search(query, top_k)}


# Prints one answer in the terminal.
def show_answer(answer: dict) -> None:
    if not answer["found"]:
        print("  No good match in our documents.")
    if answer["unknown_words"]:
        print("  Words we don't know:", ", ".join(answer["unknown_words"]))
    for result in answer["results"]:
        print(f"  {result['score']:.2f} [{result['clause_type']}] {result['clause_text'][:100]}")


# Lets us type questions in the terminal. An empty line stops it.
def run_cli() -> None:
    engine = SearchEngine()
    while True:
        query = input("\nQuestion: ").strip()
        if query == "":
            break
        show_answer(engine.ask(query))


if __name__ == "__main__":
    run_cli()