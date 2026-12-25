"""Compare the models: Precision@5, then good, mistyped and unrelated questions."""
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

import config
from src.models.search_engine import SearchEngine
from src.models.train import MODEL_TYPES
from src.utils.logger import get_logger

logger = get_logger(__name__)

QUESTIONS = {
    "good": [
        "How much will the employee earn every year?",
        "Do not tell outsiders about our private information",
        "Protection against fire, theft and accidents",
        "When can we walk away from the deal?",
    ],
    "typo": ["salaryy", "insurence", "terminaton of agreement"],
    "unrelated": [
        "best pizza in town",
        "who won the football match yesterday",
        "will it rain in Chennai tomorrow",
        "write a python program to sort a list",
    ],
}


def precision_at_k(engine: SearchEngine) -> float:
    """Search with real clauses: what share of the top 5 has the same type?"""
    types = engine.clauses[config.LABEL_COLUMN].to_numpy()
    sample = engine.clauses.sample(config.EVAL_SAMPLE, random_state=config.RANDOM_STATE).index
    correct = 0
    for position in sample:
        scores = cosine_similarity([engine.clause_vectors[position]], engine.clause_vectors)[0]
        scores[position] = -1  # a clause must not find itself
        best = scores.argsort()[::-1][:config.TOP_K]
        correct += (types[best] == types[position]).sum()
    return correct / (len(sample) * config.TOP_K)


def best_match(engine: SearchEngine, question: str) -> str:
    results = engine.search(question, top_k=1)
    return f"{results[0]['score']:.2f} {results[0]['clause_type']}" if results else "no result"


def compare_questions(engines: dict[str, SearchEngine]) -> pd.DataFrame:
    """One row per question, one column per model."""
    rows = []
    for kind, questions in QUESTIONS.items():
        for question in questions:
            row = {"kind": kind, "question": question}
            for name, engine in engines.items():
                row[name] = best_match(engine, question)
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate_models() -> None:
    engines = {name: SearchEngine(name) for name in MODEL_TYPES}
    for name, engine in engines.items():
        logger.info("%s: Precision@%d = %.3f", name, config.TOP_K, precision_at_k(engine))
    print("\nBest match for each question:")
    print(compare_questions(engines).to_string(index=False))