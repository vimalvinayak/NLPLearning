"""Entry point: rebuild the whole pipeline with one command."""
from src.data.process_dataset import process_dataset
from src.models.evaluate import evaluate_models
from src.models.train import MODEL_TYPES, train_model


def main() -> None:
    process_dataset()            # raw CSV -> cleaned clauses (a few seconds)
    for name in MODEL_TYPES:
        train_model(name)        # learn and save word vectors, Word2Vec then FastText
    evaluate_models()            # Precision@5 and test questions, side by side


if __name__ == "__main__":
    main()