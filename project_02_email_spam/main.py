"""Entry point: rebuild the whole pipeline with one command (data -> model -> report)."""
from src.data.process_dataset import process_dataset
from src.models.evaluate import evaluate_model
from src.models.train import train_model


def main() -> None:
    process_dataset()  # raw CSV -> cleaned CSV (spaCy, about 1-2 minutes)
    train_model()      # fit TF-IDF + LogReg on the train split, save models/spam_pipeline.pkl
    evaluate_model()   # test-split report, confusion matrix, top words


if __name__ == "__main__":
    main()