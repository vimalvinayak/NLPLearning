"""Entry point: rebuild the whole pipeline with one command."""
from src.data.process_dataset import process_dataset
from src.models.evaluate import evaluate_model
from src.models.train import train_model


def main() -> None:
    process_dataset()  # 7 raw CSVs -> one cleaned CSV (spaCy, 1-2 minutes)
    train_model()      # fit TF-IDF + Linear SVM, save models/news_pipeline.pkl
    evaluate_model()   # test report, confusion table, top words


if __name__ == "__main__":
    main()