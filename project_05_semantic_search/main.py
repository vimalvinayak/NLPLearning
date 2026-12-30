"""Entry point: rebuild the whole pipeline with one command."""
from src.data.process_dataset import process_dataset
from src.models.train import train_models


def main() -> None:
    # process_dataset() is in process_dataset.py | in: nothing | out: cleaned articles (also saved as CSV)
    process_dataset()
    # train_models() is in train.py | in: nothing (reads the cleaned CSV) | out: two saved models
    train_models()


if __name__ == "__main__":
    main()