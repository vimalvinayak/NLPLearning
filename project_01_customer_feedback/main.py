"""Entry point: run each project step from here."""
from src.models.predict import run_cli


def main() -> None:
    # Phase 11: try the saved model on your own reviews
    run_cli()


if __name__ == "__main__":
    main()