"""One log format for the whole project."""
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("gensim").setLevel(logging.WARNING)  # gensim logs every step; keep only problems


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)