"""Load the raw news data: all CSV files joined into one table."""
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(folder: Path, pattern: str) -> pd.DataFrame:
    files = sorted(Path(folder).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match {pattern} in {folder}")

    tables = [pd.read_csv(file).assign(source_file=file.name) for file in files]
    articles = pd.concat(tables, ignore_index=True)
    logger.info("Loaded %d articles from %d files", len(articles), len(files))
    return articles