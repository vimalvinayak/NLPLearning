"""Load the raw legal clauses from one CSV file."""
from pathlib import Path

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    clauses = pd.read_csv(path)
    logger.info("Loaded %d clauses with %d columns", len(clauses), clauses.shape[1])
    return clauses