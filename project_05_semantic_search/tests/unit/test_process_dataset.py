"""Unit tests: template sentences are left out of the search, but the customer still sees them."""
import pandas as pd
import pytest

import config
from src.data.process_dataset import add_clean_words, find_common_sentences

pytestmark = pytest.mark.unit


# 11 small articles. "Contact support." is in all 11, "Refund sent." is in only 10 (the limit is 10).
@pytest.fixture
def articles() -> pd.DataFrame:
    contents = ["Contact support. Refund sent."] * 10 + ["Contact support. Parcel lost."]
    return pd.DataFrame({config.TITLE_COLUMN: ["Help"] * 11, config.CONTENT_COLUMN: contents})


# find_common_sentences() is in process_dataset.py | in: articles | out: set of template sentences
def test_only_sentences_above_the_limit_are_templates(articles):
    assert find_common_sentences(articles) == {"Contact support."}


# add_clean_words() is in process_dataset.py | in: articles, template sentences | out: articles + clean words
def test_template_is_removed_from_search_words_only(articles):
    result = add_clean_words(articles, {"Contact support."})
    assert result[config.CLEAN_COLUMN].iloc[0] == "help refund sent"
    assert result[config.CONTENT_COLUMN].iloc[0] == "Contact support. Refund sent."
