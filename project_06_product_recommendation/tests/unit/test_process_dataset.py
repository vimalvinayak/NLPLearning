"""Unit tests: bad rows go out, picture links are repaired, every product gets an ID and a clean text."""
import pandas as pd
import pytest

import config
from src.data.process_dataset import add_product_id, add_product_text, fix_image_links, remove_bad_rows

pytestmark = pytest.mark.unit


# 4 small products: the second is a repeat of the first, the third has no name.
@pytest.fixture
def products() -> pd.DataFrame:
    return pd.DataFrame({
        config.NAME_COLUMN: ["Smart Watch Band Watch", "Smart Watch Band Watch", None, "Blue Shirt"],
        config.MAIN_CATEGORY_COLUMN: ["accessories", "accessories", "accessories", "men's clothing"],
        config.SUB_CATEGORY_COLUMN: ["Watches", "Watches", "Watches", "Shirts"],
    })


# remove_bad_rows() is in process_dataset.py | in: products | out: products without repeats and missing names
def test_repeats_and_missing_names_are_removed(products):
    names = remove_bad_rows(products)[config.NAME_COLUMN].tolist()
    assert names == ["Smart Watch Band Watch", "Blue Shirt"]


# The ID must be 0, 1, 2 ... without a gap, because FAISS counts its rows in the same way.
def test_ids_have_no_gap_after_rows_are_removed(products):
    result = add_product_id(remove_bad_rows(products))
    assert result[config.ID_COLUMN].tolist() == [0, 1]


# add_product_text() is in process_dataset.py | in: products | out: products + clean text
def test_product_text_is_clean_but_the_name_stays(products):
    result = add_product_text(remove_bad_rows(products))
    assert result[config.CLEAN_COLUMN].iloc[0] == "smart watch band accessories watches"
    assert result[config.NAME_COLUMN].iloc[0] == "Smart Watch Band Watch"


# fix_image_links() is in process_dataset.py | in: products | out: the same products, links repaired
@pytest.mark.parametrize("link, expected", [
    ("https://shop.com/images/W/OLD_PART-T1/images/I/71We.jpg", "https://shop.com/images/I/71We.jpg"),  # repaired
    ("https://shop.com/images/I/71We.jpg", "https://shop.com/images/I/71We.jpg"),                       # already good
])
def test_fix_image_links(link, expected):
    products = pd.DataFrame({config.IMAGE_COLUMN: [link]})
    assert fix_image_links(products)[config.IMAGE_COLUMN].iloc[0] == expected
