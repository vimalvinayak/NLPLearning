"""Build the cleaned catalogue: drop bad rows, give every product an ID, then make one clean text."""
import pandas as pd

import config
from src.data.load_data import load_data
from src.data.preprocess import remove_repeated_words, tokenize
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Shows if the number that came with the file could be used as the product ID.
def check_file_number(products: pd.DataFrame) -> None:
    different_numbers = products[config.FILE_NUMBER_COLUMN].nunique()
    print(f"\nDifferent values in '{config.FILE_NUMBER_COLUMN}': {different_numbers} for {len(products)} products")


# Removes products we cannot use: no name, or the same name and categories as another product.
def remove_bad_rows(products: pd.DataFrame) -> pd.DataFrame:
    products = products.dropna(subset=[config.NAME_COLUMN]).copy()
    logger.info("After dropping missing names: %d", len(products))

    for column in [config.MAIN_CATEGORY_COLUMN, config.SUB_CATEGORY_COLUMN]:
        products[column] = products[column].fillna("")

    products = products.drop_duplicates(subset=config.TEXT_COLUMNS)
    logger.info("After dropping repeated products: %d", len(products))
    return products


# Repairs the picture links that have an old extra part (see OLD_IMAGE_PART in config.py).
def fix_image_links(products: pd.DataFrame) -> pd.DataFrame:
    images = products[config.IMAGE_COLUMN]
    broken = images.str.contains(config.OLD_IMAGE_PART, na=False)
    products[config.IMAGE_COLUMN] = images.str.replace(config.OLD_IMAGE_PART, config.NEW_IMAGE_PART, regex=True)
    logger.info("Picture links repaired: %d", broken.sum())
    return products


# Gives every product its own ID: 0, 1, 2, 3 ...
def add_product_id(products: pd.DataFrame) -> pd.DataFrame:
    products = products.reset_index(drop=True)
    products[config.ID_COLUMN] = products.index
    return products


# Joins name + main category + sub category, and saves the clean words as one text, every word only once.
# The original name stays as it is, because the customer sees it on the product card.
def add_product_text(products: pd.DataFrame) -> pd.DataFrame:
    names = products[config.NAME_COLUMN]
    main_categories = products[config.MAIN_CATEGORY_COLUMN]
    sub_categories = products[config.SUB_CATEGORY_COLUMN]

    clean_texts = []
    for name, main_category, sub_category in zip(names, main_categories, sub_categories):
        full_text = name + " " + main_category + " " + sub_category
        # tokenize() is in preprocess.py | in: a text | out: list of clean words
        words = tokenize(full_text)
        # remove_repeated_words() is in preprocess.py | in: list of words | out: every word only once
        words = remove_repeated_words(words)
        clean_texts.append(" ".join(words))
    products[config.CLEAN_COLUMN] = clean_texts
    return products


# Prints facts that help us understand the products before we train.
def show_facts(products: pd.DataFrame) -> None:
    print("\nProducts per main category:")
    print(products[config.MAIN_CATEGORY_COLUMN].value_counts().to_string())

    word_lists = products[config.CLEAN_COLUMN].str.split()
    different_words = set()
    for words in word_lists:
        different_words.update(words)
    print("\nDifferent words in all products:", len(different_words))
    print("Clean words per product (average):", round(word_lists.str.len().mean()))

    print("\nBefore and after cleaning:")
    first_products = products.head(5)
    for name, clean_text in zip(first_products[config.NAME_COLUMN], first_products[config.CLEAN_COLUMN]):
        print("  before:", name)
        print("  after :", clean_text)
        print()


# Runs all the steps and saves the result.
def process_dataset() -> pd.DataFrame:
    # load_data() is in load_data.py | in: file path | out: table with text and card columns
    products = load_data(config.RAW_DATA_PATH)
    check_file_number(products)
    products = products.drop(columns=[config.FILE_NUMBER_COLUMN])

    products = remove_bad_rows(products)
    products = fix_image_links(products)
    products = add_product_id(products)
    products = add_product_text(products)
    show_facts(products)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    products.to_csv(config.PROCESSED_DATA_PATH, index=False)
    logger.info("Saved: %s", config.PROCESSED_DATA_PATH.name)
    return products


if __name__ == "__main__":
    process_dataset()
