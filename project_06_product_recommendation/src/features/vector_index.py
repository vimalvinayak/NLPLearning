"""FAISS: keep the numbers of all products in one index, and find the closest ones fast."""
from pathlib import Path

import faiss
import numpy as np


# Builds the index from all product vectors. Row 0 becomes product 0, row 1 becomes product 1 ...
def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    # 1. Make every vector the same length (1), so only the direction counts.
    #    It changes the table directly and gives nothing back.
    faiss.normalize_L2(vectors)

    # 2. Create an empty index. 100 = how many numbers each product has.
    #    Flat = compare with every product, IP = inner product (multiply and add).
    #    Same length + inner product = cosine similarity.
    numbers_per_product = vectors.shape[1]
    index = faiss.IndexFlatIP(numbers_per_product)

    # 3. Put all products into the index.
    index.add(vectors)
    return index


# Saves the index in a file, so we build it only once.
def save_index(index: faiss.IndexFlatIP, path: Path) -> None:
    faiss.write_index(index, str(path))


# Reads the saved index back from the file.
def load_index(path: Path) -> faiss.IndexFlatIP:
    return faiss.read_index(str(path))


# Finds the closest products for one vector. Gives two lists: product IDs and their scores.
def find_closest(index: faiss.IndexFlatIP, vector: np.ndarray, how_many: int) -> tuple[np.ndarray, np.ndarray]:
    # FAISS can search many vectors in one call, so it wants a table. We make a table with 1 row.
    question = np.array([vector], dtype="float32")
    faiss.normalize_L2(question)

    # search() gives two tables, already sorted: best product first
    scores, product_ids = index.search(question, how_many)
    return product_ids[0], scores[0]  # [0] = the answer for our first (and only) row


# Takes the saved vector of one product. Used when the customer clicks a product.
def get_product_vector(index: faiss.IndexFlatIP, product_id: int) -> np.ndarray:
    return index.reconstruct(product_id)


# Gives the meaning score of the products we choose. Used for the products that only the keyword search found.
def score_products(index: faiss.IndexFlatIP, vector: np.ndarray, product_ids: np.ndarray) -> np.ndarray:
    question = np.array([vector], dtype="float32")
    faiss.normalize_L2(question)
    vectors = index.reconstruct_batch(product_ids)  # the saved vectors of these products, one row each
    return vectors @ question[0]                    # @ = multiply and add, for every row