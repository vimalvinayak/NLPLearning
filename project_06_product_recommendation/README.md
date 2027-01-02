# Project 06 - Product Finder (Product Recommendation Similarity)

A customer types a product or clicks one, and gets the **5 most similar products out of 65,000**, with pictures and a
similarity score. The search joins **keyword search** and **meaning search**, and corrects typos.

![Demo: a typo is corrected, a product is clicked, then a brand search](demo.gif)

## Architecture

![Architecture: web page, API, recommender, keyword and meaning search with FAISS, training, tests](architecture.png)

## The project in one minute

| Item | In short |
|---|---|
| **Problem** | Customers who don't find a similar product leave the shop and try another app |
| **Data** | 70,000 shop products -> 64,987 after removing repeats. The model reads only name, main category and sub category |
| **Keyword search** | TF-IDF: finds products with the **same words**. Best for brands and models ("fastrack sunglasses") |
| **Meaning search** | FastText, trained on our product names: finds the **same kind** of product (fridge = refrigerator) |
| **FAISS** | Keeps the numbers of all products and finds the closest ones fast. It learns nothing |
| **Hybrid score** | 25% keyword + 75% meaning. The best of 5 weights I tested |
| **Result** | Precision@5 **0.87** on 46 typed searches and **0.81** on 160 clicks: about 4 of 5 products are right |
| **App** | FastAPI + one web page. A clicked product answers in about 27 ms |
| **Tests** | 57 pytest tests: 56 pass, 1 is a documented known mistake |

## How it works

```
BUILD (python main.py)
  products.csv
    -> process_dataset.py   drop repeats, repair picture links, clean words, every word only once
    -> train.py             TF-IDF + FastText + FAISS index -> models/

SEARCH (uvicorn)
  typed text  -> clean words -> fix typos -> one vector (the average of the word vectors)
  clicked ID  -> take the saved words and the saved vector
    1. TF-IDF brings its best 100, FAISS brings its best 100
    2. every product gets both scores -> 0.25 x keyword + 0.75 x meaning
    3. rule: never show the same name twice, never show the clicked product
    4. best 5 -> JSON
```

## Key decisions

| I saw | I did | Result |
|---|---|---|
| The standard stop word list removes "top", "back" and "full". In a shop, these words name the product ("Women Top", "back cover") | Kept 8 shop words | "women top" finds tops |
| Sellers repeat words to be found more often: "Shirt for Men, Shirts for Men, Shirt" | Kept every word only once | Together with the new weight: 0.75 -> **0.87** on typed searches |
| Meaning search alone loses brands, keyword search alone misses similar words | Tested 5 weights with an answer key | 25% keyword is good on every kind of search |
| Product names have typos too, so a typo can be a "known" word | Correct only into words that at least 5 products use | 1.00 on typo searches |
| One third of the picture links did not open | One rule cuts out the old part of the link | 21,579 links repaired |

**Precision@5 for each keyword weight (the rest is the meaning weight):**

| Search | 100% | 50% | **25%** | 0% | Tests |
|---|---|---|---|---|---|
| Kind of product ("jeans") | 0.80 | 0.82 | **0.88** | 0.88 | 16 |
| Brand or model ("voltas split ac") | 0.72 | 0.79 | **0.83** | 0.68 | 20 |
| Accessory ("laptop bag") | 0.88 | 0.88 | **0.92** | 1.00 | 5 |
| Typo ("moblie cover") | 0.96 | 0.96 | **1.00** | 0.96 | 5 |
| **All typed** | 0.79 | 0.83 | **0.87** | 0.81 | 46 |
| **Clicked product** | 0.78 | 0.80 | **0.81** | 0.82 | 160 |

I chose the weight with these same searches, so expect slightly lower numbers in real use.

## Run it

Setup (one `.venv` for all projects) is in the [main README](../README.md). The products are not in the repository. They
come from the public [Amazon Products Dataset](https://www.kaggle.com/datasets/lokeshparab/amazon-products-dataset) by
Lokesh Parab (CC BY-NC 4.0); I used 70,000 rows. Save your CSV in `data/raw/` and set its name in `config.py`
(`RAW_DATA_PATH`). For another shop's catalogue, change the column names there too.

```powershell
python main.py                      # clean the products, train both models, build the FAISS index
python -m src.models.evaluate       # Precision@5 for the 5 weights
uvicorn src.api.app:app             # web page: http://127.0.0.1:8000   API docs: /docs
python -m pytest                    # 56 passed, 1 xfailed   (fast ones only: -m unit)
```

| Request | Answer |
|---|---|
| `POST /search` with `{"text": "moblie cover"}` | 200, `searched_for: "mobile cover"`, 5 products |
| `POST /search` with `{"text": "   "}` | 422 from Pydantic: a fixed rule |
| `GET /products/0/similar?top_k=10` | 200, 10 products similar to product 0 |
| `GET /products/-1/similar` | 404 from our code: only our data knows which products exist |

## Where to look in the code

| File | What it does |
|---|---|
| `config.py` | All settings: weight, spelling rule, shop words, limits |
| `src/data/process_dataset.py` | Cleans the products and repairs the picture links |
| `src/features/vector_index.py` | FAISS: build the index, find the closest products |
| `src/models/recommender.py` | `rank_products()` = hybrid score, `pick_products()` = the rule. The heart of the project |
| `src/models/answer_key.py`, `evaluate.py` | The 46 searches with their right words, and Precision@5 |
| `src/api/app.py`, `frontend/` | API and web page |
| `tests/` | Unit, model (with a quality gate) and API tests |

## Limitations and next steps

1. **It knows words, not the sentence.** "Women Formal Shirt" brings men's formal shirts, because only one word is
   different. In 12 to 13% of the clicks, at least one product is for the other gender. A sentence model (Sentence-BERT)
   or a men / women rule would help.
2. **Similar is not the same as compatible.** An iPhone 6 cover brings covers for other phones.
3. **Accessories can win.** "samsung smart tv" brings remote controls, because their names repeat those same words.
4. **Every text gets 5 products,** even nonsense. The scores of good and bad searches are too close for a simple limit.
5. **Some typos stay,** for example "earings", because many product names have the same typo. This is the known mistake
   in the tests.
6. **FAISS is not really needed for 65,000 products:** NumPy is almost as fast. It pays off with millions.

**Tech:** Python 3.11, pandas, scikit-learn, gensim, FAISS, FastAPI, Pydantic, HTML/CSS/JavaScript, pytest.
