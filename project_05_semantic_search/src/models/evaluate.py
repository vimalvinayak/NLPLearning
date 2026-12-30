"""Measure the three searches on the same questions: how many of the top 5 articles are right?"""
import pandas as pd

import config
from src.models.search_engine import METHODS, SearchEngine

# Every question with the categories that would really help this customer (our answer key)
QUESTIONS = {
    "plain": {
        "my money has not come back": ["Refunds"],
        "I want my cash returned for a broken item": ["Refunds"],
        "how long until I get reimbursed": ["Refunds"],
        "where is my parcel": ["Shipping", "Orders"],
        "the courier never arrived": ["Shipping"],
        "send my package to another house": ["Shipping", "Orders"],
        "I forgot my login details": ["Authentication"],
        "cannot sign in to my account": ["Authentication"],
        "fingerprint does not unlock the app": ["Authentication", "Mobile App"],
        "my card was declined at checkout": ["Payments"],
        "I was charged twice": ["Payments", "Refunds", "Subscriptions"],
        "pay with a different credit card": ["Payments"],
        "stop sending me emails": ["Notifications"],
        "I get too many alerts on my phone": ["Notifications", "Mobile App", "Security"],
        "someone hacked my account": ["Security"],
        "strange login from another country": ["Security", "Authentication"],
        "the app keeps closing by itself": ["Technical Support", "Mobile App"],
        "page is very slow to open": ["Website", "Technical Support"],
        "I no longer want the monthly plan": ["Subscriptions"],
        "switch to a cheaper plan": ["Subscriptions"],
        "change my photo": ["Profile Settings"],
        "I want to talk to a real person": ["Customer Support"],
        "close my account forever": ["Account Management", "Security", "Profile Settings"],
        "I bought the wrong size, cancel it": ["Orders", "Refunds"],
    },
    "exact": {
        "SSO": ["Authentication"],
        "2FA": ["Authentication"],
        "promo code": ["Notifications", "Profile Settings", "General FAQ"],
        "invoice": ["Website", "Subscriptions"],
        "widget": ["Mobile App"],
        "passcode": ["Security"],
        "dark mode": ["Mobile App"],
        "parcel": ["Shipping"],
    },
    "typo": {
        "pasword reset": ["Authentication"],
        "refnd status": ["Refunds"],
        "subscripton cancel": ["Subscriptions"],
        "shiping address": ["Shipping", "Orders", "Profile Settings"],
        "notificatons": ["Notifications"],
    },
}


# Precision@5: the share of the 5 articles that come from a right category. 1.0 = all five are right.
def precision_at_k(results: list[dict], right_categories: list[str]) -> float:
    correct = 0
    for result in results:
        if result["category"] in right_categories:
            correct += 1
    return correct / config.TOP_K


# Asks every question in all three ways. Gives one row per question, one column per search.
def score_questions(engine: SearchEngine) -> pd.DataFrame:
    rows = []
    for kind, questions in QUESTIONS.items():
        for question, right_categories in questions.items():
            row = {"kind": kind, "question": question}
            for method in METHODS:
                # search() is in search_engine.py | in: question, method | out: list of the best articles
                results = engine.search(question, method)
                row[method] = precision_at_k(results, right_categories)
            rows.append(row)
    return pd.DataFrame(rows)


# Prints the average of each search, then the questions where hybrid search is not perfect.
def evaluate_search() -> None:
    scores = score_questions(SearchEngine())
    averages = scores.groupby("kind", sort=False)[METHODS].mean()
    averages.loc["ALL"] = scores[METHODS].mean()
    print(f"\nPrecision@{config.TOP_K} (1.0 = every article is right)")
    print(averages.round(2).to_string())

    weak_questions = scores[scores["hybrid"] < 1]
    print("\nQuestions where hybrid is not perfect:")
    print(weak_questions.to_string(index=False))


if __name__ == "__main__":
    evaluate_search()