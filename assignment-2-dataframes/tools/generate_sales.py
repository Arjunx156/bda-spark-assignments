"""Writes the synthetic retail dataset for Assignment 2.

Seeded, so every run produces the same file. About 1.5% of rows are damaged on
purpose (blanks, bad numbers, impossible dates, typos, duplicates) so the
analysis has real missing and invalid values to find.

Run: python assignment-2-dataframes/tools/generate_sales.py
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 2026
ROWS = 5000
DUPLICATES = 12
OUT = Path(__file__).resolve().parent.parent / "data" / "sales_transactions.csv"

# category -> [(product, list price in rupees)], with the usual quantity range per bill
CATALOGUE = {
    "Electronics": [
        ("Smartphone", 18999),
        ("Laptop", 54990),
        ("LED Television", 32990),
        ("Smartwatch", 4999),
        ("Wireless Earbuds", 1999),
        ("Bluetooth Speaker", 2499),
    ],
    "Home & Kitchen": [
        ("Water Purifier", 12999),
        ("Air Fryer", 6499),
        ("Mixer Grinder", 3299),
        ("Pressure Cooker", 1899),
        ("Non-stick Cookware Set", 2299),
    ],
    "Clothing": [
        ("Silk Saree", 5499),
        ("Running Shoes", 2999),
        ("Denim Jeans", 1499),
        ("Cotton Kurta", 899),
        ("Formal Shirt", 1199),
    ],
    "Groceries": [
        ("Basmati Rice 5kg", 649),
        ("Filter Coffee 500g", 320),
        ("Sunflower Oil 1L", 165),
        ("Toor Dal 1kg", 170),
        ("Organic Honey 500g", 399),
    ],
    "Sports": [
        ("Cricket Bat", 2799),
        ("Dumbbell Set", 2499),
        ("Badminton Racket", 1299),
        ("Football", 999),
        ("Yoga Mat", 799),
    ],
}
QUANTITY = {"Electronics": (1, 3), "Home & Kitchen": (1, 3), "Clothing": (1, 5), "Groceries": (1, 12), "Sports": (1, 4)}
CATEGORY_SHARE = {"Groceries": 30, "Clothing": 22, "Electronics": 18, "Home & Kitchen": 16, "Sports": 14}

STORES = {"Bengaluru": 22, "Chennai": 20, "Mumbai": 20, "Hyderabad": 16, "Kochi": 12, "Coimbatore": 10}
# Regional taste: how much more often a store sells a category than the base share
STORE_BIAS = {
    "Bengaluru": {"Electronics": 1.5},
    "Mumbai": {"Electronics": 1.3, "Clothing": 1.1},
    "Chennai": {"Clothing": 1.3},
    "Kochi": {"Groceries": 1.2},
    "Coimbatore": {"Home & Kitchen": 1.4},
    "Hyderabad": {"Sports": 1.3},
}

START = date(2025, 1, 1)
DAYS = [START + timedelta(days=i) for i in range(365)]
# October and November carry the festive season, so they sell more
DAY_WEIGHTS = [1.5 if d.month in (10, 11) else 1.0 for d in DAYS]


def make_row(rng: random.Random) -> dict:
    store = rng.choices(list(STORES), weights=list(STORES.values()))[0]
    bias = STORE_BIAS.get(store, {})
    categories = list(CATEGORY_SHARE)
    weights = [CATEGORY_SHARE[c] * bias.get(c, 1.0) for c in categories]
    category = rng.choices(categories, weights=weights)[0]
    products = CATALOGUE[category]
    # cheaper products sell more often
    product, price = rng.choices(products, weights=[p**-0.5 for _, p in products])[0]
    low, high = QUANTITY[category]
    return {
        "product_name": product,
        "category": category,
        "store_location": store,
        "quantity_sold": rng.randint(low, high),
        "unit_price": round(price * rng.uniform(0.90, 1.03), 2),  # offers and small markups
        "transaction_date": rng.choices(DAYS, weights=DAY_WEIGHTS)[0].isoformat(),
    }


DAMAGE = [
    ("product_name", lambda r, rng: ""),
    ("store_location", lambda r, rng: ""),
    ("unit_price", lambda r, rng: ""),
    ("quantity_sold", lambda r, rng: ""),
    ("quantity_sold", lambda r, rng: -rng.randint(1, 3)),
    ("quantity_sold", lambda r, rng: 0),
    ("unit_price", lambda r, rng: "N/A"),
    ("transaction_date", lambda r, rng: rng.choice(["2025-02-30", "2025-13-05", "12/07/2025"])),
    ("category", lambda r, rng: r["category"].lower()),
]


def main() -> None:
    rng = random.Random(SEED)
    rows = sorted((make_row(rng) for _ in range(ROWS)), key=lambda r: r["transaction_date"])
    for i, row in enumerate(rows, start=1):
        row["transaction_id"] = f"TXN{100000 + i}"

    for index in rng.sample(range(ROWS), k=ROWS * 15 // 1000):
        column, damage = rng.choice(DAMAGE)
        rows[index][column] = damage(rows[index], rng)

    for index in rng.sample(range(ROWS), k=DUPLICATES):
        rows.insert(rng.randrange(len(rows)), dict(rows[index]))

    fields = [
        "transaction_id",
        "product_name",
        "category",
        "store_location",
        "quantity_sold",
        "unit_price",
        "transaction_date",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
