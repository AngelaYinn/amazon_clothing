# %%
"""
Amazon Reviews 2023: Clothing Metadata Identification

Objective:
Identify clothing products while excluding shoes,
jewelry, and non-clothing accessories.

Workflow:
1. Setup
2. Define clothing classification rules
3. Create manual validation sample
4. Evaluate classification
5. Extract all clothing metadata
6. Dedup the parquet file  

Input:
    RawFiles/meta_Clothing_Shoes_and_Jewelry.jsonl

Output:
    01_clothing_validation.csv
    01_clothing_validation_labeled.csv
    01_clothing_classification_errors.csv
    01_clothing_metadata.parquet
    01_clothing_products.db

Classification:
1. Require the parent category "Clothing, Shoes & Jewelry".
2. Exclude products matching EXCLUDE keywords.
3. Include remaining products matching INCLUDE keywords.

Raw files are never modified.
"""

# %% 1. Setup

from pathlib import Path
import json
import re
import random
import sqlite3
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.metrics import classification_report

SEED = 42
N_SAMPLE = 10_000
N_VALIDATION = 100
BATCH_SIZE = 5_000

BASE = Path.cwd()

META_FILE = BASE / "RawFiles/meta_Clothing_Shoes_and_Jewelry.jsonl"

VALIDATION_FILE = BASE / "01_clothing_validation.csv"
LABELED_FILE = BASE / "01_clothing_validation_labeled.csv"
ERROR_FILE = BASE / "01_clothing_classification_errors.csv"
PARQUET_FILE = BASE / "01_clothing_metadata.parquet"
DB_FILE = BASE / "01_clothing_products.db"

if not META_FILE.exists():
    raise FileNotFoundError(META_FILE)


def read_metadata():
    """Read raw metadata one record at a time."""
    with open(META_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sample_records(records, n):
    """Uniformly sample n records using reservoir sampling."""
    rng = random.Random(SEED)
    sample = []

    for i, record in enumerate(records):
        if i < n:
            sample.append(record)
        else:
            j = rng.randint(0, i)
            if j < n:
                sample[j] = record

    return sample


# %% 2. Define clothing classification rules

# Use singular keywords where possible.
# The matching function also recognizes regular plurals
# by allowing an optional "s" at the end of each keyword.
# Irregular plurals are included explicitly when necessary.

# Include wearable and textile garments.
# Regular plurals are handled by matches() using an optional "s".

INCLUDE = [
    # Shirts and tops
    "shirt", "t-shirt", "blouse", "top", "tank top",

    # Dresses and bottoms
    "dress", "dresses", "pants", "jeans", "skirt",
    "shorts", "skort", "leggings",

    # Outerwear
    "sweater", "cardigan", "jacket", "coat",
    "hoodie", "hoodies", "sweatshirt",
    "blazer", "trench coat", "anorak", "parka",
    "tracksuit", "sweatsuit",  
    # Formalwear
    "suit", "tuxedo", "vest",

    # Sleepwear
    "pajamas", "sleepwear", "robe", "nightgown",

    # Underwear and lingerie
    "underwear", "bra", "bralette", "panties",
    "briefs", "boxers", "undershirt",
    "lingerie", "shapewear",

    # Swimwear
    "swimwear", "swimsuit", "bikini",
    "swim trunks", "rash guard",

    # Other garments
    "socks", "tights", 

    # One-piece garments
    "jumpsuit", "romper", "onesie", "overall",
    "bodysuit", "teddy", "teddies",

    "uniform", "workwear", "military", "jersey"   
]

EXCLUDE = [
    # Footwear
    "shoe", "sneaker", "boot", "sandal", "slipper",

    # Jewelry
    "jewelry", "necklace", "earring", "bracelet",
    "ring", "watch",

    # Accessories
    "handbag", "purse", "wallet", "belt",
    "sunglasses"
]



def matches(text, keywords):
    # Match whole words, including regular plurals.
    # Example: "shirt" matches "shirt" and "shirts".
    return any(
        re.search(rf"\b{re.escape(word)}s?\b", text)
        for word in keywords
    )


def is_clothing(product):
    categories = product.get("categories") or []

    if not isinstance(categories, list):
        return False

    categories = [str(c).strip().lower() for c in categories]

    # 1. Require the shared parent category.
    parent = "clothing, shoes & jewelry"

    if parent not in categories:
        return False

    # Remove the parent category before keyword matching.
    specific = [c for c in categories if c != parent]
    text = " ".join(specific)

    # 2. Exclude shoes, jewelry, and accessories.
    if matches(text, EXCLUDE):
        return False

    # 3. Require a garment-related keyword.
    if matches(text, INCLUDE):
        return True

    # 4. If categories are insufficient, check the product title.
    title = str(product.get("title") or "").lower()

    return matches(title, INCLUDE)


# %% 3. Create manual validation sample

start = time.perf_counter()

# Sample metadata without loading the entire file into memory.
sample = sample_records(read_metadata(), N_SAMPLE)

df = pd.DataFrame([
    {
        "parent_asin": p.get("parent_asin"),
        "title": p.get("title"),
        "categories": p.get("categories"),
        "is_clothing": is_clothing(p)
    }
    for p in sample
]).drop_duplicates("parent_asin")

positive = df[df["is_clothing"]]
negative = df[~df["is_clothing"]]

if min(len(positive), len(negative)) < N_VALIDATION:
    raise ValueError("Not enough products in one predicted class.")

validation = pd.concat([
    positive.sample(N_VALIDATION, random_state=SEED),
    negative.sample(N_VALIDATION, random_state=SEED)
]).sample(frac=1, random_state=SEED)

validation["manual_label"] = pd.NA

if not VALIDATION_FILE.exists():
    validation.to_csv(VALIDATION_FILE, index=False)

print(f"Validation file: {VALIDATION_FILE}")
print(f"Sampling time: {(time.perf_counter() - start)/60:.1f} min")


# %% 4. Evaluate classification

"""
Manually label 01_clothing_validation.csv:

1 = Clothing
0 = Non-clothing

Save as 01_clothing_validation_labeled.csv.
"""

if not LABELED_FILE.exists():
    raise FileNotFoundError(
        "Complete manual labeling before continuing."
    )

labels = pd.read_csv(LABELED_FILE)
predictions = pd.read_csv(VALIDATION_FILE)

labels = labels.drop(columns="is_clothing", errors="ignore")
labels = labels.merge(
    predictions[["parent_asin", "is_clothing"]],
    on="parent_asin",
    validate="one_to_one"
)

labels["manual_label"] = pd.to_numeric(
    labels["manual_label"], errors="coerce"
)

labels = labels[labels["manual_label"].isin([0, 1])].copy()

if labels.empty:
    raise ValueError("No valid manual labels found.")

y_true = labels["manual_label"].astype(int)
y_pred = labels["is_clothing"].astype(int)

print(classification_report(y_true, y_pred, zero_division=0))

errors = labels[y_true != y_pred]
errors.to_csv(ERROR_FILE, index=False)


# %% 5. Extract all clothing metadata

"""
Review classification errors before running this stage.

If you revise the classification rules, evaluate the final
version on a separate held-out validation sample.
"""

CLASSIFIER_FINALIZED = True

if not CLASSIFIER_FINALIZED:
    raise RuntimeError("Finalize clothing classification first.")

start = time.perf_counter()

# Define a consistent schema for extracted metadata.
schema = pa.schema([
    ("parent_asin", pa.string()),
    ("title", pa.string()),
    ("categories", pa.list_(pa.string()))
])

# Rebuild derived outputs.
if DB_FILE.exists():
    DB_FILE.unlink()

conn = sqlite3.connect(DB_FILE)
conn.execute("CREATE TABLE clothing (parent_asin TEXT PRIMARY KEY)")

writer = pq.ParquetWriter(PARQUET_FILE, schema, compression="snappy")
batch = []

for i, product in enumerate(read_metadata(), 1):

    if is_clothing(product) and product.get("parent_asin"):
        batch.append({
            "parent_asin": str(product["parent_asin"]),
            "title": str(product.get("title") or ""),
            "categories": [
                str(c) for c in (product.get("categories") or [])
            ]
        })

    if len(batch) >= BATCH_SIZE:
        writer.write_table(pa.Table.from_pylist(batch, schema=schema))

        conn.executemany(
            "INSERT OR IGNORE INTO clothing VALUES (?)",
            [(p["parent_asin"],) for p in batch]
        )
        conn.commit()
        batch.clear()

    if i % 100_000 == 0:
        print(f"Processed {i:,} products", flush=True)

if batch:
    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    conn.executemany(
        "INSERT OR IGNORE INTO clothing VALUES (?)",
        [(p["parent_asin"],) for p in batch]
    )
    conn.commit()

writer.close()
conn.close()

print(f"Completed in {(time.perf_counter() - start)/60:.1f} minutes")
print("Metadata saved:", PARQUET_FILE)
print("Product IDs saved:", DB_FILE)


# %% 6. Deduplicate clothing metadata

start = time.perf_counter()

DEDUP_FILE = BASE / "01_clothing_metadata_dedup.parquet"

# Load extracted clothing metadata
df = pd.read_parquet(PARQUET_FILE)

# Check duplicates
print("Total records:", len(df))
print("Unique products:", df["parent_asin"].nunique())
print("Duplicate records:", df["parent_asin"].duplicated().sum())

# Examine conflicting metadata among duplicate IDs
duplicates = df[df.duplicated("parent_asin", keep=False)]

if not duplicates.empty:
    print("\nExample duplicate products:")
    print(
        duplicates[
            ["parent_asin", "title", "categories"]
        ].head(20)
    )

# Keep the first record for each parent_asin
df_dedup = df.drop_duplicates(
    subset="parent_asin",
    keep="first"
)

# Save deduplicated metadata
df_dedup.to_parquet(
    DEDUP_FILE,
    index=False
)

print("\nDeduplicated records:", len(df_dedup))
print("Saved:", DEDUP_FILE)

print(
    f"Time: {(time.perf_counter() - start)/60:.2f} minutes"
)
# %%
