# %%
"""
Amazon Reviews 2023: Clothing Review Extraction

Objective:
Extract all reviews associated with products classified as clothing.

Workflow:
1. Setup input files and output path
2. Inspect available review columns and data types
3. Select columns and extract clothing reviews in Parquet batches
4. Verify extracted review counts and report processing time

Input:
    RawFiles/Clothing_Shoes_and_Jewelry.jsonl
    01_clothing_products.db

Output:
    02_clothing_reviews.parquet

Notes:
- Extracts all matching reviews, not a random sample.
- Raw data and Script 01 outputs are never modified.
- Reviews are processed in batches to limit RAM usage.
"""

# %% 1. Setup input files and output path

from pathlib import Path
import json
import sqlite3
import time

import pandas as pd 
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path.cwd()
print("Base path:", BASE) 

REVIEW_FILE = BASE / "RawFiles/Clothing_Shoes_and_Jewelry.jsonl"
DB_FILE = BASE / "01_clothing_products.db"
OUTPUT_FILE = BASE / "02_clothing_reviews.parquet"

BATCH_SIZE = 10_000

for path in [REVIEW_FILE, DB_FILE]:
    if not path.exists():
        raise FileNotFoundError(path)


# %% 2. Inspect available review columns and data types

with open(REVIEW_FILE, encoding="utf-8") as f:
    first_review = json.loads(next(f))

print("Available review columns:\n")

for column, value in first_review.items():
    print(f"{column}: {type(value).__name__}")

"""
Available review columns:

rating: float
title: str
text: str
images: list
asin: str
parent_asin: str
user_id: str
timestamp: int
helpful_vote: int
verified_purchase: bool
"""

#%% 
import json

with open(REVIEW_FILE, encoding="utf-8") as f:
    for line in f:
        review = json.loads(line)

        if review.get("images"):
            print(review["images"])
            break


# %% 3. Select columns and extract clothing reviews in Parquet batches

# Update this list after inspecting Step 2.
COLUMNS = [
    "parent_asin",
    "user_id",
    "rating",
    "title",
    "images",
    "asin", 
    "text",
    "timestamp",
    "verified_purchase",
    "helpful_vote"
]

# Fixed schema for selected columns.
schema = pa.schema([
    ("parent_asin", pa.string()),
    ("user_id", pa.string()),
    ("rating", pa.float64()),
    ("title", pa.string()),
    ("images", pa.list_(
      pa.struct([
        ("small_image_url", pa.string()),
        ("medium_image_url", pa.string()),
        ("large_image_url", pa.string()),
        ("attachment_type", pa.string())
       ])
    )),
    ("asin", pa.string()),
    ("text", pa.string()),
    ("timestamp", pa.int64()),
    ("verified_purchase", pa.bool_()),
    ("helpful_vote", pa.int64())
])


start = time.perf_counter()

conn = sqlite3.connect(DB_FILE)
cursor = conn.cursor()

writer = pq.ParquetWriter(
    OUTPUT_FILE,
    schema,
    compression="snappy"
)

batch = []
total = 0
matched = 0

with open(REVIEW_FILE, encoding="utf-8") as f:

    for line in f:
        if not line.strip():
            continue

        review = json.loads(line)
        total += 1

        asin = review.get("parent_asin")

        if cursor.execute(
            "SELECT 1 FROM clothing WHERE parent_asin = ?",
            (asin,)
        ).fetchone():

            batch.append({
                col: review.get(col)
                for col in COLUMNS
            })

            matched += 1

        if len(batch) >= BATCH_SIZE:
            writer.write_table(
                pa.Table.from_pylist(batch, schema=schema)
            )
            batch.clear()

        if total % 1_000_000 == 0:
            print(
                f"Processed: {total:,} | "
                f"Matched: {matched:,}",
                flush=True
            )

if batch:
    writer.write_table(
        pa.Table.from_pylist(batch, schema=schema)
    )

writer.close()
conn.close()


# %% 4. Verify extracted review counts and report processing time

import pandas as pd

parquet = pq.ParquetFile(OUTPUT_FILE)
saved = parquet.metadata.num_rows

print("\nExtraction summary")
print("Total reviews processed:", f"{total:,}")
print("Clothing reviews extracted:", f"{matched:,}")
print("Parquet records saved:", f"{saved:,}")
print(f"Processing time: {(time.perf_counter() - start)/60:.1f} minutes")

assert saved == matched, "Mismatch between extracted and saved reviews!"

# Distribution of helpful votes
helpful = pd.read_parquet(
    OUTPUT_FILE,
    columns=["helpful_vote"]
)["helpful_vote"]

print("\nHelpful vote distribution:")
print(
    helpful.describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    )
)

print("\nPercentage with zero helpful votes:")
print(f"{(helpful == 0).mean() * 100:.2f}%")


#%% 

# Distribution of helpful votes
reviews = pd.read_parquet(OUTPUT_FILE)
print(reviews.head()) 
# %%
