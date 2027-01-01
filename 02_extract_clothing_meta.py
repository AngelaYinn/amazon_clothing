
"""
02_extract_clothing_meta.py
===========================

Purpose
-------
Extract complete product metadata for products classified as clothing
in Step 01 of the Amazon Reviews 2023 data preparation workflow.

The Step 01 output contains selected product information used for
clothing classification. This script retrieves all available original
metadata fields for those products.

Input Files
-----------
1. 01_clothing_metadata.parquet
   - Output from Step 01.
   - Contains parent_asin values for classified clothing products.

2. RawFiles/meta_Clothing_Shoes_and_Jewelry.jsonl
   - Original product metadata from Amazon Reviews 2023.
   - Contains product attributes such as title, categories,
     description, features, price, images, and details.

Workflow
--------
1. Load clothing product IDs from Step 01.
2. Read the original metadata JSONL file in chunks.
3. Keep records whose parent_asin matches a classified clothing product.
4. Combine matching records into a DataFrame.
5. Report total records, unique product IDs, and duplicate IDs.
6. Display available metadata columns and sample records.
7. Save the filtered metadata as a Parquet file.

Output File
-----------
02_clothing_metadata_full.parquet

Contains all available original metadata fields for products
classified as clothing.

Notes
-----
- The original JSONL file is read in chunks to reduce memory usage.
- Only matching records are retained in memory.
- All original metadata columns are preserved.
- Duplicate parent_asin records are reported but not removed.
- The output can later be joined with clothing reviews using parent_asin.
"""


#%% 
import pandas as pd

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------
CLOTHING_FILE = "01_clothing_metadata.parquet"
RAW_META_FILE = "RawFiles/meta_Clothing_Shoes_and_Jewelry.jsonl"
OUTPUT_FILE = "02_clothing_metadata_full.parquet"


# --------------------------------------------------
# 2. Load classified clothing product IDs
# --------------------------------------------------
clothing = pd.read_parquet(
    CLOTHING_FILE,
    columns=["parent_asin"]
)

clothing_ids = set(clothing["parent_asin"].dropna())

print(f"Clothing product IDs: {len(clothing_ids):,}")


# --------------------------------------------------
# 3. Read raw metadata in chunks
# --------------------------------------------------
chunks = []

for chunk in pd.read_json(
    RAW_META_FILE,
    lines=True,
    chunksize=100_000
):
    # Keep only classified clothing products
    filtered = chunk[
        chunk["parent_asin"].isin(clothing_ids)
    ]

    if not filtered.empty:
        chunks.append(filtered)


# --------------------------------------------------
# 4. Combine filtered records
# --------------------------------------------------
df = pd.concat(chunks, ignore_index=True)

print(f"Filtered metadata rows: {len(df):,}")
print(f"Unique parent_asin: {df['parent_asin'].nunique():,}")
print(f"Duplicate parent_asin: {df['parent_asin'].duplicated().sum():,}")


# --------------------------------------------------
# 5. Inspect columns
# --------------------------------------------------
print("\nColumns:")
print(df.columns.tolist())

# ['parent_asin', 'main_category', 'title', 'average_rating', 'rating_number', 'features', 'description', 'price',
#  'images', 'videos', 'store', 'categories', 'details', 'bought_together', 'subtitle', 'author']


print("\nFirst 5 rows:")
print(df.head())

#%% 
df.head(100).to_excel("02_clothing_metadata_head100.xlsx", index=False) 

#%%  
# --------------------------------------------------
# 6. Save full clothing metadata
# --------------------------------------------------

import gc

# Release intermediate objects
del chunks
gc.collect()

# Normalize price
df["price"] = df["price"].astype("string")

# Save with reduced memory overhead
df.to_parquet(
    OUTPUT_FILE,
    engine="pyarrow",
    compression=None,
    index=False,
    row_group_size=10_000
)

print(f"Saved: {OUTPUT_FILE}")
# %%
