"""
03_sample_clothing_reviews.py
=============================

Purpose
-------
Create a reproducible random sample of clothing reviews for
feature engineering and helpfulness prediction.

Input
-----
Clothing reviews extracted in the previous step.

Workflow
--------
1. Configure input/output files and sampling parameters.
2. Examine total reviews and helpful_vote distribution.
3. Sort reviews and randomly sample 500,000 without replacement.
4. Validate sample size and compare helpful_vote distributions.

Output
------
03_clothing_reviews_sample.parquet

Notes
-----
- Sampling unit is the individual review.
- Simple random sampling without replacement.
- Reviews are sorted before sampling.
- Random seed is fixed at 42.
- Single-threaded execution improves reproducibility.
- All original review columns are preserved.
- No stratification by helpful_vote.
- Original review dataset is not modified.
"""

#%% 
import duckdb
from pathlib import Path


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
INPUT_REVIEWS = "02_clothing_reviews.parquet"  # Update if needed
OUTPUT_SAMPLE = "03_clothing_reviews_sample.parquet"

SAMPLE_SIZE = 500_000
RANDOM_SEED = 42

if not Path(INPUT_REVIEWS).exists():
    raise FileNotFoundError(INPUT_REVIEWS)

con = duckdb.connect()

con.execute("SET threads = 1")
con.execute("SET memory_limit = '12GB'")

input_path = INPUT_REVIEWS.replace("'", "''")
output_path = OUTPUT_SAMPLE.replace("'", "''")

con.execute(f"""
    CREATE VIEW reviews AS
    SELECT *
    FROM read_parquet('{input_path}')
""")

#%% 
# --------------------------------------------------
# 2. Examine full dataset
# --------------------------------------------------
def helpful_distribution(source):

    return con.execute(f"""
        SELECT
            COUNT(*) AS total_reviews,

            COUNT(*) FILTER (
                WHERE helpful_vote IS NULL
            ) AS missing_votes,

            COUNT(*) FILTER (
                WHERE helpful_vote = 0
            ) AS zero_votes,

            COUNT(*) FILTER (
                WHERE helpful_vote > 0
            ) AS positive_votes,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE helpful_vote = 0
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS pct_zero,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE helpful_vote > 0
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS pct_positive,

            ROUND(AVG(helpful_vote), 2) AS mean_votes,

            MAX(helpful_vote) AS max_votes,

            approx_quantile(
                helpful_vote,
                [0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
            ) AS percentiles

        FROM {source}
    """).df()


full_summary = helpful_distribution("reviews")

total_reviews = int(full_summary["total_reviews"].iloc[0])

print("\nFull Dataset Helpful Vote Distribution:")
print(full_summary.to_string(index=False))


#%% 
# --------------------------------------------------
# 3. Sort and randomly sample reviews. and a unique review_id is assigned to each sampled review.
# --------------------------------------------------
n_sample = min(SAMPLE_SIZE, total_reviews)

print(f"\nSampling {n_sample:,} of {total_reviews:,} reviews...")

con.execute(f"""
    COPY (
        SELECT
            ROW_NUMBER() OVER () AS review_id,
            *
        FROM (
            SELECT *
            FROM (
                SELECT *
                FROM reviews
                ORDER BY
                    parent_asin,
                    user_id,
                    timestamp,
                    asin
            )
            USING SAMPLE reservoir({n_sample} ROWS)
            REPEATABLE ({RANDOM_SEED})
        )
    )
    TO '{output_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

print(f"Saved: {OUTPUT_SAMPLE}")


#%% 
# --------------------------------------------------
# 4. Validate sample
# --------------------------------------------------
con.execute(f"""
    CREATE VIEW sample AS
    SELECT *
    FROM read_parquet('{output_path}')
""")

sample_summary = helpful_distribution("sample")

actual_sample = int(sample_summary["total_reviews"].iloc[0])

if actual_sample != n_sample:
    raise ValueError(
        f"Expected {n_sample:,} reviews, "
        f"but obtained {actual_sample:,}."
    )

comparison = con.execute("""
    SELECT
        'Full' AS dataset,
        COUNT(*) AS total,
        COUNT(*) FILTER (WHERE helpful_vote = 0) AS zero,
        COUNT(*) FILTER (WHERE helpful_vote > 0) AS positive,
        COUNT(*) FILTER (WHERE helpful_vote IS NULL) AS missing
    FROM reviews

    UNION ALL

    SELECT
        'Sample' AS dataset,
        COUNT(*) AS total,
        COUNT(*) FILTER (WHERE helpful_vote = 0) AS zero,
        COUNT(*) FILTER (WHERE helpful_vote > 0) AS positive,
        COUNT(*) FILTER (WHERE helpful_vote IS NULL) AS missing
    FROM sample
""").df()

for col in ["zero", "positive", "missing"]:
    comparison[f"pct_{col}"] = (
        comparison[col] / comparison["total"] * 100
    ).round(2)

print("\nSample Helpful Vote Distribution:")
print(sample_summary.to_string(index=False))

print("\nFull vs Sample Comparison:")
print(comparison.to_string(index=False))

print(f"\nSample rate: {actual_sample / total_reviews:.2%}")

con.close()

print("\nSampling completed successfully.")
# %%
