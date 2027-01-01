# %%
"""
Amazon Reviews 2023: Raw Data Download

Workflow:
1. Setup
2. Download raw metadata and reviews (one-time)
3. Report file sizes and timing

Raw files are saved in amazon/RawFiles.
No classification or data conversion is performed.
"""

# %% 1. Setup

from pathlib import Path
from huggingface_hub import hf_hub_download
import shutil
import time

start = time.perf_counter()

REPO = "McAuley-Lab/Amazon-Reviews-2023"

RAW_DIR = Path.cwd() / "RawFiles"
RAW_DIR.mkdir(exist_ok=True)

files = {
    "raw/meta_categories/meta_Clothing_Shoes_and_Jewelry.jsonl":
        "meta_Clothing_Shoes_and_Jewelry.jsonl",

    "raw/review_categories/Clothing_Shoes_and_Jewelry.jsonl":
        "Clothing_Shoes_and_Jewelry.jsonl"
}


# %% 2. Download raw metadata and reviews (one-time)

for remote, name in files.items():

    local = RAW_DIR / name
    t0 = time.perf_counter()

    if not local.exists():

        print(f"Downloading: {name}")

        cached = hf_hub_download(
            repo_id=REPO,
            filename=remote,
            repo_type="dataset"
        )

        # Copy to temporary file before renaming
        temp = RAW_DIR / (name + ".partial")
        shutil.copy2(cached, temp)
        temp.replace(local)

    else:
        print(f"Already downloaded: {name}")

    print(f"Time: {(time.perf_counter() - t0) / 60:.2f} min\n")


# %% 3. Report file sizes and timing

for name in files.values():
    path = RAW_DIR / name
    print(f"{name}: {path.stat().st_size / 1024**3:.2f} GiB")

print(f"\nTotal time: {(time.perf_counter() - start) / 60:.2f} min")