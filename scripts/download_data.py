"""Download the June 2022 Citi Bike trips into data/raw/ (Citi Bike Data License Agreement)."""
from pathlib import Path

from bikeflow.data import SOURCE_URL, download

if __name__ == "__main__":
    files = download(Path(__file__).resolve().parents[1] / "data" / "raw")
    print(f"Source: {SOURCE_URL}")
    for f in files:
        print("  ->", f)
