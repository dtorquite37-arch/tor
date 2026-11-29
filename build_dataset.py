"""Parse every PDF in data/raw_pdfs/ into data/sf_prices_all.csv.

Run:  python build_dataset.py
Blank rows (commodity not available that day) are kept with available=False
so that availability can be analysed in the dashboard.
"""
from pathlib import Path

import pandas as pd

from src.cleaning import standardize
from src.parse_pdfs import parse_pdf, validate

ROOT = Path(__file__).parent
files = sorted((ROOT / "data" / "raw_pdfs").glob("*.pdf"))
if not files:
    raise SystemExit("No PDFs found in data/raw_pdfs/. Put the Bantay Presyo PDFs there first.")

frames = []
for f in files:
    try:
        frames.append(parse_pdf(str(f)))
        print("parsed", f.name)
    except Exception as e:  # keep going, report at the end
        print("FAILED", f.name, "->", e)

df = standardize(pd.concat(frames, ignore_index=True))
df = df[df["date"].notna()]
before = len(df)
df = df.drop_duplicates(["date", "commodity_key"], keep="last")
print(f"dropped {before - len(df)} duplicate rows (same date + commodity)")
validate(df)
df.to_csv(ROOT / "data" / "sf_prices_all.csv", index=False)
print("saved -> data/sf_prices_all.csv |", df["date"].nunique(), "distinct dates")
