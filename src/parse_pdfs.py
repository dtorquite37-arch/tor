"""
Parse DA Bantay Presyo "Retail Price of Selected Agri-Fishery Commodities" PDFs
(San Francisco Public Market, Agusan del Sur) into one tidy long-format CSV.

Usage:
    python parse_bantay_presyo.py "pdfs/*.pdf" -o sf_prices.csv

Output columns:
    date, market, municipality, province, group, commodity, specification,
    unit, low, high, prevailing, average, available, is_food, source_file
Blank rows in the PDF (commodity not available that day) are KEPT with
available=False and empty prices, so availability can be analysed later.
"""
import argparse
import glob
import re
from datetime import datetime

import pandas as pd
import pdfplumber

NON_FOOD_GROUPS = {
    "LIVESTOCK & POULTRY FEEDS", "FERTILIZER", "INSECTICIDE", "HERBICIDE",
    "FUNGICIDE", "MOLLUSCIDE", "RODENTICIDE",
}
PRICE_COLS = ["low", "high", "prevailing", "average"]


def clean(s):
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).replace("\n", " ")).strip()


def to_price(s):
    s = clean(s).replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_header(text):
    def grab(label):
        m = re.search(rf"{label}\s*:\s*(.+)", text)
        return clean(m.group(1)) if m else None

    raw_date = grab("Date of Monitoring")
    date = None
    if raw_date:
        for fmt in ("%B %d, %Y", "%B %d %Y", "%b %d, %Y"):
            try:
                date = datetime.strptime(raw_date, fmt).date()
                break
            except ValueError:
                pass
    return {
        "date": date,
        "market": grab("Market Monitored"),
        "municipality": grab(r"Municipality/City"),
        "province": grab("Province"),
    }


def parse_pdf(path):
    rows, meta, group = [], {}, None
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for r in table:
                    r = (list(r) + [None] * 8)[:8]
                    first = clean(r[0])
                    # title block (page 1, first row)
                    if first.startswith("Bantay Presyo"):
                        meta = parse_header(r[0])
                        continue
                    # column header row
                    if first == "Commodity Group":
                        continue
                    # group label (merged cell) - carry forward, also across pages
                    if first:
                        group = first
                    elif r[0] == "" and clean(r[1]).startswith("Whole Chicken"):
                        # label is split across the page break in the PDF export
                        group = "POULTRY MEAT PRODUCTS"
                    commodity, spec, unit = clean(r[1]), clean(r[2]), clean(r[3])
                    if not commodity:
                        continue
                    # some rows put the unit in the spec column too (e.g. "Chicken Breast | kg | kg")
                    if spec.lower() in {"kg", "l", "ml", "pc", "bag", "box", "gram", "liter"}:
                        spec = ""
                    prices = [to_price(x) for x in r[4:8]]
                    rows.append(
                        dict(
                            group=group, commodity=commodity, specification=spec,
                            unit=unit, **dict(zip(PRICE_COLS, prices)),
                        )
                    )
    df = pd.DataFrame(rows)
    for k, v in meta.items():
        df[k] = v
    df["available"] = df["prevailing"].notna()
    df["is_food"] = ~df["group"].isin(NON_FOOD_GROUPS)
    df["source_file"] = path.replace("\\", "/").split("/")[-1]
    return df


def validate(df):
    """Print basic sanity checks."""
    priced = df[df["available"]]
    print(f"rows: {len(df)} | priced: {len(priced)} | food priced: {int(priced['is_food'].sum())}")
    bad = priced[(priced.low > priced.prevailing) | (priced.prevailing > priced.high)
                 | (priced.average < priced.low) | (priced.average > priced.high)]
    print(f"rows failing low<=prevailing<=high / average within range: {len(bad)}")
    if len(bad):
        print(bad[["date", "group", "commodity", "low", "high", "prevailing", "average"]])
    dup = df.duplicated(["date", "group", "commodity", "specification"], keep=False)
    print(f"duplicate keys: {int(dup.sum())}")
    flat = priced[priced["is_food"] & (priced.low == priced.high)]
    print(f"food items with low == high (no within-day spread): {len(flat)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", help='glob of PDFs, e.g. "pdfs/*.pdf"')
    ap.add_argument("-o", "--out", default="sf_prices.csv")
    args = ap.parse_args()

    frames = [parse_pdf(p) for p in sorted(glob.glob(args.pattern))]
    df = pd.concat(frames, ignore_index=True)
    cols = ["date", "market", "municipality", "province", "group", "commodity",
            "specification", "unit", "low", "high", "prevailing", "average",
            "available", "is_food", "source_file"]
    df = df[cols].sort_values(["date", "group", "commodity"])
    df.to_csv(args.out, index=False)
    validate(df)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
