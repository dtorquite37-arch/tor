"""Standardise parsed Bantay Presyo rows (names, keys, flags)."""
import re

import pandas as pd

NON_FOOD = {
    "Livestock & Poultry Feeds", "Fertilizer", "Insecticide", "Herbicide",
    "Fungicide", "Molluscide", "Rodenticide",
}


def _tidy(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["group"] = df["group"].map(_tidy).str.title()
    df["commodity"] = df["commodity"].map(_tidy)
    df["specification"] = df["specification"].fillna("").map(_tidy)
    df["unit"] = df["unit"].fillna("").astype(str).str.lower()
    df["item"] = df["commodity"] + df["specification"].map(lambda s: f" ({s})" if s else "")
    df["commodity_key"] = (
        df["group"].map(_slug) + "__" + df["commodity"].map(_slug) + "__" + df["specification"].map(_slug)
    ).str.strip("_")
    for c in ["low", "high", "prevailing", "average"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["available"] = df["prevailing"].notna()
    df["is_food"] = ~df["group"].isin(NON_FOOD)
    return df.sort_values(["date", "group", "item"]).reset_index(drop=True)
