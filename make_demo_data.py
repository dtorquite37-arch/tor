"""Generate SYNTHETIC weekly data (104 weeks) so every dashboard module can be
previewed before the real historical records are collected.

!! These numbers are random simulations anchored on the real June 18, 2026 prices.
!! They are NOT findings and must never be reported as results.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import standardize

ROOT = Path(__file__).parent
base = pd.read_csv(ROOT / "data" / "sf_prices_all.csv", parse_dates=["date"])
base = base[base["is_food"]].copy()
rng = np.random.default_rng(42)

N = 104
dates = pd.date_range(end=pd.Timestamp("2026-06-18"), periods=N, freq="7D")
SIGMA = {"Lowland Vegetables": .07, "Highland Vegetables": .07, "Fruits": .04, "Spices": .06,
         "Fish": .03, "Legumes": .03, "Rootcrops": .04, "Poultry Eggs": .015,
         "Poultry Meat Products": .012, "Livestock Meat Products": .01,
         "Local Commercial Rice": .008, "Imported Commercial Rice": .008, "Corn": .01,
         "Other Basic Commodities": .01}
SEASONAL = {"Lowland Vegetables", "Highland Vegetables", "Fruits", "Spices"}
AVAIL = {"Lowland Vegetables": .9, "Highland Vegetables": .85, "Fruits": .85, "Spices": .9, "Fish": .8}


def rnd(x):
    return np.where(x >= 100, np.round(x / 5) * 5, np.where(x >= 20, np.round(x * 2) / 2, np.round(x * 4) / 4))


rows = []
for _, r in base.iterrows():
    g = r["group"]
    sig = SIGMA.get(g, .02)
    anchor = r["prevailing"] if pd.notna(r["prevailing"]) else None
    if anchor is None:
        anchor = {"Corn": 30, "Imported Commercial Rice": 55, "Local Commercial Rice": 50}.get(g, 80)
    fixed = pd.notna(r["low"]) and r["low"] == r["high"]
    if fixed:  # step-like prices (e.g. meats): rare jumps
        steps = rng.random(N) < .04
        x = np.cumsum(np.where(steps, rng.choice([-.08, -.05, .05, .08], N), 0.0))
    else:
        x = np.zeros(N)
        for t in range(1, N):
            x[t] = .8 * x[t - 1] + rng.normal(0, sig)
        if g in SEASONAL:
            x += 1.5 * sig * np.sin(2 * np.pi * np.arange(N) / 52 + rng.uniform(0, 6.28))
    x = x - x[-1]  # last week equals the real anchor price
    prev = rnd(anchor * np.exp(x))
    spread_hi = np.zeros(N) if fixed else rng.uniform(0, .25, N)
    spread_lo = np.zeros(N) if fixed else rng.uniform(0, .25, N)
    low, high = rnd(prev * (1 - spread_lo)), rnd(prev * (1 + spread_hi))
    low, high = np.minimum(low, prev), np.maximum(high, prev)
    avg = np.round((low + high + prev) / 3, 2)
    avail = rng.random(N) < AVAIL.get(g, .98)
    avail[-1] = pd.notna(r["prevailing"])
    for i, d in enumerate(dates):
        rows.append(dict(date=d, market=r["market"], municipality=r["municipality"], province=r["province"],
                         group=g, commodity=r["commodity"], specification=r["specification"], unit=r["unit"],
                         low=low[i] if avail[i] else np.nan, high=high[i] if avail[i] else np.nan,
                         prevailing=prev[i] if avail[i] else np.nan, average=avg[i] if avail[i] else np.nan,
                         source_file="SYNTHETIC_DEMO", is_synthetic=True))

df = standardize(pd.DataFrame(rows))
df.to_csv(ROOT / "data" / "demo_synthetic.csv", index=False)
print("saved demo_synthetic.csv", df.shape, "| weeks:", df["date"].nunique())
