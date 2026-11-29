"""Data-mining functions: weekly panel, trend classification, forecasting, alerts."""
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

CLASSES = ["Falling", "Stable", "Rising"]
BASE_FEATURES = ["pct1", "pct2", "pct4", "roll_mean4_gap", "roll_std4", "range_pct", "month"]
FEATURE_LABELS = {
    "pct1": "Change vs last week", "pct2": "Change vs 2 weeks ago", "pct4": "Change vs 4 weeks ago",
    "roll_mean4_gap": "Gap to 4-week average", "roll_std4": "Recent volatility (4 wk)",
    "range_pct": "High-Low spread", "month": "Month",
}


# ----------------------------------------------------------------- panel
def priced(df):
    return df[df["available"] & df["is_food"]].copy()


def weekly_panel(df):
    d = priced(df).sort_values("date")
    d["week"] = d["date"].dt.to_period("W-SUN").dt.start_time
    return (d.groupby(["commodity_key", "week"])
              .agg(item=("item", "last"), group=("group", "last"), unit=("unit", "last"),
                   low=("low", "last"), high=("high", "last"),
                   prevailing=("prevailing", "last"), average=("average", "last"))
              .reset_index())


def complete_weeks(panel):
    if panel.empty:
        return panel
    weeks = pd.date_range(panel["week"].min(), panel["week"].max(), freq="W-MON")
    out = []
    for k, g in panel.groupby("commodity_key"):
        g = g.set_index("week").reindex(weeks)
        for c in ["item", "group", "unit"]:
            g[c] = g[c].ffill().bfill()
        g["commodity_key"] = k
        out.append(g.rename_axis("week").reset_index())
    return pd.concat(out, ignore_index=True)


def build_features(full, thr=0.05):
    f = full.sort_values(["commodity_key", "week"]).copy()
    gp = f.groupby("commodity_key")["prevailing"]
    f["pct1"] = f["prevailing"] / gp.shift(1) - 1
    f["pct2"] = f["prevailing"] / gp.shift(2) - 1
    f["pct4"] = f["prevailing"] / gp.shift(4) - 1
    f["roll_mean4_gap"] = f["prevailing"] / gp.transform(lambda s: s.rolling(4, min_periods=3).mean()) - 1
    f["roll_std4"] = f.groupby("commodity_key")["pct1"].transform(lambda s: s.rolling(4, min_periods=3).std())
    f["range_pct"] = (f["high"] - f["low"]) / f["prevailing"]
    f["month"] = f["week"].dt.month
    f["next_pct"] = gp.shift(-1) / f["prevailing"] - 1
    f["label"] = np.select([f["next_pct"] > thr, f["next_pct"] < -thr], ["Rising", "Falling"], "Stable")
    f.loc[f["next_pct"].isna(), "label"] = np.nan
    return f


# -------------------------------------------------------- classification
def run_classification(feat, test_frac=0.25):
    data = feat.dropna(subset=BASE_FEATURES + ["next_pct"]).reset_index(drop=True)
    n_weeks = data["week"].nunique()
    if n_weeks < 12 or len(data) < 80:
        return {"error": f"Need at least 12 weeks and 80 usable commodity-weeks to train. "
                         f"Found {n_weeks} weeks and {len(data)} rows."}
    X = pd.concat([data[BASE_FEATURES], pd.get_dummies(data["group"], prefix="grp", dtype=float)], axis=1)
    y = data["label"]
    uniq = np.sort(data["week"].unique())
    split_week = uniq[int(len(uniq) * (1 - test_frac))]
    tr, te = data["week"] < split_week, data["week"] >= split_week
    if y[tr].nunique() < 2 or te.sum() < 10:
        return {"error": "The training or test period does not contain enough variation yet."}

    models = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    rows, cms, fitted = [], {}, {}
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        p, r, f1, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(y[te], pred), "Precision (macro)": p,
                     "Recall (macro)": r, "F1 (macro)": f1})
        cms[name] = pd.DataFrame(confusion_matrix(y[te], pred, labels=CLASSES),
                                 index=[f"Actual {c}" for c in CLASSES], columns=[f"Pred {c}" for c in CLASSES])
        fitted[name] = m
    rf = fitted["Random Forest"]
    imp = pd.DataFrame({"Feature": X.columns, "Importance": rf.feature_importances_})
    imp["Feature"] = imp["Feature"].map(lambda c: FEATURE_LABELS.get(c, c.replace("grp_", "Group: ")))
    dist = pd.DataFrame({"Train": y[tr].value_counts(), "Test": y[te].value_counts()}).reindex(CLASSES).fillna(0).astype(int)
    return {
        "metrics": pd.DataFrame(rows).round(3), "cms": cms,
        "importance": imp.sort_values("Importance", ascending=False).head(12),
        "tree_rules": export_text(fitted["Decision Tree"], feature_names=list(X.columns)),
        "class_dist": dist, "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "split_week": pd.Timestamp(split_week),
    }


# ------------------------------------------------------------ forecasting
def get_series(full, key):
    s = full.loc[full["commodity_key"] == key].set_index("week")["prevailing"].sort_index()
    if not s.notna().any():
        return s.dropna()
    s = s.loc[s.first_valid_index(): s.last_valid_index()].interpolate(limit=4)
    if s.isna().any():
        s = s.loc[s.index > s[s.isna()].index.max()]
    return s.dropna()


def available_models():
    models = ["Naive", "Seasonal naive", "ARIMA(1,1,1)"]
    try:
        import prophet  # noqa: F401
        models.append("Prophet")
    except Exception:
        pass
    return models


def _forecast(model, train, steps):
    if model == "Naive":
        return np.repeat(train.iloc[-1], steps).astype(float)
    if model == "Seasonal naive":
        m = 52
        if len(train) < m:
            raise ValueError("needs 52+ weeks")
        return train.iloc[[-m + (i % m) for i in range(steps)]].values.astype(float)
    if model == "ARIMA(1,1,1)":
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(ARIMA(train.values, order=(1, 1, 1)).fit().forecast(steps), dtype=float)
    if model == "Prophet":
        from prophet import Prophet
        d = pd.DataFrame({"ds": train.index, "y": train.values})
        m = Prophet(yearly_seasonality=len(train) >= 100, weekly_seasonality=False, daily_seasonality=False)
        m.fit(d)
        fut = m.make_future_dataframe(periods=steps, freq="W-MON", include_history=False)
        return m.predict(fut)["yhat"].values
    raise ValueError(model)


def evaluate_forecasts(s, models, h=4, folds=3, min_train=20):
    """Rolling-origin evaluation: `folds` windows of `h` weeks, moving back from the end."""
    n, rows, last = len(s), [], None
    for k in range(folds, 0, -1):
        cut = n - h * k
        if cut < min_train:
            continue
        train, test = s.iloc[:cut], s.iloc[cut:cut + h]
        preds = {}
        for m in models:
            try:
                preds[m] = _forecast(m, train, len(test))
            except Exception:
                continue
        for m, p in preds.items():
            err = test.values - p
            rows.append({"model": m, "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
                         "MAPE": np.mean(np.abs(err / test.values)) * 100})
        last = pd.DataFrame({"actual": test.values, **preds}, index=test.index)
    if not rows:
        return None
    met = pd.DataFrame(rows).groupby("model")[["MAE", "RMSE", "MAPE"]].mean().sort_values("RMSE").reset_index()
    return {"metrics": met.round(2), "test_pred": last}


def final_forecast(s, model, h):
    vals = _forecast(model, s, h)
    idx = pd.date_range(s.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="W-MON")
    return pd.Series(vals, index=idx)


def priority_keys(full, min_obs=26):
    if full.empty:
        return []
    obs = full.dropna(subset=["prevailing"]).groupby("commodity_key").size()
    items = full.drop_duplicates("commodity_key").set_index("commodity_key")
    keys = []
    for kw in ["Regular Milled", "Other Special Rice", "Tomato", "Red Onion", "Tilapia"]:
        for k, row in items.iterrows():
            if kw.lower() in row["item"].lower() and obs.get(k, 0) >= min_obs and k not in keys \
                    and "imported" not in row["item"].lower() and "imported" not in row["group"].lower():
                keys.append(k)
                break
    return keys


def forecast_pct_all(full, h=4, min_obs=26):
    """ARIMA forecast (h weeks ahead) as % change vs last observed price, per commodity."""
    out = {}
    obs = full.dropna(subset=["prevailing"]).groupby("commodity_key").size()
    for k in obs[obs >= min_obs].index:
        s = get_series(full, k)
        if len(s) < min_obs:
            continue
        try:
            out[k] = float(_forecast("ARIMA(1,1,1)", s, h)[-1] / s.iloc[-1] - 1)
        except Exception:
            continue
    return pd.Series(out, dtype=float)


# --------------------------------------------------------------- alerts
def build_alerts(feat, thr=0.05, vol_thr=0.08, range_thr=0.40, fc_pct=None):
    f = feat.dropna(subset=["prevailing"]).sort_values("week")
    if f.empty:
        return pd.DataFrame()
    last = f.groupby("commodity_key").tail(1)
    last = last[last["week"] >= f["week"].max() - pd.Timedelta(weeks=2)].copy()
    vol = f.groupby("commodity_key")["pct1"].apply(lambda s: s.tail(8).std())
    last["volatility"] = last["commodity_key"].map(vol)
    last["change_pct"] = last["pct1"]
    last["forecast_pct"] = last["commodity_key"].map(fc_pct) if fc_pct is not None else np.nan

    flags, scores, actions = [], [], []
    for r in last.itertuples():
        fl, sc, ac = [], 0, []
        if pd.notna(r.change_pct) and r.change_pct >= thr:
            fl.append("Weekly rise"); sc += 2
            ac.append("Check supply and transport conditions; Market Office to watch stalls for overpricing.")
        if pd.notna(r.change_pct) and r.change_pct <= -thr:
            fl.append("Weekly fall"); sc += 1
            ac.append("Check farm-gate prices; MAO to see whether local producers need market linkage.")
        if pd.notna(r.forecast_pct) and r.forecast_pct >= thr:
            fl.append("Forecast rise"); sc += 2
            ac.append("Bring to the LPCC for review; consider an advisory to vendors and consumers.")
        if pd.notna(r.forecast_pct) and r.forecast_pct <= -thr:
            fl.append("Forecast fall"); sc += 1
            ac.append("Inform MAO so local producers can plan sales and harvest timing.")
        if pd.notna(r.volatility) and r.volatility >= vol_thr:
            fl.append("High volatility"); sc += 1
            ac.append("Keep on the weekly watch list.")
        if pd.notna(r.range_pct) and r.range_pct >= range_thr:
            fl.append("Wide price spread"); sc += 1
            ac.append("Verify quotes with enumerators; check for inconsistent pricing among vendors.")
        flags.append(", ".join(fl) if fl else "-")
        scores.append(sc)
        actions.append(" ".join(dict.fromkeys(ac)) if ac else "No action needed; continue monitoring.")
    last["score"], last["flags"], last["suggested_review"] = scores, flags, actions
    last["level"] = pd.cut(last["score"], [-1, 0, 1, 3, 99], labels=["Normal", "Low", "Medium", "High"])
    cols = ["item", "group", "unit", "week", "prevailing", "change_pct", "forecast_pct", "volatility",
            "range_pct", "score", "level", "flags", "suggested_review"]
    return last[cols].sort_values(["score", "change_pct"], ascending=[False, False], key=lambda s: s.abs() if s.name == "change_pct" else s).reset_index(drop=True)
