"""San Francisco Public Market - Price Trend Classification & Forecasting Dashboard."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import mining as mn
from src.cleaning import standardize

ROOT = Path(__file__).parent
DATA = ROOT / "data"
GREEN, OCHRE, BLUE, RED, PURPLE, TEAL = "#2E6B4F", "#D4892F", "#3B6EA5", "#B5483E", "#7A6C9E", "#5B8C85"
PALETTE = [GREEN, OCHRE, BLUE, RED, PURPLE, TEAL]
LEVEL_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🟡", "Normal": "🟢"}
MODULES = ["1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
           "4. Interpretation and Insights", "5. Decision Support", "6. Reporting"]

st.set_page_config(page_title="SF Public Market Price Monitor", page_icon="🌾", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load(source):
    p = DATA / ("demo_synthetic.csv" if source.startswith("Synthetic") else "sf_prices_all.csv")
    return standardize(pd.read_csv(p)) if p.exists() else None


@st.cache_data(show_spinner=False)
def get_full(df):
    return mn.complete_weeks(mn.weekly_panel(df))


@st.cache_data(show_spinner=False)
def get_feat(full, thr):
    return mn.build_features(full, thr)


@st.cache_data(show_spinner="Training classification models...")
def get_classification(feat, test_frac):
    return mn.run_classification(feat, test_frac)


@st.cache_data(show_spinner="Evaluating forecasting models...")
def get_eval(full, key, models, h, folds):
    s = mn.get_series(full, key)
    return mn.evaluate_forecasts(s, list(models), h, folds)


@st.cache_data(show_spinner="Computing 4-week forecast signals...")
def get_fc_all(full):
    return mn.forecast_pct_all(full, 4)


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{x * 100:+.{d}f}%"


def need_more_weeks(n, needed, what):
    st.info(f"**{what}** needs at least {needed} weekly records per commodity. The loaded data has "
            f"**{n}**. Add more Bantay Presyo PDFs to `data/raw_pdfs/`, run `python build_dataset.py`, "
            f"or switch to the synthetic demo in the sidebar to preview this module.")


# --------------------------------------------------------------- sidebar
st.sidebar.title("🌾 SF Public Market")
st.sidebar.caption("Price trend classification and forecasting · Agusan del Sur")
real_ok = (DATA / "sf_prices_all.csv").exists()
options = (["Real data (Bantay Presyo)"] if real_ok else []) + ["Synthetic demo (layout testing only)"]
source = st.sidebar.selectbox("Data source", options, key="source")
module = st.sidebar.radio("Module", MODULES, key="module")

df = load(source)
if df is None:
    st.error("No data file found. Run `python build_dataset.py` first.")
    st.stop()
is_demo = source.startswith("Synthetic")
full = get_full(df)
n_dates = df["date"].nunique()
n_weeks = full["week"].nunique() if not full.empty else 0

st.sidebar.divider()
st.sidebar.metric("Records loaded", f"{len(mn.priced(df)):,}")
st.sidebar.caption(f"{df['date'].min():%b %d, %Y} to {df['date'].max():%b %d, %Y} · {n_dates} monitoring date(s)")
if is_demo:
    st.error("**SYNTHETIC DEMO DATA.** These prices are randomly simulated to preview the dashboard. "
             "They are not real findings and must not be reported as results.")
st.title("San Francisco Public Market Price Monitor")
st.caption(f"Market: {df['market'].iloc[0]} · {df['municipality'].iloc[0]}, {df['province'].iloc[0]} · "
           "Source: DA Bantay Presyo monitoring")

feat_default = get_feat(full, 0.05)


# --------------------------------------------------- 1. data exploration
def page_explore():
    d = mn.priced(df)
    food = df[df["is_food"]]
    c = st.columns(5)
    c[0].metric("Monitoring dates", n_dates)
    c[1].metric("Food commodities listed", food["commodity_key"].nunique())
    c[2].metric("Priced records", f"{len(d):,}")
    c[3].metric("Overall availability", f"{food['available'].mean() * 100:.0f}%")
    c[4].metric("Fixed-price records", f"{(d['low'] == d['high']).mean() * 100:.0f}%",
                help="Records where Low = High (no spread within the day).")

    st.subheader("Availability by commodity")
    av = (food.groupby(["group", "item"]).agg(dates_listed=("date", "nunique"), dates_priced=("available", "sum"))
              .reset_index())
    av["availability_%"] = (av["dates_priced"] / av["dates_listed"] * 100).round(0)
    av["meets_80%_rule"] = av["availability_%"] >= 80
    left, right = st.columns([2, 1])
    with left:
        st.dataframe(av.sort_values("availability_%"), width="stretch", height=330, hide_index=True)
    with right:
        st.metric("Commodities meeting the 80% rule", f"{int(av['meets_80%_rule'].sum())} of {len(av)}")
        st.caption("Blank rows in the PDF mean the commodity was not available that day. "
                   "They are treated as unavailable, not as errors.")

    if n_dates > 1:
        pv = food.pivot_table(index="item", columns="date", values="available", aggfunc="max").astype(float)
        pv = pv.loc[av.sort_values("availability_%")["item"]]
        fig = go.Figure(go.Heatmap(z=pv.values, x=pv.columns, y=pv.index, showscale=False,
                                   colorscale=[[0, "#E8E8E4"], [1, GREEN]]))
        fig.update_layout(height=max(380, 13 * len(pv)), margin=dict(l=0, r=0, t=10, b=0), template="plotly_white",
                          title="Availability map (green = priced)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.caption("The availability map appears once there is more than one monitoring date.")

    st.subheader("Price distribution by commodity group")
    fig = px.box(d, x="group", y="prevailing", points="all" if n_dates == 1 else False, log_y=True,
                 color_discrete_sequence=[GREEN], template="plotly_white")
    fig.update_layout(xaxis_title=None, yaxis_title="Prevailing price (PHP, log scale)", height=420,
                      margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Summary statistics")
    st.dataframe(d.groupby("group")["prevailing"].describe().round(2), width="stretch")

    if n_weeks > 1:
        st.subheader("Trend of the group average (indexed to the first week = 100)")
        g = full.dropna(subset=["prevailing"]).copy()
        g["idx"] = g["prevailing"] / g.groupby("commodity_key")["prevailing"].transform("first") * 100
        gi = g.groupby(["week", "group"])["idx"].mean().reset_index()
        st.plotly_chart(px.line(gi, x="week", y="idx", color="group", template="plotly_white",
                                color_discrete_sequence=PALETTE + px.colors.qualitative.Set3)
                        .update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Index"),
                        width="stretch")


# ------------------------------------------------ 2. data mining analysis
def page_mining():
    tab1, tab2 = st.tabs(["Trend classification (primary)", "Price forecasting (complementary)"])
    with tab1:
        st.write("Each commodity-week is labelled **Rising**, **Stable** or **Falling** from the price change "
                 "in the *following* week. Models are trained on earlier weeks and tested on the latest weeks "
                 "(chronological split, no shuffling).")
        c1, c2 = st.columns(2)
        thr = c1.slider("Stable band (± % weekly change)", 1, 15, 5, key="thr") / 100
        tf = c2.slider("Share of latest weeks used for testing", 10, 40, 25, step=5, key="tf") / 100
        feat = get_feat(full, thr)
        res = get_classification(feat, tf)
        if "error" in res:
            need_more_weeks(n_weeks, 12, "Trend classification")
            st.caption(res["error"])
        else:
            st.caption(f"Training rows: {res['n_train']:,} · Test rows: {res['n_test']:,} · "
                       f"Test period starts {res['split_week']:%b %d, %Y}")
            a, b = st.columns([1, 1])
            with a:
                st.markdown("**Class distribution**")
                st.dataframe(res["class_dist"], width="stretch")
            with b:
                st.markdown("**Model comparison (test period)**")
                st.dataframe(res["metrics"], width="stretch", hide_index=True)
            st.caption("Macro F1 is the main metric because most weeks are Stable. "
                       "A model is only useful if it beats the majority-class baseline.")
            m = st.selectbox("Confusion matrix for", list(res["cms"]), index=3, key="cm_model")
            c3, c4 = st.columns(2)
            cm = res["cms"][m]
            c3.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale=["#FFFFFF", GREEN],
                                      template="plotly_white").update_layout(height=340, coloraxis_showscale=False,
                                      margin=dict(l=0, r=0, t=10, b=0)), width="stretch")
            imp = res["importance"].sort_values("Importance")
            c4.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", template="plotly_white",
                                   color_discrete_sequence=[GREEN], title="Random Forest feature importance")
                            .update_layout(height=340, margin=dict(l=0, r=0, t=40, b=0)), width="stretch")
            with st.expander("Decision Tree rules (readable by market officials)"):
                st.code(res["tree_rules"])

    with tab2:
        keys = full.dropna(subset=["prevailing"]).groupby("commodity_key").size()
        keys = keys[keys >= 26].index.tolist()
        if not keys:
            need_more_weeks(n_weeks, 26, "Forecasting")
        else:
            names = full.drop_duplicates("commodity_key").set_index("commodity_key")["item"]
            pri = mn.priority_keys(full)
            order = pri + [k for k in keys if k not in pri]
            key = st.selectbox("Commodity", order, format_func=lambda k: names[k], key="fc_key")
            c1, c2, c3 = st.columns(3)
            h = c1.slider("Forecast horizon (weeks)", 1, 8, 4, key="fc_h")
            folds = c2.slider("Rolling-origin folds", 1, 4, 3, key="fc_folds")
            models = c3.multiselect("Models", mn.available_models(), default=mn.available_models()[:3], key="fc_models")
            if models:
                ev = get_eval(full, key, tuple(models), h, folds)
                if ev is None:
                    st.warning("Not enough history for this setting. Reduce folds or horizon.")
                else:
                    s = mn.get_series(full, key)
                    best = ev["metrics"].iloc[0]["model"]
                    st.markdown("**Forecast accuracy (average over folds; lower is better)**")
                    st.dataframe(ev["metrics"], width="stretch", hide_index=True)
                    fc = mn.final_forecast(s, best, h)
                    fig = go.Figure()
                    fig.add_scatter(x=s.index, y=s.values, name="History", line=dict(color=GREEN))
                    tp = ev["test_pred"]
                    for i, m in enumerate([c for c in tp.columns if c != "actual"]):
                        fig.add_scatter(x=tp.index, y=tp[m], name=f"{m} (last test)", mode="lines+markers",
                                        line=dict(dash="dot", color=PALETTE[(i + 1) % 6]))
                    fig.add_scatter(x=fc.index, y=fc.values, name=f"Forecast ({best})", mode="lines+markers",
                                    line=dict(color=RED, width=3))
                    fig.update_layout(template="plotly_white", height=430, yaxis_title="Prevailing price (PHP)",
                                      margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
                    st.plotly_chart(fig, width="stretch")
                    naive = ev["metrics"].query("model == 'Naive'")
                    if best != "Naive" and not naive.empty:
                        gain = (1 - ev["metrics"].iloc[0]["RMSE"] / max(naive.iloc[0]["RMSE"], 1e-9)) * 100
                        st.caption(f"Best model: **{best}**, RMSE {gain:.0f}% lower than the naive baseline.")
                    elif best == "Naive":
                        st.caption("No model beat the naive baseline for this commodity.")


# ------------------------------------------------ 3. interactive visualization
def page_viz():
    f = full.dropna(subset=["prevailing"])
    c1, c2 = st.columns([1, 2])
    groups = c1.multiselect("Commodity group", sorted(f["group"].unique()), default=None,
                            placeholder="All groups", key="v_groups")
    pool = f[f["group"].isin(groups)] if groups else f
    names = pool.drop_duplicates("commodity_key").set_index("commodity_key")["item"].sort_values()
    pri = [k for k in mn.priority_keys(full, 1) if k in names.index]
    default = pri[:3] if pri else names.index[:3].tolist()
    sel = c2.multiselect("Commodities", names.index.tolist(), default=[k for k in default if k in names.index],
                         format_func=lambda k: names[k], key="v_items")
    weeks = sorted(f["week"].unique())
    if len(weeks) > 1:
        lo, hi = st.select_slider("Period", options=weeks, value=(weeks[0], weeks[-1]),
                                  format_func=lambda x: pd.Timestamp(x).strftime("%b %d, %Y"), key="v_range")
        pool = pool[(pool["week"] >= lo) & (pool["week"] <= hi)]
    t1, t2, t3, t4 = st.tabs(["Trend", "Compare (index = 100)", "Latest snapshot", "Drill-down"])
    sub = pool[pool["commodity_key"].isin(sel)]
    with t1:
        if sub.empty:
            st.info("Select at least one commodity.")
        elif len(weeks) < 2:
            st.info("Only one monitoring date is loaded, so there is no trend yet. Showing the price range instead.")
            st.dataframe(sub[["item", "unit", "low", "high", "prevailing", "average"]], hide_index=True,
                         width="stretch")
        else:
            fig = px.line(sub, x="week", y="prevailing", color="item", markers=True, template="plotly_white",
                          color_discrete_sequence=PALETTE)
            if sub["commodity_key"].nunique() == 1:
                fig.add_scatter(x=sub["week"], y=sub["high"], name="High", line=dict(width=0), showlegend=False)
                fig.add_scatter(x=sub["week"], y=sub["low"], name="Low-High band", fill="tonexty",
                                line=dict(width=0), fillcolor="rgba(46,107,79,0.15)")
            fig.update_layout(height=430, yaxis_title="Prevailing price (PHP)", margin=dict(l=0, r=0, t=10, b=0),
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")
    with t2:
        if len(weeks) < 2 or sub.empty:
            st.info("Needs at least two weeks of data and one selected commodity.")
        else:
            s2 = sub.copy()
            s2["index"] = s2["prevailing"] / s2.groupby("commodity_key")["prevailing"].transform("first") * 100
            st.plotly_chart(px.line(s2, x="week", y="index", color="item", template="plotly_white",
                                    color_discrete_sequence=PALETTE).update_layout(height=430,
                            margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2)),
                            width="stretch")
    with t3:
        last = pool.sort_values("week").groupby("commodity_key").tail(1)
        gsel = st.selectbox("Group", sorted(last["group"].unique()), key="v_snap_group")
        ls = last[last["group"] == gsel].sort_values("prevailing")
        fig = go.Figure(go.Bar(x=ls["prevailing"], y=ls["item"], orientation="h", marker_color=GREEN,
                               error_x=dict(type="data", symmetric=False, array=(ls["high"] - ls["prevailing"]).values,
                                            arrayminus=(ls["prevailing"] - ls["low"]).values, color=OCHRE)))
        fig.update_layout(template="plotly_white", height=max(300, 28 * len(ls)), margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title="Prevailing price (PHP); bars show Low-High")
        st.plotly_chart(fig, width="stretch")
    with t4:
        g = st.selectbox("Drill into group", sorted(pool["group"].unique()), key="v_drill_group")
        feat = feat_default[feat_default["group"] == g].sort_values("week")
        lastg = feat.dropna(subset=["prevailing"]).groupby("commodity_key").tail(1)
        tbl = lastg[["item", "unit", "week", "low", "high", "prevailing", "average", "pct1"]].rename(
            columns={"pct1": "weekly change"})
        tbl["weekly change"] = tbl["weekly change"].map(pct)
        st.dataframe(tbl, hide_index=True, width="stretch")
        it = st.selectbox("Show records for", feat["commodity_key"].unique(),
                          format_func=lambda k: names.get(k, k), key="v_drill_item")
        st.dataframe(feat[feat["commodity_key"] == it][["week", "low", "high", "prevailing", "average"]].dropna(),
                     hide_index=True, width="stretch")


# ---------------------------------------------- 4. interpretation / insights
def build_insights():
    out = []
    f = feat_default.dropna(subset=["prevailing"]).sort_values("week")
    last = f.groupby("commodity_key").tail(1)
    latest = f["week"].max()
    out.append(f"The dataset covers **{n_dates}** monitoring date(s) from {df['date'].min():%b %d, %Y} to "
               f"{df['date'].max():%b %d, %Y}, with **{last['commodity_key'].nunique()}** food commodities priced "
               f"in the latest week ({latest:%b %d, %Y}).")
    wide = last.assign(r=(last["high"] - last["low"]) / last["prevailing"]).sort_values("r", ascending=False).head(3)
    out.append("Widest price spread (High vs Low) in the latest week: " +
               "; ".join(f"**{r.item}** (₱{r.low:g}-₱{r.high:g})" for r in wide.itertuples()) + ".")
    fixed = (last["low"] == last["high"]).mean()
    out.append(f"**{fixed * 100:.0f}%** of the latest prices have no spread (Low = High), mostly meat, fish and some "
               "staples. These behave like fixed quotes and change in steps, so they are hard to forecast.")
    mv = last.dropna(subset=["pct1"])
    if len(mv):
        up, dn = mv.sort_values("pct1", ascending=False).head(3), mv.sort_values("pct1").head(3)
        out.append("Largest weekly increases: " + "; ".join(f"**{r.item}** {pct(r.pct1)}" for r in up.itertuples()) + ".")
        out.append("Largest weekly decreases: " + "; ".join(f"**{r.item}** {pct(r.pct1)}" for r in dn.itertuples()) + ".")
        vol = f.groupby("item")["pct1"].std().sort_values(ascending=False).head(3)
        out.append("Most volatile commodities (std. dev. of weekly change): " +
                   "; ".join(f"**{i}** ({v * 100:.1f}%)" for i, v in vol.items()) + ".")
    else:
        out.append("Week-to-week movements, volatility and forecasts will appear once at least two weeks are loaded.")
    res = get_classification(feat_default, 0.25)
    if "error" not in res:
        m = res["metrics"].set_index("Model")
        best = m["F1 (macro)"].idxmax()
        base = m.loc["Majority-class baseline", "F1 (macro)"]
        out.append(f"Trend classification: **{best}** had the best macro F1 ({m.loc[best, 'F1 (macro)']:.2f}) vs "
                   f"{base:.2f} for the majority-class baseline. "
                   + ("It beats the baseline, so there is some learnable signal."
                      if best != "Majority-class baseline" and m.loc[best, "F1 (macro)"] > base
                      else "No model beat the baseline, so the trend label is not predictable from these features yet."))
        top = res["importance"].iloc[0]["Feature"]
        out.append(f"The most important feature in the Random Forest is **{top}**.")
    rows = []
    for k in mn.priority_keys(full):
        ev = get_eval(full, k, tuple(mn.available_models()[:3]), 4, 3)
        if ev is not None:
            nm = full.drop_duplicates("commodity_key").set_index("commodity_key").loc[k, "item"]
            met = ev["metrics"].set_index("model")
            rows.append((nm, met.index[0], met.iloc[0]["MAPE"], met.loc["Naive", "MAPE"] if "Naive" in met.index else np.nan))
    if rows:
        out.append("Forecasting (4-week rolling-origin, MAPE, best model vs naive): " +
                   "; ".join(f"**{n}**: {b} {m:.1f}% vs naive {nv:.1f}%" for n, b, m, nv in rows) + ".")
    return out


def page_insights():
    st.write("Plain-language findings generated from the data currently loaded.")
    for line in build_insights():
        st.markdown(f"- {line}")
    st.caption("These statements are computed automatically. Check them against the charts and the "
               "market situation before presenting them as conclusions.")


# --------------------------------------------------- 5. decision support
def page_decision():
    st.write("Thresholds are adjustable. Each commodity receives a transparent score; the suggested review points "
             "are decision aids for the Municipal Agriculture Office, Market Office and LPCC to validate.")
    c = st.columns(4)
    thr = c[0].slider("Weekly change alert (±%)", 1, 20, 5, key="d_thr") / 100
    vol = c[1].slider("Volatility alert (std of weekly change, %)", 2, 20, 8, key="d_vol") / 100
    rng = c[2].slider("Price spread alert (High-Low, % of price)", 10, 100, 40, step=5, key="d_rng") / 100
    use_fc = c[3].checkbox("Include 4-week forecast signal", value=n_weeks >= 26, disabled=n_weeks < 26, key="d_fc")
    fc = get_fc_all(full) if use_fc else None
    feat = get_feat(full, 0.05)
    al = mn.build_alerts(feat, thr, vol, rng, fc)
    if al.empty:
        st.info("No data.")
        return
    lv = st.multiselect("Show levels", ["High", "Medium", "Low", "Normal"], default=["High", "Medium", "Low"], key="d_lv")
    shown = al[al["level"].isin(lv)].copy()
    k = al["level"].value_counts()
    cc = st.columns(4)
    for col, name in zip(cc, ["High", "Medium", "Low", "Normal"]):
        col.metric(f"{LEVEL_ICON[name]} {name}", int(k.get(name, 0)))
    view = shown.copy()
    view["level"] = view["level"].astype(str).map(lambda x: f"{LEVEL_ICON[x]} {x}")
    for c_ in ["change_pct", "forecast_pct", "volatility", "range_pct"]:
        view[c_] = view[c_].map(pct)
    view["week"] = view["week"].dt.strftime("%b %d, %Y")
    st.dataframe(view.rename(columns={"change_pct": "weekly change", "forecast_pct": "4-wk forecast",
                                      "range_pct": "spread"}), hide_index=True, width="stretch", height=460)
    st.session_state["alerts"] = al
    st.caption("Score: weekly rise +2, forecast rise +2, weekly/forecast fall +1, high volatility +1, wide spread +1. "
               "High ≥ 4, Medium 2-3, Low 1, Normal 0.")


# ------------------------------------------------------------ 6. reporting
def page_report():
    feat = get_feat(full, 0.05)
    al = st.session_state.get("alerts")
    if al is None:
        al = mn.build_alerts(feat)
    st.write("Download the analysis for decision-makers.")
    sections = st.multiselect("Include in report", ["Key findings", "Alerts (High and Medium)", "Data notes"],
                              default=["Key findings", "Alerts (High and Medium)", "Data notes"], key="r_sections")
    md = [f"# San Francisco Public Market Price Report",
          f"*Generated from {df['date'].min():%b %d, %Y} to {df['date'].max():%b %d, %Y} data*"]
    if is_demo:
        md.append("\n> **SYNTHETIC DEMO DATA. Not real findings.**")
    if "Key findings" in sections:
        md += ["\n## Key findings"] + [f"- {x}" for x in build_insights()]
    if "Alerts (High and Medium)" in sections:
        md.append("\n## Alerts for review")
        top = al[al["level"].isin(["High", "Medium"])].head(15)
        if top.empty:
            md.append("No High or Medium alerts under the current thresholds.")
        for r in top.itertuples():
            md.append(f"- **{r.item}** ({r.level}): {r.flags}. {r.suggested_review}")
    if "Data notes" in sections:
        md += ["\n## Data notes",
               "- Source: DA Bantay Presyo, San Francisco Public Market, Agusan del Sur.",
               "- Blank entries mean the commodity was unavailable that day.",
               "- Prevailing price is the main price variable."]
    text = "\n".join(md)
    st.text_area("Report preview (Markdown)", text, height=360)
    c = st.columns(3)
    c[0].download_button("Download report (.md)", text, "sf_market_report.md", "text/markdown")
    c[1].download_button("Download alerts (.csv)", al.to_csv(index=False), "sf_market_alerts.csv", "text/csv")
    c[2].download_button("Download clean data (.csv)", mn.priced(df).to_csv(index=False), "sf_prices_clean.csv", "text/csv")


{MODULES[0]: page_explore, MODULES[1]: page_mining, MODULES[2]: page_viz,
 MODULES[3]: page_insights, MODULES[4]: page_decision, MODULES[5]: page_report}[module]()
