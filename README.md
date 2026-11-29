# San Francisco Public Market Price Monitor

Interactive decision-support dashboard for **Agricultural Commodity Price Trend Classification and
Forecasting** at the San Francisco Public Market, Agusan del Sur (Capstone 1 prototype).

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the address Streamlit prints (usually http://localhost:8501).

## Two data sources (sidebar)

| Source | What it is |
|---|---|
| **Real data (Bantay Presyo)** | `data/sf_prices_all.csv`, parsed from the PDFs in `data/raw_pdfs/`. Currently **one** date (June 18, 2026). |
| **Synthetic demo** | `data/demo_synthetic.csv`, 104 simulated weeks so every module can be previewed. **Random numbers, not findings.** A red banner shows whenever it is active. |

With only one real date, the classification and forecasting modules say how many weeks they need.
Switch to the synthetic demo to see them working.

## Add the real historical data

1. Download the San Francisco Public Market weekly PDFs (DA Caraga price monitoring) into `data/raw_pdfs/`.
2. Run `python build_dataset.py`. It parses every PDF and rewrites `data/sf_prices_all.csv`.
3. Restart the dashboard (or press `R`) and choose "Real data".

If a PDF fails to parse (layouts changed between years), the script prints which file and why.

## Modules (match the Capstone 1 guideline)

1. **Data Exploration**: overview, availability and 80% rule, distributions, summary statistics.
2. **Data Mining Analysis**: Rising/Stable/Falling classification (Logistic Regression, Decision Tree,
   Random Forest vs majority baseline; chronological split) and forecasting (Naive, Seasonal naive,
   ARIMA, optional Prophet; rolling-origin MAE/RMSE/MAPE).
3. **Interactive Visualization**: filters, trend with Low-High band, indexed comparison, snapshot, drill-down.
4. **Interpretation and Insights**: auto-generated plain-language findings.
5. **Decision Support**: transparent alert scoring with adjustable thresholds and suggested review points.
6. **Reporting**: downloadable Markdown report, alerts CSV, clean data CSV.

## Files

```
app.py                  dashboard
build_dataset.py        PDFs -> data/sf_prices_all.csv
make_demo_data.py       regenerates the synthetic demo data
src/parse_pdfs.py       PDF table parser
src/cleaning.py         name standardisation, commodity keys, food/non-food flag
src/mining.py           features, classification, forecasting, alerts
data/raw_pdfs/          source PDFs
```

## Known limitations

- The parser was tested on the 2026 layout only. The 2025 forms use different item names and columns;
  a commodity-name mapping table will be needed to join the years into one series.
- Seasonal models need 52+ weeks; Prophet is optional (`pip install prophet`).
- Alert rules and suggested actions are decision aids to be validated with MAO, Market Office and LPCC.
