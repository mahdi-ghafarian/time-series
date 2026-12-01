# Drawdown Calculator

This Streamlit app adapts [`drawdown.ipynb`](./archive/drawdown.ipynb) into an
interactive drawdown analysis. It includes bundled S&P 500 and Bitcoin datasets,
and also accepts CSV uploads with selectable date and price columns. The
**Ticker** source loads closing prices from Yahoo Finance, and shares the
selected ticker with other apps in the Market Analysis Suite.

From this directory, install the app dependencies and start Streamlit:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

A drawdown episode runs from a peak until the price returns to that level.
Durations are in calendar days, split into decline (peak to trough) and recovery
(trough to recovery). An unrecovered episode is listed as **Ongoing** but is left
out of recovered-only statistics. **Minimum drawdown (%)** (default 5) hides
smaller dips from the episode count, table, and summary statistics. The
frequency table and CSV download cover all episodes. Unlike the original
notebook, duration is measured from the peak.
