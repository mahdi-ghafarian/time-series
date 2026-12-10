# Basket Drawdown

**Questions:** across a basket of stock indices, with falls measured in sigmas,
1. is buying at a given drawdown profitable, and does it beat buying on any day?
2. is waiting for a further drop better than buying at the signal?

`basket_drawdown.py` downloads (or reads) daily prices for each index, finds every fall from an all-time high, and writes one Excel workbook with the pooled evidence and a verdict for each question. The results describe the past. They are not forecasts and not financial advice.

This folder is independent of `after-drawdown` and `risk-distribution`: it has its own `prices.py` and its own copy of the sigma logic.

## Quick start

```bash
pip install -U yfinance pandas openpyxl numpy
python basket_drawdown.py                          # the basket in INDICES, downloaded from Yahoo
python basket_drawdown.py --tickers "^GSPC,^IXIC"  # only these symbols
python basket_drawdown.py --csv-dir prices         # folder with <symbol>.csv (Date + 'Adj Close' or 'Close')
```

Keep `basket_drawdown.py` and `prices.py` together. The file is saved as `results/basket_drawdown_sigma.xlsx`; `--out` changes the name. An index that cannot be loaded is skipped with a message. It takes about 15 seconds for four indices.

## How it works

- **Sigma:** the standard deviation of daily log returns over all data up to each day (no look-ahead, no window setting), times the square root of the observations per year in that index's data.
- **Signal:** the first close where `ln(peak / close)` is at least `level x sigma`, once per fall from an all-time high. No signals until 252 daily returns exist.
- **Question 1:** the return from the signal close to the result date, compared with the average return from buying on any day over the same period (the same index, days with enough history). The difference is the excess return.
- **Question 2:** value of waiting = return if you wait for a further drop of `further drop x sigma` (or buy when the longest wait ends) minus return if you buy at the signal, same end date. Cash earns `CASH_RATE` while waiting.
- **Pooling:** each index's own mean first, then the average of those, so every index counts the same.
- **Intervals:** a cluster bootstrap resamples calendar years of the signal, because a crash hits many indices at once. The number of independent episodes is closer to the Years column than to Cases.
- **Many tests:** the verdicts apply only to the headline grid fixed in the settings. P-values are adjusted for the number of rows (Benjamini-Hochberg, `FDR`).
- **Verdicts:** "Supported" style verdicts (Profitable, Beats any day, Waiting wins) need a mean above zero, an interval above zero, q below `FDR`, and the mean above zero leaving out any one index, any one year, and in both the early and late half of the years. The negative verdicts mirror this. Everything else is Inconclusive; fewer than 5 signal years is Too few years. Inconclusive is not evidence of no effect.

## Workbook tabs

| Tab | Content |
|---|---|
| Summary | Verdicts for both questions, counts, best and worst waiting options, and the main cautions |
| Buy at the level | Every level by result period: mean return, share positive, any-day return, excess return with intervals, q-value, stability checks; then mean excess by index |
| Wait for a drop | The headline grid (levels x further drops x waits x results): value of waiting with intervals, share won, drop arrived, value when it did not arrive, verdict, q-value, stability checks |
| Explore | Every combination of the full lists, without verdicts or intervals |
| Coverage | Each index: dates, years, yearly sigma now, falls, deepest fall, signals at the headline levels, data source |
| Guide | Definitions and limits |
| Data buy, Data wait | One row per signal (and per headline wait case), with the index name |

## Settings (top of `basket_drawdown.py`)

| Setting | Meaning |
|---|---|
| `INDICES` | Name and Yahoo symbol of each index in the basket |
| `LEVELS`, `FURTHER_DROPS` | Full lists in yearly sigmas (0.25 to 3 in steps of 0.25) |
| `WAIT_MONTHS`, `RESULT_MONTHS` | Longest waits and result periods, in months |
| `HEADLINE_LEVELS`, `HEADLINE_DROPS`, `HEADLINE_RESULTS` | The grid that gets verdicts; keep it small and fix it before looking at results |
| `CASH_RATE` | Assumed yearly cash yield while waiting (0% by default) |
| `BOOTSTRAP`, `CONFIDENCE`, `FDR`, `SEED` | Bootstrap repeats, interval level, allowed false discovery rate, random seed |

## Limits

- Price indices exclude dividends, so every return is lower than the total return. The comparison between strategies is less affected, but absolute returns are understated.
- The indices that exist today are the survivors, which flatters results.
- Daily closes only, no costs or taxes. A fall that has not recovered still gives signals, but a case needs a completed result period.
- Sigma uses all history so far, so it moves slowly: it mostly removes differences between assets, not between calm and volatile periods.
- Deep levels have few signals, and the indices share crashes. Check Years before trusting any row.

## Testing status

Checked on the repository's S&P 500 file (`buy-high-vs-buy-low/^GSPC.csv`, 1927 to 2025) plus three synthetic series of different history and volatility. A separate loop-based calculation reproduced all signals, returns, baselines and value-of-waiting cases for those indices at 52 checked combinations, the pooled means matched to five decimals, and a separate bootstrap gave intervals within sampling noise of the workbook's. The Yahoo download, the full 12-index basket and Microsoft Excel have not been tested.
