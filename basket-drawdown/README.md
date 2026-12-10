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

- **Sigma:** the standard deviation of daily log returns over the last `VOL_WINDOW_YEARS` (default 1 year; 0 = all data so far) up to each day (no look-ahead), times the square root of the observations per year in that index's data.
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
| `VOL_WINDOW_YEARS`, `SIGMA_AT` | Years of returns for volatility (0 = all data so far); ruler measured on the `"signal"` day or the `"peak"` day |
| `BOOTSTRAP`, `CONFIDENCE`, `FDR`, `SEED` | Bootstrap repeats, interval level, allowed false discovery rate, random seed |

## Why a one-year window

Volatility moves in cycles, so the standard deviation is taken over a trailing window (`VOL_WINDOW_YEARS`, default 1.0; 0 = all data so far). The window has to be long enough not to react to a few wild weeks and short enough to follow real shifts. It was chosen by testing, on the S&P 500 (1927 to 2025), how well each window predicted the volatility of the next 252 days, and how much the estimate jumped from month to month:

| Window | Error predicting next year's volatility (lower is better) | Bias | Average monthly change in the estimate |
|---|---|---|---|
| 1 month | 0.44 | +0.12 | 30% |
| 3 months | 0.39 | +0.06 | 13% |
| 6 months | 0.37 | +0.03 | 7% |
| **1 year** | **0.38** | **0.00** | **4%** |
| 2 years | 0.39 | -0.05 | 2% |
| 3 years | 0.41 | -0.07 | 2% |
| 5 years | 0.42 | -0.12 | 1% |
| all data so far | 0.61 | -0.41 | 0.2% |

The error is the typical size of log(next year's actual volatility / estimate); a negative bias means the estimate ran too high. Below about 3 months the estimate is noisy, from 6 months to 2 years the accuracy is almost the same, and beyond 3 years it lags (all history was dominated by 1929 to 1932 and ran about 40% too high). One year sits in the flat part of the curve with no bias, matches the yearly scaling of the levels, and is easy to explain. The differences between 6 months and 2 years are smaller than the noise, so this is partly a choice for clarity. A smoothed average with a 63-day half-life scored slightly better (0.36), but was not used because it adds a concept for little gain. The test used one index, so check it again on others if the window matters to a decision.

`SIGMA_AT = "peak"` measures the fall with the volatility on the day of the all-time high that started it, so a crash cannot stretch its own ruler (volatility jumps while prices fall, which makes a signal-day sigma harder to reach as the fall deepens). On the S&P 500 the 1-sigma signal was a 5.8% to 28.6% fall with the signal-day ruler and a 5.8% to 19.3% fall with the peak ruler, and there were more deep signals (at 3 sigma, 8 against 4). The default stays `"signal"` because it is the more direct reading of "unusual now"; peak mode needs a year of data before the peak, so early falls have no signal.

## Limits

- Price indices exclude dividends, so every return is lower than the total return. The comparison between strategies is less affected, but absolute returns are understated.
- The indices that exist today are the survivors, which flatters results.
- Daily closes only, no costs or taxes. A fall that has not recovered still gives signals, but a case needs a completed result period.
- Sigma follows volatility cycles with a lag of about the window length. The one-year window was chosen on the S&P 500 only (see below).
- Deep levels have few signals, and the indices share crashes. Check Years before trusting any row.

## Testing status

Checked on the repository's S&P 500 file (`buy-high-vs-buy-low/^GSPC.csv`, 1927 to 2025) plus three synthetic series of different history and volatility. A separate loop-based calculation reproduced all signals, returns, baselines and value-of-waiting cases for those indices at 52 checked combinations, the pooled means matched to five decimals, and a separate bootstrap gave intervals within sampling noise of the workbook's. The Yahoo download, the full 12-index basket and Microsoft Excel have not been tested. The one-year window, all-history sigma and the peak ruler were each checked the same way (52 combinations per setting, no mismatches).
