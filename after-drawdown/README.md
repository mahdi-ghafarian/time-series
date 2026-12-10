# After Drawdown

**Question:** the market is some % below its all-time high. Buy now, or wait?

`after_drawdown.py` takes the daily price history of one investment and writes an Excel workbook comparing buying at the drawdown with waiting for a lower price. The results describe the past. They are **not forecasts**.

## Quick start

You need Python 3 and these packages (NumPy is installed with pandas):

```bash
pip install -U yfinance pandas openpyxl
```

Keep `after_drawdown.py` and `prices.py` in the same folder, and run from that folder:

```bash
python after_drawdown.py                       # TICKER in after_drawdown.py
python after_drawdown.py --ticker ^GSPC
python after_drawdown.py --csv prices.csv      # Date + 'Adj Close' or 'Close'
python after_drawdown.py --unit sigma          # levels in yearly sigmas (see Sigma mode)
```

The file is saved as `results/after_drawdown_<ticker>.xlsx`; `--out` changes the name. The workbook tabs are listed under **Workbook tabs** below. At least about 300 daily prices are needed.

## How it works

1. Daily closing prices are loaded (`prices.py`).
2. History is split into episodes. An episode starts when the price falls below an all-time high and ends when it regains it.
3. The signal is the first close in each episode that reaches the drawdown level.
4. Four entry rules are replayed from that day: buy now, wait for lower, half and half, and wait for rebound.
5. Every rule is measured on the same later date.
6. All past cases are summarized in the workbook.

**Example (made-up figures):** the drawdown level is 20%, the further drop 10% and the longest wait 3 months. With a high of 100, the signal is a close at 80 or lower. If it closes at exactly 80, the waiting rule looks for 72 or lower. If buying now returns 15% and waiting returns 22% by the result date, the value of waiting is +7 points.

## Signal and terms

**Signal:** the first daily close at the drawdown level or more below the all-time high. It counts once per episode and resets when the old high is regained.

| Term | Meaning |
|---|---|
| Drawdown level | Fall from the all-time high that triggers the signal |
| Further drop | Extra fall measured from the **signal close**. A 20% drawdown level and a 10% further drop is 28% below the high |
| Longest wait | Months you are willing to wait (`WAIT_MONTHS`) |
| Result after | Results are measured this many months after the signal, the same end date for every rule (`RESULT_MONTHS`) |
| Buy now | Invest at the signal close |
| Wait for lower | Buy at the first close lower than the signal close by the further drop or more; otherwise when the wait ends |
| Half and half | Half now, half by the wait rule |
| Wait for rebound | Buy at the first close above the lowest close since the signal by the further drop; otherwise when the wait ends |
| Value of waiting | Return on the money if waiting minus return if buying now. Above 0 = waiting did better |
| MAE / MFE | Lowest / highest close from the signal to the result date, relative to the signal close |

## Workbook tabs

Set the **drawdown level, further drop, longest wait and result period** in the yellow cells on Summary. The other tabs follow them and show the current selection at the top.

| Tab | Question | Content | Selections used |
|---|---|---|---|
| Summary | Where are we, and how do the choices compare? | Verdict line (best option from a scan of all delays and drops), today, selectors, case count and warning, four entry rules, what happened while waiting | All four |
| Drawdowns | How far did the market fall, and how long did it take? | The current drawdown compared with past falls; for each level: frequency, final depth, further fall after the signal, days to bottom and recovery; and how often a fall went on to deeper levels. Outcomes use recovered episodes only; open ones are counted separately | None |
| Path | What happened while waiting? | Further drops by waits, with a **Show** drop-down (value of waiting average and median, share won, drop arrived, fall or rise first, neither, value when the drop missed, old high regained), colour coded; days until the drop arrived below | Drawdown level, result period |
| Delay | Does simply buying later help, whatever the price? | Drawdown levels by delay (`WAIT_MONTHS`), with a **Show** drop-down: average value, median value, share delaying won, worst case. Value of delaying = return buying after the delay minus return buying at the signal | Result period |
| Levels | What happened at each drawdown level? | Buy-now returns, MAE, MFE, value of waiting, and an any-day baseline | Further drop, wait, result period |
| Robustness | Does it hold up? | All cases, earlier half, later half, without the 3 deepest crashes, and whether the sign matches | Further drop, wait, result period |
| Episodes | Which cases are behind it? | Every fall with its dates, and its result for the selection (`-` = no completed case) | All four |
| Guide | How to read it | Definitions, assumptions, data source and run date | |
| Data | Source rows | One row per case and setting | |
| Stats, DelayStats, Scan | Lookup tables | Summary numbers for every combination, read by the result tabs; Scan lists every delay and drop-by-wait option behind the Summary verdict | |

**Path colours:** green means waiting did better and red means buying now did better (darker beyond 15%) in the value views; share waiting won is green above 50% and red below; the other shares use darker blue for more often. A grey cell means the drop was never reached in any case within the wait. Few cases are not greyed out; check the Cases row.

## Sigma mode

By default, levels and further drops are percentage falls. With `LEVEL_UNIT = "sigma"` (or `--unit sigma`) they are multiples of the asset's yearly volatility, so a level means about the same degree of unusual for any asset or era. The whole workbook is built on the chosen basis, and the file name ends in `_sigma`. Percent mode is unchanged.

- **Sigma:** the standard deviation of daily log returns over the last `VOL_WINDOW_YEARS` (default 1 year; 0 = all data so far) up to each day (no look-ahead), times the square root of the observations per year in the data (about 252 for stocks, 365 for BTC).
- **Signal:** the first close where `ln(peak / close)` is at least `level x sigma` on that day, once per episode. No signals until 252 daily returns exist.
- **Further drop:** `further drop x sigma` on the signal day, as a log move. The rebound rule uses the same size upward.
- **Reading it:** % fall = `1 - exp(-level x sigma)`. For example, with sigma 18%, a level of 1.0 is a 16.5% fall; with sigma 65% it is 47.8%. Summary shows today's sigma and what the selected level and further drop mean in percent today. Drawdowns adds the % fall at each past signal (median, lowest, highest). Episodes adds each fall's depth in sigma.
- **Lists:** `DRAWDOWN_LEVELS_SIGMA` and `FURTHER_DROPS_SIGMA` (0.25 to 3 in steps of 0.25) replace the percent lists in this mode.
- **Limits:** the sigma moves with a one-year window, so it follows volatility cycles with a lag; with a window of 0 (all history) it moves slowly and mostly removes the difference between assets. It does not add history, so deep levels still have few cases. Early signals have no sigma until a year of data exists.

### Why a one-year window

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

## Quick decision process

The line at the top of Summary (the verdict) scans every delay and every further drop by wait for the selected drawdown level and result period (change either on Summary and the verdict changes), and names the best option: a positive median value of waiting with waiting winning more than half the time. Options with at least `MIN_CASES` cases rank ahead of those with fewer. It is the best of many options tested, so some of it is chance; check that neighbouring cells on Path and Delay agree. If no option qualifies it says to buy now. The options are listed on the Scan tab.

1. **Summary:** pick the drawdown level and set Result after to your real holding period. Read Cases; under 10 is weak evidence.
2. **Delay:** compare average value, median value and share delaying won for each delay. If they are near zero or negative, buy now.
3. **Pick the delay:** choose the one with the best median and a share clearly above 50%. A positive average with a negative median means waiting helped only in a few big cases.
4. **Path:** set Show to value of waiting (median), then share waiting won. Look for a block of neighbouring green cells across further drop and wait, not one cell. Ignore grey cells.
5. **Cost of missing the drop:** check Drop arrived and Value of waiting when drop missed. A drop that rarely arrives and costs a lot when missed is a poor plan.
6. **Decide:** buy now if Delay shows no clear advantage or Path is mixed or red; wait only if both show a green cluster; half and half if unsure.
7. **Set the plan in advance:** take the further drop and wait from the middle of the green block, not its best cell, and buy anyway when the wait ends.

## What value of waiting means

How much better or worse off you would be by waiting for a lower price instead of buying at the signal. Both choices start with the same money and are valued on the same date.

```text
Value of waiting = return if you waited - return if you bought now
```

Positive means waiting did better, negative means buying now did better.

**Example (made-up prices, $1,000):** the signal price is 100 and the price 12 months later is 120. You wait for a 20% drop.

| | Buy now | Wait: drop to 80 arrives | Wait: no drop, buy at 110 at the deadline |
|---|---|---|---|
| Value at month 12 | $1,200 | $1,500 | $1,091 |
| Return | +20% | +50% | +9.1% |
| Value of waiting | | +30% | -10.9% |

The average value views show this figure averaged over past cases. A value of +30% is not a 30% return (both choices may have lost money), not the share of cases where waiting won (see Share waiting won), and not an expected future gain. The examples assume cash earns 0% while waiting; a higher `CASH_RATE` adds interest to the waiting choice.

## What the wait columns (1M, 3M, 6M, 12M) mean

Each column is the **longest** you wait for the lower price. The result date stays the same: the selected number of months after the signal. If the drop has not arrived by the deadline, you buy at the deadline price. With a 12-month wait and a 12-month result, a miss means the money stays in cash for the whole period.

Columns differ because a longer wait gives the drop more time to arrive, and changes when and at what price you buy if it does not. A longer wait is not always better. On Path, compare **Drop arrived** with **Value of waiting when drop missed**.

## Interpreting the results

Pick a case on Summary, then ask these in order:

| Question | Where | How to read it |
|---|---|---|
| Is there enough evidence? | Summary: Past cases | Fewer than 10 cases is weak |
| Did waiting pay? | Path: Value of waiting (average and median) | Positive favors waiting. If the average and median disagree, a few big cases may drive the average |
| How often did it win? | Path: Share waiting won | A positive average with a low win rate means a few big wins carry it |
| Did the further drop come? | Path: Drop arrived, and days below | How often, and how long it took |
| What did missing it cost? | Summary, or Path | Value of waiting when the drop did not arrive |
| How bad could it get? | Summary: Compare | 5th percentile and worst case |
| Is it consistent? | Robustness | The sign should match across all four columns |

A high chance of a further drop does not by itself mean you should wait: the gain when it comes has to outweigh the cost when it does not.

Trust a result more when there are many cases, neighbouring Path cells agree and Robustness holds up. If these conflict, treat it as no clear edge. Half and half is then a compromise, not a proven winner.

## Cautions

- Assets with short or very volatile histories, such as `BTC-USD`, may give results at small drawdown levels and drops that are mostly noise.
- With many combinations, some will look good by chance.
- Only daily closes are used. A real limit order could fill differently.
- Past frequencies are not forecasts.

## Settings

At the top of `after_drawdown.py`:

| Setting | Meaning |
|---|---|
| `TICKER` | Symbol used when `--ticker` is not given |
| `LEVEL_UNIT` | `"percent"` (default) or `"sigma"`: the unit of levels and further drops |
| `DRAWDOWN_LEVELS` | Falls from the all-time high that trigger a signal (percent mode) |
| `VOL_WINDOW_YEARS`, `SIGMA_AT` | Sigma mode: years of returns for volatility (0 = all data so far); ruler measured on the `"signal"` day or the `"peak"` day |
| `DRAWDOWN_LEVELS_SIGMA`, `FURTHER_DROPS_SIGMA` | The same lists in yearly sigmas (sigma mode) |
| `FURTHER_DROPS` | Further falls to wait for (also the rebound size), percent mode |
| `WAIT_MONTHS` | Longest waits |
| `RESULT_MONTHS` | Result periods |
| `HEADLINE_WAIT_MONTHS`, `HEADLINE_RESULT_MONTHS` | Wait and result period selected when the workbook opens |
| `CASH_RATE` | Assumed yearly cash yield while waiting |
| `MIN_CASES` | Fewer cases than this is flagged |
| `CRASHES_EXCLUDED` | Deepest episodes left out on Robustness |

## Notes and limitations

Cash earns the yearly rate in `CASH_RATE` while waiting (currently 0%). Signals without a complete result period are left out, so recent episodes may be missing from longer horizons. Cases at different drawdown levels come from the same episodes, and their result periods can overlap. Daily closes only; no costs or taxes. Settings are at the top of `after_drawdown.py`; after changing them or the prices, re-run the script. Result tabs use formulas that look up the selection in Stats and Data. Stats, the Today block, the episode dates and the baseline are stored values, so editing Data does not recalculate Stats.

## Testing status

Run on a slice of the repository's S&P 500 file (`buy-high-vs-buy-low/^GSPC.csv`) and recalculated in LibreOffice. Over six selections, the checked cells on Summary, Path, Levels, Robustness and Episodes matched a separate calculation from the Data tab, with no formula errors. The Data rows were identical to the previous layout's. Not tested in Microsoft Excel. Sigma mode with a one-year window, all-history sigma and the peak ruler were each checked against a separate loop-based calculation of the signals and of value of waiting (9 checks per setting, no mismatches); percent mode gave a workbook identical to the version before sigma mode.
