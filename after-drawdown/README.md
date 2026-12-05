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
```

The file is saved as `results/after_drawdown_<ticker>.xlsx`; `--out` changes the name. The workbook has three tabs: After Drawdown, After Drawdown Data and Notes. At least about 300 daily prices are needed.

## How it works

1. Daily closing prices are loaded (`prices.py`).
2. History is split into episodes. An episode starts when the price falls below an all-time high and ends when it regains it.
3. The signal is the first close in each episode that reaches the drawdown level.
4. Four entry rules are replayed from that day: buy now, wait for lower, half and half, and wait for rebound.
5. Every rule is measured on the same later date.
6. All past cases are summarized in the workbook.

**Example (made-up figures):** the drawdown level is 20%, the further drop 10% and the longest wait 3 months. With a high of 100, the signal is a close at 80 or lower. If it closes at exactly 80, the waiting rule looks for 72 or lower. If buying now returns 15% and waiting returns 22% by the result date, the value of waiting is +7 points.

## Signal, terms and sheet sections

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

| Section | Content |
|---|---|
| 1. Today | Current drawdown and the deepest level already signalled, as of the last price date |
| 2. Choose a case | Yellow cells: drawdown level, result period, further drop and longest wait, used by sections 3 to 5; the result period also drives 5b, which has its own wait drop-down |
| 3. Value of waiting | Average, number of cases and share of cases where waiting won, for each further drop and wait |
| 4. What happens next | Chance of a further fall; fall first, rise first or neither (same size both ways); days to the lower price; cost when it never came; chance of regaining the old high |
| 5. Entry rules | The four rules side by side, including 5th percentile and worst case |
| 5b. Value of waiting map | One table with its own longest-wait drop-down: drawdown levels as rows, further drops as columns, average value of waiting in the cells, with a case count per row. Green = waiting did better, red = buying now did better (colour is capped at ±50%); grey italic rows have fewer than 10 cases; `n/a` = no cases, or a wait longer than the result period |
| 6. Every level | Buy-now results and value of waiting for each drawdown level, with an any-day baseline for the mean, median and % positive |
| 7. Robustness | Earlier and later half of the cases, and without the 3 deepest crashes |
| 8. Episodes | Dates, depth and duration of each fall |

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

Each cell in section 3a is the average of this figure over all past cases. A value of +30% is not a 30% return (both choices may have lost money), not the share of cases where waiting won (see 3c), and not an expected future gain. The examples assume cash earns 0% while waiting; a higher `CASH_RATE` adds interest to the waiting choice.

## What the wait columns (1M, 3M, 6M, 12M) mean

Each column is the **longest** you wait for the lower price. The result date stays the same: the selected number of months after the signal. If the drop has not arrived by the deadline, you buy at the deadline price. With a 12-month wait and a 12-month result, a miss means the money stays in cash for the whole period.

Columns differ because a longer wait gives the drop more time to arrive, and changes when and at what price you buy if it does not. A longer wait is not always better. Compare 4a (how often the drop arrived) with 4f (what a miss cost).

## Interpreting the results

Pick a case in the yellow cells, then ask these in order:

| Question | Section | How to read it |
|---|---|---|
| Is there enough evidence? | 3b | Fewer than 10 cases is weak |
| Did waiting pay on average? | 3a | Positive favors waiting; negative favors buying now |
| How often did it win? | 3c | A positive average with a low win rate means a few big wins carry it |
| Did the further drop come? | 4a, 4e | How often, and how many days it took |
| What did missing it cost? | 4f | Average value of waiting when the lower price never came |
| How bad could it get? | 5 | Compare the 5th percentile and worst case |
| Is it consistent? | 7 | The sign should hold across both halves and without the deepest crashes |

A high chance of a further drop does not by itself mean you should wait: the gain when it comes has to outweigh the cost when it does not.

Trust a result more when there are many cases, neighbouring grid cells agree and section 7 holds up. If these conflict, treat it as no clear edge. Half and half is then a compromise, not a proven winner.

## Which selections affect what

| Section | Driven by |
|---|---|
| 1 | The last price date in the data |
| 3 and 4 | Yellow drawdown level and result period; all further drops and waits are shown |
| 5 | All four yellow cells |
| 5b | Yellow result period and the map's own wait drop-down; all drawdown levels and further drops are shown |
| 6 and 7 | Fixed headline wait and result period (`HEADLINE_WAIT_MONTHS`, `HEADLINE_RESULT_MONTHS`; 3 and 12 months), whatever is selected |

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
| `DRAWDOWN_LEVELS` | Falls from the all-time high that trigger a signal |
| `FURTHER_DROPS` | Further falls to wait for (also the rebound size) |
| `WAIT_MONTHS` | Longest waits |
| `RESULT_MONTHS` | Result periods |
| `HEADLINE_WAIT_MONTHS`, `HEADLINE_RESULT_MONTHS` | Fixed case used by sections 6 and 7 |
| `CASH_RATE` | Assumed yearly cash yield while waiting |
| `MIN_CASES` | Fewer cases than this is flagged |
| `CRASHES_EXCLUDED` | Deepest episodes left out in section 7 |

## Notes and limitations

Cash earns the yearly rate in `CASH_RATE` while waiting (currently 0%). Signals without a complete result period are left out, so recent episodes may be missing from longer horizons. Cases at different drawdown levels come from the same episodes, and their result periods can overlap. Daily closes only; no costs or taxes. Settings are at the top of `after_drawdown.py`; after changing them or the prices, re-run the script. Sections 3 to 5b are live formulas on After Drawdown Data; sections 1 and 6 to 8 are stored values.

## Testing status

Run on slices of the repository's S&P 500 file (`buy-high-vs-buy-low/^GSPC.csv`). The cells of the value of waiting map (5b) matched a separate calculation from the data tab after recalculating in LibreOffice. Not every section was independently recalculated. Not tested in Microsoft Excel.
