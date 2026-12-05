# Holding-Period Risk Analyzer

`risk_distribution.py` takes the daily price history of one investment and writes a single Excel workbook describing its **historical holding-period risk**, with reports to help assess stops and profit targets.

## Contents

1. [Objective](#1-objective)
2. [Quick start](#2-quick-start)
3. [Methodology](#3-methodology)
4. [Workbook guide](#4-workbook-guide)
5. [Using the results](#5-using-the-results)
6. [Settings](#6-settings)
7. [Editing and recalculation](#7-editing-and-recalculation)
8. [Limitations](#8-limitations)
9. [Troubleshooting](#9-troubleshooting)
10. [Testing status](#10-testing-status)
11. [Stop testing lab](#11-stop-testing-lab)
12. [How the code works](#12-how-the-code-works)

---

## 1. Objective

To quantify the risk of holding an investment for a set period, using every available window in its price history. The program helps answer:

- How often did a holding period end in a loss, and how large was it?
- How bad were the worst outcomes?
- How far did the price fall **during** the holding period?
- When did the worst periods occur?
- After a fall of a given size, how did windows end, and how did holding compare with exiting?
- How would a fixed or trailing stop have changed the 1-year results?
- How high did prices go, and would selling at a target have beaten holding?
- After a market drawdown, did buying immediately or waiting for a lower price do better?
- With a stop and a target together, which came first, and what did the pair change?

The results describe the past. They are **not forecasts**, and the program does not recommend an investment, a stop or a target.

Holding periods by default: **1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 10Y**.

---

## 2. Quick start

### Install

You need Python 3 and these packages:

```bash
pip install -U yfinance pandas openpyxl
```

Keep **`risk_distribution.py`, `stop_lab.py`, `after_drawdown.py` and `prices.py` in the same folder**.

NumPy is installed with pandas.

### Run

Open a terminal in the folder that contains the script.

| Task | Command |
|---|---|
| Default ticker (`TICKER`, currently NVDA) | `python risk_distribution.py` |
| Another ticker | `python risk_distribution.py --ticker QQQ` |
| An index | `python risk_distribution.py --ticker "^GSPC"` |
| Your own price file | `python risk_distribution.py --csv prices.csv` |
| Price file with a chart label | `python risk_distribution.py --csv prices.csv --ticker "My Fund"` |
| Run the stop testing lab | `python risk_distribution.py --ticker SPY --stop-lab` |
| Skip the stop testing lab | `python risk_distribution.py --ticker SPY --no-stop-lab` |
| Set your loss limit | `python risk_distribution.py --ticker SPY --max-cvar 0.12` |
| Faster trial run | `python risk_distribution.py --ticker SPY --bootstrap 100` |
| Skip the bootstrap | `python risk_distribution.py --ticker SPY --bootstrap 0` |
| Entries above the 200-day MA | `python risk_distribution.py --ticker SPY --ma-filter above --ma-period 200` |
| Entries at or below the 100-day MA | `python risk_distribution.py --ticker SPY --ma-filter below --ma-period 100` |
| Any entry day | `python risk_distribution.py --ticker SPY --ma-filter all` |
| Choose the output name | `python risk_distribution.py --ticker SPY --out spy_risk.xlsx` |

Keep the quotes around symbols that contain `^`, and around labels that contain spaces.

### Output

Workbooks are saved in a `results` folder **next to the script**, even if you run it from another folder. The script creates the folder if needed.

```text
your-folder/
├── risk_distribution.py
├── stop_lab.py
├── after_drawdown.py
├── prices.py
├── README.md
└── results/
    └── risk_distribution_SPY.xlsx
```

Without `--out`, the file is named `risk_distribution_<label>.xlsx`, for example `risk_distribution_SPY.xlsx`. With `--out`, a file name alone (`spy_risk.xlsx`) also goes into `results`. A name that includes another folder (`reports/spy_risk.xlsx`) is saved there instead, relative to the folder you run the command from. A `--csv` path is also relative to that folder.

 Symbols other than letters, numbers, `-` and `_` are removed from the name. Filtered runs add the filter to the default name, for example `risk_distribution_SPY_above200MA.xlsx` or `risk_distribution_SPY_atbelow200MA.xlsx`. A custom `--out` name is used as given. A file with the same name is **overwritten**, so rename any copy you have edited.

### CSV format

The file needs a `Date` column and an `Adj Close` or `Close` column. If both price columns exist, `Adj Close` is used. Column names are case-sensitive.

```csv
Date,Adj Close
2020-01-02,100.00
2020-01-03,101.25
```

The two rows only show the layout. A real file needs at least 300 usable **daily** prices. Use unambiguous dates (`YYYY-MM-DD`) and plain numbers without currency signs or thousands separators.

---

## 3. Methodology

### 3.1 Price data

| Item | Treatment |
|---|---|
| Download source | Yahoo Finance through the `yfinance` package, maximum available daily history |
| Price used | Adjusted close (`auto_adjust=True`), which accounts for splits and dividends where Yahoo's data does |
| Price indexes | An index such as `^GSPC` excludes dividends, so do not compare it directly with a dividend-adjusted fund |
| Today's price | Excluded from downloads, by your computer's date. CSV files are used as supplied |
| Cleaning | Prices sorted by date. Blank, non-numeric and non-positive prices are removed. For duplicate dates, one row is kept, so remove duplicates from a CSV yourself |

Missing trading days are not detected or filled. Check your data for gaps and unusual jumps.

### 3.2 Windows

Each window has a fixed **calendar length**. Its end date moves forward **one trading day at a time**.

1. Choose an end date.
2. Go back the holding period, in calendar months, to find the target start date.
3. If there is no price on that date, use the last earlier date that has one.
4. Calculate the return.
5. Move to the next end date.

No window is calculated if the history does not reach the target start date. Because windows are set by end date, some start dates are used more than once and others not at all. At a shorter month-end, the target moves to that month's last day.

A holding period is left out if it has fewer than 60 windows.

### 3.3 Returns

| Measure | Formula |
|---|---|
| Holding-period return | `end price / start price - 1` |
| Annualized return (`m` months, 12 or more) | `(1 + return) ^ (12 / m) - 1` |

Returns are **cumulative** unless labelled annualized. Periods under 1 year are not annualized, because that would assume the short-period result repeats all year.

### 3.4 Distribution

All windows of the same length, across the full history, form one distribution. Each window has equal weight.

- **Percentiles** use Excel's `PERCENTILE`, which interpolates between observations.
- **Standard deviation** is the sample standard deviation (`STDEV`) of holding-period returns. It is not annualized.
- **Skew** below zero indicates a longer left (loss-side) tail by this measure.
- **Excess kurtosis** above zero indicates heavier tails or a sharper peak relative to a normal distribution. Read it alongside the actual tail results.
- **Historical frequency** is the number of windows meeting a condition divided by all windows. The workbook calls this "chance".

### 3.5 Tail risk

| Measure | Meaning |
|---|---|
| 95% VaR | The loss at the 5th-percentile return |
| 95% CVaR | The average of the worst 5% of windows, shown as a loss |
| 99% VaR / CVaR | The same measures for the worst 1% |

For CVaR, the number of tail windows is rounded up, and returns tied at the cutoff are included.

These figures come directly from windows of the stated length. No normal distribution is assumed, and daily risk is not scaled to longer periods. On Risk Summary, losses are positive numbers, and a negative loss (a gain) is shown as 0%. VaR is **not** the maximum possible loss.

### 3.6 Risk during the window

Both measures use daily closing prices, from the start date to the end date.

| Measure | Formula | Question answered |
|---|---|---|
| Lowest vs entry | `lowest close / start price - 1` | How far below my purchase price did it go? |
| Maximum drawdown | Lowest value of `close / highest close so far - 1` | What was the largest fall from a high? |

"Highest close so far" restarts at the beginning of each window. Example with made-up prices **100 → 120 → 90 → 110**: ending return **+10%**, lowest vs entry **-10%**, maximum drawdown **-25%**.

### 3.7 Overlap

Neighboring windows share most of their prices, so one market crash can appear in many of them. **Thousands of windows are not thousands of independent observations.**

**Approx. non-overlapping periods** is the time between the first and last window end dates, in years (days / 365.25), divided by the holding period in years. It is a rough guide to how much separate history there is. It is not a statistical effective sample size.

### 3.8 Stop analysis

By default, this applies to 1-year windows. Each window is calculated with and without a stop.

| Item | Rule |
|---|---|
| Fixed stop | Triggers when the close is the chosen distance or more below the entry price |
| Trailing stop | Triggers when the close is the chosen distance or more below the highest close since entry |
| Exit price | The **first close** that meets the trigger, which can be well past the stop level |
| After exit | Cash earning 0% until the window ends. No re-entry |
| No trigger | Held to the end of the window |
| Default distances | 5%, 7.5%, 10%, 12.5%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 70% |

Costs, taxes, extra slippage and intraday triggers are not included.

Results across all windows are on Stop Analysis. Results for the stopped windows alone are on After the Hit.

### 3.9 Moving-average entry filter

Controls which windows are tested, based on the price **on the day the window starts**.

| Mode | A window is tested if |
|---|---|
| `all` | Any start day (no filter) |
| `above` | Start-day close is **above** its moving average |
| `below` | Start-day close is **at or below** its moving average |

- The average is a **simple** moving average of the last `MA_PERIOD` **trading days**, including the start day's close. It uses no later prices. The test assumes you can still enter at that same close. In practice, a signal confirmed at the close may only be traded later.
- The condition is checked **only at entry**. The price may cross the average during the window. Crossing does not end a window or trigger a stop.
- The first `MA_PERIOD - 1` days have no full average, so they are excluded in `above` and `below`. These two modes together cover every window that starts after that point.
- The filter applies to all holding periods and to Risk Summary, MAE Analysis, Drawdown Analysis, After the Hit, Distribution, Worst Periods, Stop Analysis, MFE Analysis, After the Target, Target Analysis, First Hit, Stop-Target Analysis and the stop testing lab. "Full history" and "all windows" then mean all **qualifying** windows.
- A holding period needs at least 60 qualifying windows. The stop lab needs at least 750 after its volatility warm-up. Otherwise they are left out. With fewer windows, some decades may not be eligible, and the walk-forward test may have fewer years or not run.
- **Approx. non-overlapping periods** becomes a count of qualifying windows that do not overlap, because dividing the date span by the holding period would overstate the evidence.
- **Bootstrap:** the average is recalculated on each resampled history and only matching start days are tested. A history with fewer than 20 matching starts is redrawn, and the number of redraws is printed. This favors histories with enough matching days. If redraws become too frequent, the bootstrap is skipped. Because it joins blocks of returns, it can break trends, so be especially cautious with filtered bootstrap results.
- **Crisis tests** still identify declines from the full price history.
- The **Data** tab keeps all prices. Non-qualifying windows are blank. Two columns at the far right show the average (a formula) and whether each day qualifies. Which windows are included is fixed when the script runs, so re-run after changing prices or the period.

Differences between `above` and `below` are historical, can come from only a few episodes, and do not show that the average caused them. Trying many periods and keeping the best one can fit chance patterns. Choose the period before looking at results, or check that nearby periods agree.

### 3.10 Target analysis

A **target** (take-profit) sells once a gain is reached. The reports follow the same three questions as for stops. By default, the comparison with selling applies to 1-year windows (`STOP_MONTHS`).

| Term | Definition |
|---|---|
| MFE (highest vs entry) | `highest close in window / entry price - 1`. Zero or positive |
| Gain given back | `MFE - ending return`, in percentage points of the **entry** price. Zero or positive |
| R (held return) | Return from entry to the **end** of the window without a target |
| Hit | A daily close is the target or more above entry |

Example with made-up prices **100 → 150 → 90 → 120**: R is **+20%**, MFE **+50%**, given back **30 points**. A 25% target hits at the close of 150 and is recorded as **+25%**.

| Item | Rule |
|---|---|
| Trigger | First daily **close** at or above the target |
| Sale price | **Exactly the target**, so any overshoot is ignored (150 above is recorded as 125) |
| After the sale | Cash earning 0% to the end of the window. No re-entry |
| No hit | Held to the end |
| Not included | Stops (see [3.11](#311-stop-and-target-together)), trailing targets, partial sales, costs, taxes, slippage, intraday highs |

**About the sale price.** Counting the sale at the target approximates a resting sell limit order, but it is not a simulation of one. An order would also fill on days where only the intraday high reaches the target, and could fill above the target after a price gap. The rule also records a sale at the target after seeing a higher close, which could not be traded that way. The column **Benefit if sold at trigger close** shows how much the answer changes if the trigger close is used instead. That is a sensitivity check, not a tradable fill.

Because the exit return is always the target:

- **% ending below target** is also the share of hit windows where selling did better.
- **Target benefit when hit** = `target - mean R of hit windows`.

### 3.11 Stop and target together

Each stop in `STOP_LEVELS` is paired with each target in `TARGET_LEVELS`, for the stop holding period. Fixed and trailing stops are tested separately.

| Item | Rule |
|---|---|
| Which exit | **Whichever triggers first**, on daily closes. The other is then cancelled |
| Stop sale | At the close that triggered it, which can be **below** the stop level |
| Target sale | Exactly at the target, even if the close was higher |
| Neither | Held to the end of the window |
| After a sale | Cash at 0%. No re-entry, costs, taxes or slippage |

One close cannot trigger both: the first close at a target is above the entry price and is a new high, so neither kind of stop is triggered by it.

Example with made-up prices **100 → 88 → 130 → 105**, using a 10% fixed stop and a 25% target: the **stop is first**, selling at 88 (-12%). The price later reaches the target, and holding ends at +5%. So this window counts as "later reached the target", and selling at the stop did **worse** than holding by 17 points.

The two sale rules are not symmetrical. A stop includes any overshoot against you, while a target ignores any overshoot in your favor. Real orders can fill differently; see **About the sale price** in [section 3.10](#310-target-analysis).

---

## 4. Workbook guide

### Where to find what

| Question | Tab |
|---|---|
| How did holding periods **end**? | Risk Summary, Distribution, Worst Periods |
| **How deep** did prices fall on the way? | MAE Analysis (from entry), Drawdown Analysis (from a high) |
| **Once a level was reached, what happened next?** | After the Hit |
| **The market is some % below its high: buy now or wait?** | After Drawdown |
| How did a stop affect results **across all windows**? | Stop Analysis |
| Does a stop choice survive harder tests? | The five stop lab tabs |
| **How high** did prices go, and how much was given back? | MFE Analysis |
| Once a **target** was reached, was selling better? | After the Target |
| How did a target affect results across all windows? | Target Analysis |
| With both, **which was hit first**, and was selling then better? | First Hit |
| What did each **stop and target pair** change? | Stop-Target Analysis |

For targets, read: **MFE Analysis → After the Target → Target Analysis** ([5.4](#54-decide-whether-to-use-a-target)).

For both together, first read the stop and target tabs on their own, then **First Hit → Stop-Target Analysis** ([5.5](#55-combine-a-stop-and-a-target)).

For stops, read in this order: **depth → after the hit → effect of the stop → robustness**. Fixed stops go with MAE (fall from entry). Trailing stops go with drawdown (fall from the highest close since entry). Risk Summary repeats a few depth figures as an overview.

### All tabs, in workbook order

| Tab | Purpose | When it appears |
|---|---|---|
| [Risk Summary](#41-risk-summary) | Main risk results for all holding periods | Always |
| [Stop Scorecard](#411-stop-lab-tabs) | Rule-based shortlist of stops | Stop lab on |
| [MAE Analysis](#42-mae-analysis) | How far prices fell below entry | Always |
| [Drawdown Analysis](#43-drawdown-analysis) | How far prices fell from a high | Always |
| [After the Hit](#44-after-the-hit) | What happened after a level was reached | Always (part 1 needs the stop holding period) |
| [After Drawdown](#418-after-drawdown) | Buy now or wait, after a fall from the all-time high | Switch on, and at least one case is complete |
| [After Drawdown Data](#418-after-drawdown) | One row per signal and combination of result period, wait and further drop | With After Drawdown |
| [Stop Analysis](#45-stop-analysis) | Effect of fixed and trailing stops | Stop holding period included |
| [Stop Stress Tests](#411-stop-lab-tabs) | Worse execution and tail concentration | Stop lab on |
| [Stop Periods & Crises](#411-stop-lab-tabs) | Results by decade and without major crises | Stop lab on |
| [Stop Bootstrap](#411-stop-lab-tabs) | Uncertainty from resampled histories | Stop lab on |
| [Stop Walk Forward](#411-stop-lab-tabs) | Choosing stops from past data only | Stop lab on |
| [MFE Analysis](#412-mfe-analysis) | How far prices rose above entry and gain given back | Always |
| [After the Target](#413-after-the-target) | Holding compared with selling at a target | Always (part 1 needs the stop holding period) |
| [Target Analysis](#414-target-analysis) | Effect of each target | Stop holding period included |
| [First Hit](#416-first-hit) | Which of stop or target came first, and what happened later | Stop holding period included |
| [Stop-Target Analysis](#417-stop-target-analysis) | Effect of each stop and target pair | Stop holding period included |
| [Distribution](#46-distribution) | Histograms and cumulative frequencies | Always |
| [Worst Periods](#47-worst-periods) | Worst historical windows and their dates | Always |
| [Data](#48-data) | Prices and results for every window | Always |
| [Stop Data](#49-stop-data) | Results of every fixed and trailing stop for every window | Stop holding period included |
| [Target Data](#415-target-data) | Result of every target for every window | Stop holding period included |
| [Notes](#410-notes) | Data source, run date and assumptions | Always |

The stop holding period (`STOP_MONTHS`) must be in `HOLDING_MONTHS` and have enough history. The lab also needs to be switched on ([section 11](#11-stop-testing-lab)).

### 4.1 Risk Summary

One column per holding period. **Start here.**

| Section | What it shows | How to read it |
|---|---|---|
| Sample | Window count and approx. non-overlapping periods | Low non-overlapping counts mean limited evidence |
| Distribution of holding-period return | Mean, median, standard deviation, skew, excess kurtosis, worst, best, and percentiles 1, 5, 10, 25, 75, 90, 95, 99 | A 5th percentile of X means about 5% of windows were at or below X |
| Chance of ENDING with a loss | Any loss, and losses worse than each `STOP_LEVELS` size | Looks only at the end of each window |
| Tail risk | VaR and CVaR at 95% and 99% | Positive numbers are losses |
| Annualized returns | Median, 5th percentile, 1st percentile, worst | "n/a" below 1 year |
| Fall below entry price | Share of windows down each `STOP_LEVELS` distance or more at some point; median, 5th-percentile and worst lowest point | Includes windows that later recovered |
| Peak-to-trough drawdown | Median, severe (5th percentile) and worst drawdown; share of windows with a drawdown of each `STOP_LEVELS` size or more | More negative means a deeper fall |

### 4.2 MAE Analysis

**How deep did prices fall below the entry price?** Maximum Adverse Excursion (MAE) is the lowest daily **close** in a window relative to its entry price. It is zero or negative. One column per holding period, with no stops applied.

| Section | Shows |
|---|---|
| MAE distribution: all windows | Windows, share never below entry, mean, median, standard deviation, the depth that 75%, 90%, 95% and 99% of windows did not exceed, and worst |
| Chance of falling this far | Share of all windows that fell each `STOP_LEVELS` distance or more |
| MAE of windows that ended up / ended flat or down | Count, mean, median, the same depth figures and worst, for each group |
| Of windows in each group: share that fell this far | Share of eventual winners, and of flat or losing windows, that reached each level |

`share that fell` answers "how many winners would a fixed stop at this level have triggered on?". What happened **after** a level was reached is on After the Hit. Winners and losers are known only after a window ends. A dash means the group has no windows.

### 4.3 Drawdown Analysis

**How large were the falls from a high?** Same layout as MAE Analysis, using **maximum drawdown**: the largest fall from the highest close so far in the window to a later close. Because MAE is measured from the entry price, max drawdown is always at least as deep. "Never below entry" becomes "never closed below an earlier high". Its shares by outcome relate to trailing stops.

Statistics are formulas based on the max drawdown columns in Data, which are values calculated by the script.

### 4.4 After the Hit

**Once a window reached a level, what happened next?** In this tab, **R is the return from entry to the end of the window**, for both fall-from-entry and drawdown levels. A window is "hit" if a daily close reached the level at any point.

**Part 1: holding compared with exiting** (stop holding period only). One table for **fixed** stops and one for **trailing** stops, with one row per level.

| Column | Meaning |
|---|---|
| Windows hit, % of windows hit | How often the level was reached |
| Separate hit episodes | Number of hit windows that do not overlap. A rough guide to how much separate evidence there is, not a count of independent events |
| Mean R, Median R | Where hit windows ended **if held** |
| P(R > 0) | Share of hit windows that ended with a gain if held |
| Average gain (R > 0), Average return when flat or down | Mean R within each of those two groups |
| 5th, 95th percentile R | Lower and upper range of held results |
| Average exit return | Mean return from entry to the exit: the first close at or past the level |
| Average price return after exit | Average, window by window, of `end price / exit price - 1`. Below zero means the price ended lower than the exit |
| Stop benefit when hit | Average exit return minus Mean R. **Positive means the stop did better on average** |
| % of hits where stop helped | Share of hit windows where exiting ended higher than holding |
| Benefit: 1st half, 2nd half | Stop benefit in the earlier and later halves of the windows |

**How to read it**

- Write Mean R of hit windows as `E[R | hit]`. **`E[R | hit] < 0` does not show that a stop helps.** The stop raises the average only if `E[exit return | hit] > E[R | hit]`. Made-up example for a 20% stop: held `-8%`, exit `-21%`. Holding lost money, yet stopping was 13 points worse.
- Price return after exit and stop benefit can have **different signs**, because one averages ratios and the other averages differences in returns from entry.
- `mean change vs no stop (Stop Analysis) = % of windows hit x stop benefit when hit`. For example, 25% hit with a benefit of +8 points gives +2 points.
- A stop can lower the mean and still reduce large losses. Check CVaR and the worst result on Stop Analysis.

**Part 2: if held, every holding period.** Windows hit, Mean R, Median R and P(R > 0), as separate tables for falls below entry (MAE) and drawdowns. No exit comparison is made here.

All figures assume cash earns 0% after an exit, with no costs, slippage or re-entry. Windows overlap, so even many hits can come from one crash. Picking the best-looking level afterwards uses hindsight. A dash means there are no windows to measure.

### 4.5 Stop Analysis

**How did each stop change results across all windows?** One table for **fixed** stops and one for **trailing** stops. Each begins with a **No stop** row for comparison.

| Column | Meaning |
|---|---|
| Stop distance | Percentage below entry (fixed) or below the high since entry (trailing) |
| % windows stopped | Share of windows where the stop triggered |
| Mean return / Median return | Average and middle result using this rule |
| % ending with a loss | Share of all windows with a return below zero |
| 5th percentile | Lower-tail return cutoff |
| 95% CVaR | Average loss in the worst 5%. Here a **negative number means a gain** |
| Worst | Lowest return. A stop does not guarantee a better worst result |
| Mean change vs no stop | Mean with the stop minus mean without it, in percentage points |
| Mean / CVaR | Mean return per unit of tail loss. "n/a" if CVaR is zero or negative |
| Mean / CVaR: 1st half, 2nd half | The same ratio for the earlier and later halves of the windows |

A dash means the measure does not apply. Results for the stopped windows alone are on After the Hit.

### 4.6 Distribution

Each holding period has a table and a full-history histogram.

| Item | Meaning |
|---|---|
| First edge | Upper limit of the lowest, open-ended bin (editable) |
| Bin width | Width of each regular bin (editable) |
| From / To (below) | A bin includes its lower limit and excludes its upper limit |
| Bin | Chart label, usually the lower limit. `<` and `>=` mark the two end bins |
| Windows | Number of windows in the bin |
| Frequency | Share of all windows in the bin |
| Cumulative | Share of all windows below the bin's upper limit; the last row is 100% |

The horizontal and vertical scales differ between charts, so check them before comparing holding periods.

### 4.7 Worst Periods

Up to five windows with the lowest ending returns for each holding period: rank, start date, end date, return, lowest vs entry and maximum drawdown.

Windows within each list do not overlap (one may start on the day another ends). This stops one episode filling the list with near-identical dates. A single long crisis can still appear more than once. The list is ranked by **ending return**, so it may miss the windows with the deepest drawdowns. It can include positive returns if there were few or no further losing windows to choose.

### 4.8 Data

Each row is a trading date. `Date` and `Adj. price` come first, followed by four columns per holding period. The window **ends** on the row's date.

| Column | Meaning |
|---|---|
| `return` | Cumulative holding-period return |
| `annualized` | Annualized return; blank below 1 year |
| `lowest vs entry` | Lowest close relative to the starting price |
| `max drawdown` | Largest peak-to-trough fall within the window |

At the far right are two more columns per holding period: `highest vs entry` (MFE) and `given back` (highest vs entry minus return).

Cells are blank where there is not enough earlier history. With CSV input, the `Adj. price` column holds whichever price column was used, even if it was not adjusted.

### 4.9 Stop Data

Each row is one window in the stop analysis. It shows the end date and the **No stop** return, then two columns for every stop rule:

- **return:** result using that rule
- **hit:** `1` if the stop triggered, `0` if not

### 4.10 Notes

Records the instrument, data source, run date, main definitions and exclusions. **Check it before relying on or sharing a workbook.** For CSV input, confirm yourself whether the prices include adjustments.

### 4.11 Stop lab tabs

These test the `STOP_MONTHS` holding period with fixed, trailing and volatility stops. Details are in [section 11](#11-stop-testing-lab).

| Tab | Question it answers | Main contents |
|---|---|---|
| Stop Scorecard | Which rules pass my loss limit? **Start here for the lab** | Editable loss limit and required tests, pass and neighbor flags, ranking ([11.3](#113-stop-scorecard-start-here)) |
| Stop Stress Tests | What if execution is worse? How concentrated is the tail? | Next-day fill, slippage, cash interest, worst-tail episodes, non-overlapping schedules ([11.4](#114-stop-stress-tests)) |
| Stop Periods & Crises | Does a result depend on one period? | Decade results and removal of major declines ([11.5](#115-stop-periods--crises)) |
| Stop Bootstrap | How much could results vary? | Resampled tail loss, mean change and how often each rule is picked ([11.6](#116-stop-bootstrap)) |
| Stop Walk Forward | Did choosing from past data work later? | Yearly choices and their later results ([11.7](#117-stop-walk-forward)) |

Some lab columns, such as % stopped, repeat figures from the tabs above so that each lab table can be read on its own. Lab windows start after a volatility warm-up, so figures can differ slightly.

### 4.12 MFE Analysis

**How high did prices go above entry, and how much was given back?** One column per holding period, with no targets applied. It mirrors MAE Analysis.

| Section | Shows | Helps answer |
|---|---|---|
| MFE distribution: all windows | Share never above entry, windows, mean, median, the value that 75%, 90%, 95% and 99% of windows did not exceed, largest, standard deviation | What size of rise is typical or rare? |
| Chance of rising this far | Share of windows that reached each `TARGET_LEVELS` gain | How often would a target be used? |
| MFE of windows that ended up / flat or down | The same statistics for each group | Did losing windows offer a gain first? |
| Of each group: share that rose this far | Share of eventual winners, and of losers, that reached each gain | How many losers would a target have turned into gains? How many winners would it have capped or sold early? |
| Gain given back (all, and by outcome) | Count, mean, median, percentiles and largest | How much of the highest point was usually gone by the end? |

Gain given back is measured from the highest close, which is known only afterwards. **No target can be expected to sell at the high**, so a large figure does not by itself show that a target helps.

### 4.13 After the Target

**Once a window reached a target, was selling better than holding?**

**Part 1** (stop holding period), one row per target:

| Column | Meaning |
|---|---|
| Windows hit, % of windows hit | How often the target was reached |
| Separate hit episodes | Hit windows that do not overlap. A rough guide to the amount of separate evidence |
| Median days to target | Calendar days from entry to the trigger close |
| Median days left after it | Calendar days from the trigger close to the window end. This is the time spent in 0% cash |
| Mean R, Median R, 5th and 95th percentile R | How hit windows ended **if held** |
| % ending below target (selling helped) | Share of hit windows where holding ended below the target |
| % ending flat or down | Share of hit windows where the gain was completely lost or worse |
| Exit return | The target itself |
| Target benefit when hit | `target - mean R`. **Positive means selling did better on average** |
| Benefit: 1st half, 2nd half | The same benefit in the earlier and later windows |
| Benefit if sold at trigger close | `mean trigger-day close return - mean R` (sensitivity check) |

The two median-days columns are separate medians, so they need not add up to the window length.

**Part 2** covers every holding period without a target: windows hit, mean R, median R, % ending below the target, and % ending flat or down.

### 4.14 Target Analysis

**What did each target change across all windows?** The first row is **No target**.

| Column | Meaning |
|---|---|
| % windows reaching it | Share of windows where the target was used |
| Mean return, Median return | Average and middle result with the target |
| % ending with a loss | Share of all windows below zero |
| 5th percentile, 95th percentile | Lower and upper ranges. Compare the 95th with No target to see upside given up |
| 95% CVaR | Average loss in the worst 5%. A negative number means a gain |
| Worst, Best | Lowest and highest results |
| Mean change vs no target | Mean with the target minus mean without |
| Mean / CVaR, and both halves | Mean return per unit of tail loss; "n/a" if CVaR is zero or negative |

A window that hits is recorded at the target, and a window that never hits ends below it. So **Best** can be no higher than the target, and equals it if any window hit.

### 4.15 Target Data

One row per window in the stop holding period: end date, **No target** return, then five columns for each target. Blank cells mean the target was not reached.

| Column | Meaning |
|---|---|
| `return` | Result using the target |
| `hit` | `1` if reached, `0` if not |
| `trigger close` | Return at the close that triggered the sale |
| `days to target` | Calendar days from entry to the trigger |
| `days left` | Calendar days from the trigger to the window end |

### 4.16 First Hit

**With a stop and a target together, which came first, and was selling then better than holding?**

Each table is a **grid**: stop levels down the side and target levels across the top. The list at the top of the tab links to each section. All fixed-stop grids come first, then all trailing-stop grids. The tab's title shows the number of windows. `-` means no window was in the group.

**1. Which came first?**

| Grid | Meaning |
|---|---|
| % of windows: STOP first, TARGET first, NEITHER hit | The three shares add to 100%. Windows in the first group = share x number of windows |
| Separate episodes: stop first, target first | Windows in the group that do not overlap. A rough guide to the amount of evidence |
| Median calendar days to the stop, when stop first | Time from entry to the triggering close |
| Median calendar days to the target, when target first | The same for the target |

**2a. When the stop came first.** "Held" and "later" describe what would have happened with **no sale**.

| Grid | Meaning |
|---|---|
| % that later reached the target | Windows the stop took out before the target would have been reached |
| Mean return from selling at the stop | Average actual sale result, including overshoot |
| Mean return if held to the end | Average result of the same windows with no exit |
| Stop benefit | `sale - held`. **Positive means selling did better on average** |
| % of stop-first windows where selling did better | Share where holding ended below the sale result |

Reaching the target later does not mean the window **ended** there. Use the held return to see where it ended.

**2b. When the target came first.**

| Grid | Meaning |
|---|---|
| % that later triggered the stop | Share where the stop rule would have triggered after the target. A trailing stop is measured from the highest close since entry |
| Mean return if held to the end | Average result of these windows with no exit |
| Target benefit | `target - held`. **Positive means selling did better on average** |
| % of target-first windows where selling did better | Share where holding ended below the target |

### 4.17 Stop-Target Analysis

**What did each pair change across all windows?** The layout matches First Hit, with a contents list, then fixed and trailing stops.

**Results grids** have one extra row and column for comparison:

| Position in the grid | What it is |
|---|---|
| `No stop` row, `No target` column (the corner) | No exit: held to the end |
| `No stop` row | Each target **alone** |
| `No target` column | Each stop **alone** |
| All other cells | The pair together |

The measures are mean return, median return, % ending with a loss, 5th percentile, 95% CVaR (a negative number means a gain), and Mean / CVaR for all windows and each half (`n/a` if CVaR is zero or negative). The single-exit cells match [Stop Analysis](#45-stop-analysis) and [Target Analysis](#414-target-analysis).

**Mean change grids** show differences in mean return, in percentage points:

| Grid | Question |
|---|---|
| vs NO EXIT | Did the pair raise or lower the mean compared with holding? |
| vs the STOP ALONE | What did **adding the target** to this stop do? |
| vs the TARGET ALONE | What did **adding the stop** to this target do? |

These link to First Hit: `mean change vs no exit = share stop first x stop benefit + share target first x target benefit`. Windows with neither exit are unchanged. A group with a share of 0% adds nothing.

Both tabs contain **values calculated by the script**, not formulas. There is no data tab listing each window for each pair, so a cell cannot be traced inside Excel.

---

### 4.18 After Drawdown

**Question:** the market is some % below its all-time high. Buy now, or wait?

#### How it works

1. Daily closing prices are loaded (`prices.py`).
2. History is split into episodes. An episode starts when the price falls below an all-time high and ends when it regains it.
3. The signal is the first close in each episode that reaches the drawdown level.
4. Four entry rules are replayed from that day: buy now, wait for lower, half and half, and wait for rebound.
5. Every rule is measured on the same later date.
6. All past cases are summarized in the workbook.

**Example (made-up figures):** the drawdown level is 20%, the further drop 10% and the longest wait 3 months. With a high of 100, the signal is a close at 80 or lower. If it closes at exactly 80, the waiting rule looks for 72 or lower. If buying now returns 15% and waiting returns 22% by the result date, the value of waiting is +7 points.

#### Running it

**Run on its own** (only these tabs plus a short Notes tab):

```bash
python after_drawdown.py                       # TICKER in after_drawdown.py
python after_drawdown.py --ticker ^GSPC
python after_drawdown.py --csv prices.csv
```

The file is saved as `results/after_drawdown_<ticker>.xlsx`; `--out` changes the name. On its own, the ticker and drawdown levels come from `TICKER` and `DRAWDOWN_LEVELS` in `after_drawdown.py`. In the full report, the ticker is the report's and the drawdown levels are `STOP_LEVELS`.

**On/off switch (full report):** `RUN_AFTER_DRAWDOWN` in `risk_distribution.py` (default `True`). For a single run use `--after-drawdown` or `--no-after-drawdown`. When off, After Drawdown and After Drawdown Data are not created. `after_drawdown.py` must stay in the folder either way.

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
| 2. Choose a case | Yellow cells: drawdown level, result period, further drop and longest wait, used by sections 3 to 5; the result period also drives 5b |
| 3. Value of waiting | Average, number of cases and share of cases where waiting won, for each further drop and wait |
| 4. What happens next | Chance of a further fall; fall first, rise first or neither (same size both ways); days to the lower price; cost when it never came; chance of regaining the old high |
| 5. Entry rules | The four rules side by side, including 5th percentile and worst case |
| 5b. Value of waiting maps | One table for each longest wait: drawdown levels as rows, further drops as columns, average value of waiting in the cells, with a case count per row. Green = waiting did better, red = buying now did better (colour is capped at ±50%); grey italic rows have fewer than 10 cases; `n/a` = no cases, or a wait longer than the result period |
| 6. Every level | Buy-now results and value of waiting for each drawdown level, with an any-day baseline for the mean, median and % positive |
| 7. Robustness | Earlier and later half of the cases, and without the 3 deepest crashes |
| 8. Episodes | Dates, depth and duration of each fall |

#### What value of waiting means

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

#### What the wait columns (1M, 3M, 6M, 12M) mean

Each column is the **longest** you wait for the lower price. The result date stays the same: the selected number of months after the signal. If the drop has not arrived by the deadline, you buy at the deadline price. With a 12-month wait and a 12-month result, a miss means the money stays in cash for the whole period.

Columns differ because a longer wait gives the drop more time to arrive, and changes when and at what price you buy if it does not. A longer wait is not always better. Compare 4a (how often the drop arrived) with 4f (what a miss cost).

#### Interpreting the results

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

#### Which selections affect what

| Section | Driven by |
|---|---|
| 1 | The last price date in the data |
| 3 and 4 | Yellow drawdown level and result period; all further drops and waits are shown |
| 5 | All four yellow cells |
| 5b | Yellow result period only; all drawdown levels, further drops and waits are shown |
| 6 and 7 | Fixed headline wait and result period (`HEADLINE_WAIT_MONTHS`, `HEADLINE_RESULT_MONTHS`; 3 and 12 months), whatever is selected |

#### Cautions

- Assets with short or very volatile histories, such as `BTC-USD`, may give results at small drawdown levels and drops that are mostly noise.
- With many combinations, some will look good by chance.
- Only daily closes are used. A real limit order could fill differently.
- Past frequencies are not forecasts.

**Notes:** cash earns the yearly rate in `CASH_RATE` while waiting (currently 0%). Signals without a complete result period are left out, so recent episodes may be missing from longer horizons. Cases at different drawdown levels come from the same episodes, and their result periods can overlap. The MA filter is not applied. Daily closes only; no costs or taxes. Settings are at the top of `after_drawdown.py`; after changing them or the prices, re-run the script. Sections 3 to 5b are live formulas on After Drawdown Data; sections 1 and 6 to 8 are stored values.

---

## 5. Using the results

### 5.1 Check the data

1. On Notes, check the instrument and source.
2. On Risk Summary, check the first and last price dates.
3. Compare several prices or annual returns with another source.
4. Investigate unusually large moves in Data.

### 5.2 Assess risk

1. **Sample:** how much separate history is there?
2. **Ending loss:** how often did losses occur?
3. **Tail risk:** review 95% CVaR and the worst return.
4. **During the window:** could you have tolerated the falls and drawdowns? See MAE Analysis and Drawdown Analysis.
5. **Distribution:** look at the shape and the loss side.
6. **Worst Periods:** which market events drive the results?

A result of 0% means the event did not occur in these windows. It does **not** mean the risk is zero. To compare investments, run each one separately using the same date range (for example, with trimmed CSV files).

### 5.3 Compare stops

Start with **Stop Scorecard** ([section 11](#11-stop-testing-lab)), which applies these ideas to more stop rules.

1. Decide your loss limit **before** looking at results, for example a maximum 95% CVaR.
2. Remove choices that fail it, including No stop if applicable. Check the worst result too.
3. On MAE or Drawdown Analysis, check how often eventual winners reached each level.
4. On After the Hit, compare the average exit return with the mean return if held, and check the number of separate hit episodes.
5. On Stop Analysis, compare the mean return given up and the change in tail loss.
6. Prefer stable results across neighboring distances over one isolated winner.
7. Compare both halves. This is a stability check, not a test on unseen data.

Do not pick a stop only because it has the highest Mean / CVaR. If no stop meets your limit, consider a smaller position or a different investment.

### 5.4 Decide whether to use a target

The workbook gives **no verdict**, because the choice depends on how you value lost upside against lower risk. Decide what you want from a target **before** looking: a higher average, smaller losses, or more frequent gains.

**Read in this order**

| Step | Where | Question |
|---|---|---|
| 1 | MFE Analysis | Is the target reached often enough to matter? How many eventual losers reached it, and how many winners? |
| 2 | After the Target | Is the benefit positive? How many separate hit episodes support it? |
| 3 | Target Analysis | How much did the mean change? What happened to the 95th percentile, CVaR and % ending with a loss? |
| 4 | After the Target and Target Analysis | Does it hold in both halves, at nearby targets and with the other entry filters you chose in advance? |

**Worked example (made-up numbers).** With a 20% target, suppose half of all windows hit it. Of the hit windows, 60% end at +5% if held and 40% end at +60%.

| Measure | Value |
|---|---|
| % ending below target | 60%: selling did better **most** of the time |
| Mean R of hit windows | `0.6 x 5% + 0.4 x 60% = +27%` |
| Target benefit when hit | `20% - 27% = -7` points |
| Mean change vs no target | `50% x -7 = -3.5` points |

The target "wins" more often than it loses, yet **lowers the average**, because the missed gains are larger than the saved ones. Separately, a positive mean R (+27%) says nothing by itself: what matters is whether it is above or below the target.

**Interpreting common patterns**

| Pattern | What it means |
|---|---|
| Benefit above 0 | Selling raised the average of hit windows, and so of all windows |
| Benefit below 0, % ending below target above 50% | Many small savings, outweighed by fewer large missed gains |
| Lower mean but lower CVaR or fewer losses | A trade-off, not automatically good or bad |
| CVaR unchanged | The worst windows may never have reached the target. A target gives them no protection |
| Mean / CVaR above No target | With cash at 0%, putting a smaller fixed share into the investment leaves this ratio unchanged. A higher ratio therefore did something that simply investing less would not. Applies only when mean and CVaR are positive, and it is a historical result |
| Benefit changes sign between halves | The result depends on the period |
| Large "Benefit if sold at trigger close" gap | The answer is sensitive to the assumed sale price |
| Few separate episodes | Too little separate evidence to rely on, however many windows hit |

**Cautions**

- The identity `mean change = % of windows hit x benefit when hit` links the two target tabs.
- In a market that mostly rose over the sample, holding has an advantage in these results; in one that often reversed, selling does. Neither shows what comes next.
- Cash earns 0%. Interest or reinvesting after an early sale could change the comparison; check **days left**. Costs and taxes could change it too.
- Trying many targets and keeping the best one fits chance patterns. There is no walk-forward or bootstrap test for targets yet.
- **Do not add stop and target results together.** With both, the one reached first decides the outcome. See [5.5](#55-combine-a-stop-and-a-target).

### 5.5 Combine a stop and a target

Decide your goal and loss limit **before** looking at the grids.

| Step | Where | Question |
|---|---|---|
| 1 | The stop and target tabs | Which individual levels are worth considering, and why? |
| 2 | First Hit, part 1 | How often would each exit act? Is a pair mostly one exit with the other rarely used? |
| 3 | First Hit, parts 2a and 2b | After each first exit, did selling beat holding? How many separate episodes support it? |
| 4 | Stop-Target Analysis, results grids | Compare the pair with **no exit, the stop alone and the target alone** |
| 5 | Stop-Target Analysis, Mean / CVaR halves | Do neighboring pairs look similar, in **both** halves? |

**Worked example (made-up numbers).** For one pair, the stop is first in 30% of windows with a stop benefit of **+4** points, and the target is first in 50% with a target benefit of **-6** points. Neither is hit in 20%.

`mean change vs no exit = 30% x 4 + 50% x -6 = 1.2 - 3.0 = -1.8 points`

The stop raised the mean in the windows it ended, but the target lowered it by more. The pair could still have smaller losses, so check CVaR and % ending with a loss.

| Pattern | What it means |
|---|---|
| Pair beats no exit but not the stop alone (or the target alone) | The second exit added nothing on that measure |
| Many stop-first windows later reached the target | The stop often removed an opportunity to reach it. Compare the held returns too |
| Many target-first windows later triggered the stop | Reversals after the target were common. Compare the held returns too |
| One strong cell among weak neighbors | Likely chance. Do not choose it on that basis |
| Neighboring cells identical | The extra level was rarely or never reached, or did not change which exit came first |
| Strong in one half only | The result depends on the period |

**Many pairs are tried.** With 12 stops and 12 targets there are 144 pairs for each stop type, and the best one will look better than it should. The stop lab does **not** test pairs: there is no walk-forward, bootstrap or slippage test for them.

### 5.6 Position size

`position value = money you are prepared to lose / assumed loss if stopped`

Illustration: a $1,000 loss budget and a 15% assumed loss give a position of about $6,667. Allow extra for price gaps and costs. A worse exit can still exceed the budget. For a trailing stop, this measures loss from entry, using the stop distance as the initial assumed loss. This calculation is not part of the workbook.

---

## 6. Settings

Edit these near the top of `risk_distribution.py`, save, and run again.

| Setting | Default | Meaning |
|---|---|---|
| `TICKER` | `"NVDA"` | Default symbol |
| `HOLDING_MONTHS` | `[1, 3, 6, 12, 24, 36, 60, 120]` | Holding periods, as positive whole months |
| `STOP_MONTHS` | `12` | Holding period for stop and target analysis; must also be in `HOLDING_MONTHS` |
| `RUN_AFTER_DRAWDOWN` | `True` | Create the After Drawdown sheets (`--after-drawdown` / `--no-after-drawdown`) |
| `STOP_LEVELS` | `[0.05, ... 0.70]` | Stop distances as decimals (`0.10` = 10%), for the loss, "being down" and drawdown rows on Risk Summary, MAE Analysis, Drawdown Analysis, After the Hit, Stop Analysis and the stop testing lab |
| `TARGET_LEVELS` | `[0.05, ... 2.00]` | Target gains above entry as decimals (`1.00` = 100%), for the target tabs, First Hit and Stop-Target Analysis. Any value above 0; sorted, repeats removed |
| `MA_FILTER` | `"all"` | Entry filter: `"all"`, `"above"` or `"below"` ([section 3.9](#39-moving-average-entry-filter)) |
| `MA_PERIOD` | `200` | Moving average length in trading days; used by `above` and `below` |
| `HIST_BINS` | `30` | Approximate number of histogram bins |
| `RUN_STOP_LAB` | `False` | Switch for the stop testing lab ([section 11](#11-stop-testing-lab)) |
| `MAX_CVAR` | `0.50` | Loss limit for the scorecard and walk-forward. A placeholder: set your own |
| `BOOTSTRAP_RESAMPLES` | `1000` | Resamples per block length; `0` turns the bootstrap off |

Settings for the stop tests (slippage, cash yield, volatility multiples, block lengths and so on) are at the top of `stop_lab.py`.

The 95% and 99% tail levels on Risk Summary are set inside the `build` function.

---

## 7. Editing and recalculation

**Re-run the script whenever prices, dates or settings change.** This is the only way to keep every tab consistent. To analyze corrected prices, edit a CSV file and run it again.

| Updates in Excel (formulas) | Fixed until you re-run (set by the script) |
|---|---|
| Returns, annualized returns, lowest and highest vs entry, gain given back | Which start row each window uses |
| Risk Summary statistics | Maximum drawdown values |
| Stop Analysis and After the Hit summaries of Stop Data and Data | Stopped and target results, hit flags, days and separate hit episodes |
| | Everything on First Hit and Stop-Target Analysis |
| Histogram counts and frequencies | Which windows appear on Worst Periods |
| | Formula date ranges, the half-sample split and descriptive text |

Editing a price in the workbook therefore leaves it **partly updated**. Editing the histogram's **First edge** or **Bin width** is safe, but the number of bins stays the same, and label decimal places do not change.

Blue text marks stored values, such as prices, bin settings and script-calculated results. Blue does not always mean a cell should be edited.

---

## 8. Limitations

- **Past results only.** Future losses can be larger than any in the data.
- **Overlap.** Windows are not independent. Long-period and 99% tail results may rest on very few episodes.
- **History length.** A short history may miss major market stresses. Different holding periods also cover different sets of end dates.
- **Daily closes only.** Intraday falls are not measured.
- **Not included.** Inflation, taxes, fees, trading costs and currency conversion. Any effects already built into the price series remain.
- **Data quality.** Yahoo data can contain errors and can be revised. Save the workbook and, if you need to reproduce it, the source prices in a CSV.
- **One investment per run.** No portfolio, benchmark or multi-asset analysis.
- **Targets and pairs.** One fixed target, alone or with one stop, based on daily closes. No trailing or partial targets, and no bootstrap or walk-forward test.
- **Stop testing.** Real orders may fill differently. Trying many stops can pick one that fitted past chance patterns.

---

## 9. Troubleshooting

| Problem | What to try |
|---|---|
| `No data returned` | Check the symbol and internet connection, update `yfinance`, or wait if rate-limited. You can use `--csv` |
| `ModuleNotFoundError` | Run the install command with the same Python you use to run the script |
| `KeyError` with a CSV | Check the column names: `Date` and `Adj Close` or `Close` |
| `Need at least ~300 daily prices` | Provide a longer daily history and check for invalid prices |
| A holding period is missing | The history gives fewer than 60 windows for it |
| Only the lab tabs are missing | Check that the lab is on: `RUN_STOP_LAB = True` or `--stop-lab` |
| Target Analysis, Target Data, First Hit or Stop-Target Analysis is missing | Same cause as missing stop tabs |
| Stop tabs are missing | Check that `STOP_MONTHS` is in `HOLDING_MONTHS` and has enough history |
| Cannot save the file | Close the workbook in Excel, or use a different `--out` name |
| Slow or large workbook | Remove some holding periods or stop levels, or use a shorter history |
| Formula results look empty | Open in Excel and allow calculation. The script writes formulas without stored results, so some file previewers show blanks |

---

## 10. Testing status

- Tested with **simulated prices** only. The live Yahoo download has **not** been tested successfully, because the development environment could not reach Yahoo.
- Holding-period summary and Stop Analysis values matched separate Python calculations. For the stop lab, sampled rules (fixed, trailing and volatility) matched a brute-force calculation on Stop Stress Tests and the decade and single-crisis columns. Scorecard pass and ranking results were checked at four loss limits.
- Altering later prices did not change the sampled walk-forward training choices.
- The bootstrap was checked for plausibility against newly simulated and shuffled histories, not matched value by value. Non-overlap schedule columns and walk-forward test returns were not independently recalculated.
- Formula recalculation in LibreOffice reported no errors. These checks do not cover every value or possible input.
- **MA filter:** with the filter set to `all`, a run with the stop lab on and 5 resamples matched the previous code in every cell. For 200-day `above` and `below` and 50-day `above`, selected Risk Summary measures and the entry flags matched a separate calculation, as did sampled 10% stop results. Sampled bootstrap draws tested only qualifying entries. Other filtered outputs were not independently recalculated.
- **MAE, Drawdown, After the Hit and Stop Analysis redesign:** on simulated prices with all entries, rising prices, and 200-day `above` and `below`, the new After the Hit figures and the shares by outcome matched a separate calculation, and the link between stop benefit and mean change held. Retained Stop Analysis values matched the previous version.
- **Target tabs:** on simulated prices with all entries, rising prices, falling prices, and 200-day `above` and `below`, MFE Analysis, After the Target and Target Analysis matched a separate calculation, as did the link between mean change and benefit. Existing tabs other than Data and Notes were unchanged, and the earlier Data cells kept their contents.
- **First Hit and Stop-Target Analysis:** on simulated prices with all entries (stop lab on), rising prices, falling prices, and 200-day `above` and `below`, every grid cell for all pairs matched a separate day-by-day calculation, as did the link between mean change and the two benefits. The stop-alone and target-alone cells matched the Excel formulas on Stop Analysis and Target Analysis, recalculated in LibreOffice. Existing tabs other than Notes were unchanged. In the test environment, a run with the lab off on 6,500 simulated prices took about 26 seconds.
- A run with 1,000 resamples on about 8,800 simulated prices took about 2.5 minutes in the 2-CPU test environment.
- Selected layouts and charts were checked visually in LibreOffice. The workbook has **not** been tested in Microsoft Excel.
- **After Drawdown:** run on the repository's S&P 500 file (`buy-high-vs-buy-low/^GSPC.csv`, 1927 to 2025) with the lab off, taking under 2 minutes. For a 20% drawdown level, 10% further drop, 3-month wait and 12-month result, the case count, mean buy-now return and mean value of waiting matched a separate calculation. Other cells were not independently recalculated. Not tested in Microsoft Excel.

---

## 11. Stop testing lab

These tests apply to the `STOP_MONTHS` holding period (default 1 year). They help rule out weak stop choices. They **cannot prove which stop will be best** in future.

### 11.0 On/off switch

| Method | On | Off |
|---|---|---|
| Setting in `risk_distribution.py` (every run) | `RUN_STOP_LAB = True` | `RUN_STOP_LAB = False` |
| Command line (this run only; overrides the setting) | `--stop-lab` | `--no-stop-lab` |

The default is **off**. When off, the five lab tabs (Stop Scorecard, Stop Stress Tests, Stop Periods & Crises, Stop Bootstrap, Stop Walk Forward) are not created, and `--max-cvar` and `--bootstrap` have no effect. **After the Hit, Stop Analysis and Stop Data are still created**; they are the basic stop comparison, not part of the lab. `stop_lab.py` must stay in the folder even when the switch is off.

When on, the lab runs only if `STOP_MONTHS` is included in the holding periods and there is enough history. Because a run overwrites a file with the same name, a run with the lab off replaces an earlier workbook that included it. Use `--out` to keep both.

### 11.1 Rules tested

| Family | Settings | Definition |
|---|---|---|
| No stop | - | Benchmark |
| Fixed | `STOP_LEVELS` (same as Stop Analysis) | Distance below entry |
| Trailing | `STOP_LEVELS` (same as Stop Analysis) | Distance below the highest close since entry |
| Volatility | 0.50x to 2.00x, every 0.25x | Fixed stop whose distance depends on volatility at entry |

Volatility stop distance:

`multiple x standard deviation of the prior 63 daily log returns x sqrt(252 x holding months / 12)`

It uses only returns known at entry, stays unchanged during the window, and is limited to 1%-95%. **1.00x is not 1%.** The actual percentage differs between entry dates.

All rules use the same windows. Windows starting in the first 63 days are left out, so numbers can differ slightly from Stop Analysis. Triggers and exits otherwise follow section 3.8.

### 11.2 Selection rule

1. Set a maximum 95% CVaR.
2. A rule passes if its base CVaR **and every required test** are within it.
3. Passing rules are ranked by base mean return. Ties go to the rule listed first (No stop is first).
4. A passing rule is **stable** if the adjacent distances in its family also pass. Rules at the end of a range have only one neighbor. No stop has none.

"No rule qualifies" is a valid result. Consider a smaller position or a different investment before loosening the limit.

### 11.3 Stop Scorecard (start here)

| Cell or column | Meaning |
|---|---|
| B3 | Your loss limit (editable) |
| B4:B7 | Whether each test is required: next-day fill, 1% slippage, every eligible decade, bootstrap (editable, Yes/No) |
| B11 | Highest-mean passing rule |
| B12 | Highest-mean passing and stable rule |
| % stopped | How often the rule triggered. If rarely, it behaves much like No stop |
| Mean return, Mean change vs no stop | Return, and what was gained or given up |
| Base CVaR, Worst return | Tail loss and lowest historical result |
| Next-day fill, slippage, worst decade, bootstrap CVaR | Stress results |
| Tests failed | Base test plus required tests that exceed the limit. A required test with no result counts as failed |
| Passes?, Neighbors also pass? | Pass and stability flags |
| Rank columns | Rank by mean among passing, or passing and stable, rules. Equal means share a rank |

Changing yellow cells updates the scorecard in Excel. It does **not** change Walk Forward or the bootstrap's "picked as best". For those, re-run with `--max-cvar`.

### 11.4 Stop Stress Tests

| Item | Meaning |
|---|---|
| Next-day close fill | The signal occurs at one close and the exit at the next (no later than the window end) |
| 1% and 2% slippage | The exit value is reduced by that percentage, for stopped windows only |
| Cash earns 3% a year | Interest from exit to window end. 3% is an **assumption**, not a market rate. For information only |
| Episodes in worst 5% | Groups of worst windows connected by overlapping dates. One group can span several market events |
| Largest episode share | Share of the worst windows in the biggest group. High values mean the tail is concentrated |
| Non-overlap schedules | Uses up to 12 starting months, taking each next window after the previous one ends. Shows the lowest and highest mean change against No stop. Starts can move past weekends or month-ends. Schedules are not independent of each other |

### 11.5 Stop Periods & Crises

- **Decades:** only windows starting and ending in the same decade. A decade needs at least 750 windows. Partial decades can qualify.
- **Worst decade CVaR:** the highest tail loss among eligible decades.
- **Leave one crisis out:** the program finds the 3 deepest declines from a running high to the low before the next new high. It removes every window touching that high-to-low span, then does the same for all listed together. At least 250 windows must remain.
- **CVaR saved:** No stop CVaR minus the rule's CVaR. Positive means the stop reduced tail loss.

If the benefit largely disappears without one crisis, it depends heavily on that event. These removals are diagnostics, not required tests. Crises are identified using the full history.

### 11.6 Stop Bootstrap

The program rebuilds many price histories from randomly chosen blocks of consecutive daily returns (a stationary bootstrap). Block lengths vary randomly, averaging 63, 126 or 252 days. Blocks may wrap from the end of the history to the start. Every rule is tested on the same rebuilt histories.

| Column | Meaning |
|---|---|
| CVaR 5th, median, 80th, 95th percentile | Spread of tail loss across resamples |
| Mean change 5th and 95th percentile | Spread of the return gained or given up against No stop |
| % with lower CVaR than no stop | Share of resamples where the stop reduced tail loss |
| % picked as best | Share of resamples where the rule won under the basic limit. This applies base CVaR only. If none qualifies, the lowest CVaR is picked |
| Highest 80th-percentile CVaR | The least favorable block length; used by the scorecard |

For speed, it uses fixed trading-day windows (252 for 1 year), entered every 5 days, so it does not exactly match the historical calendar-window calculation.

**Read with care:** if picks are spread across many rules, no single stop stands out. Resampling breaks longer patterns, such as recoveries or long declines, so bootstrap results can differ substantially from historical ones. It cannot create daily moves that never occurred. The "80%" gate means 80% of resamples, **not** an 80% probability for your future loss.

### 11.7 Stop Walk Forward

This tests the **process of choosing** a stop on later data.

1. At each 1 January, use only windows that had already ended.
2. Choose the highest mean among rules within the base CVaR limit. If none qualifies, choose the lowest CVaR and flag it.
3. Apply that choice to windows entered during the year, once they have completed.
4. Move forward a year. Training uses an expanding history.

Testing begins in the calendar year after 10 years of completed windows, and needs at least 750 training windows. The final year may be partial.

It uses **base CVaR only**, not the scorecard's stress, decade, bootstrap or stability tests. So it does not validate the scorecard's final pick. A choice can meet the limit in training and exceed it later. Frequent changes suggest the choice is unstable, but an unchanged choice does not prove it is good.

The loss limit, stop ranges and other design choices are yours. If you change them after seeing results, the test data is no longer unseen.

### 11.8 Suggested process

1. Set the loss limit and required tests **before** looking at results.
2. Run the program and open Stop Scorecard.
3. Prefer a stable range of passing rules to a single winner.
4. Check the finalists on the stress, crisis and episode tabs.
5. Check how widely the bootstrap results vary.
6. Check whether choosing stops worked in Walk Forward, compared with No stop.
7. If the evidence is mixed, treat it as **no clear best stop**.

### 11.9 Not included

Intraday triggers (daily highs and lows), opening-gap fills, re-entry rules, profit targets, taxes, commissions, and testing on other investments. Slippage tests do not model any particular price gap or guarantee a maximum loss.

---

## 12. How the code works

### 12.1 Files

| File | Role |
|---|---|
| `risk_distribution.py` | Settings, price loading, all window calculations, and every tab outside the stop lab |
| `after_drawdown.py` | The After Drawdown tabs, their settings and the standalone run (`build_standalone`) |
| `prices.py` | Price loading (`load_prices`), shared by both programs |
| `stop_lab.py` | The five stop lab tabs, the entry filter (`entry_allowed`, `filter_text`) and its own settings |

### 12.2 Flow

1. The command line is read, and `load_prices` returns a daily price series.
2. `build` finds the start row of every window, for each holding period, and applies the entry filter.
3. It writes **Data**, then the summary, analysis, chart and notes tabs.
4. It runs the stop tabs, then (if on) the stop lab, the target tabs and the stop-target tabs, and saves the workbook.

Tabs are not created in their final order. Each function inserts its tab at a chosen position.

### 12.3 The key idea: `starts`

`start_positions(dates, months)` returns one number per price row: the row where the window **ending** on that row starts, or `-1` if there is none. `build` keeps these in `starts[months]`, and also sets filtered-out windows to `-1`. A window's prices are `p[s : i + 1]`, from start row `s` to end row `i`, both included. Price row `i` is Excel row `i + 2` on Data.

### 12.4 Main functions

| Function | What it does |
|---|---|
| `path_drawdowns` | Largest peak-to-trough fall in each window |
| `worst_episodes` | Worst windows that do not overlap |
| `stopped_returns` | Return and hit flag for one fixed or trailing stop |
| `count_separate` | Counts windows that do not overlap |
| `check_levels` | Sorts and checks `STOP_LEVELS` |
| `add_depth_analysis` | MAE Analysis and Drawdown Analysis (wording is in `DEPTH_SHEETS`) |
| `add_stop_analysis` | Stop Analysis and Stop Data |
| `add_after_hit` | After the Hit |
| `add_after_drawdown` (in `after_drawdown.py`) | After Drawdown and After Drawdown Data |
| `target_results` | For one target: return, hit flag, trigger-close return, days to target and days left |
| `add_mfe_analysis` | MFE Analysis |
| `add_target_analysis` | Target Analysis and Target Data |
| `add_after_target` | After the Target |
| `first_exits` | For each window, the first day each stop and target level triggers |
| `pair_stats` | All figures for one stop and target pair |
| `result_stats` | Mean, median, losses, 5th percentile, CVaR and Mean / CVaR for a set of results |
| `put_grid`, `contents` | Write a stop-by-target grid and the list of links |
| `add_stop_target` | First Hit and Stop-Target Analysis |
| `build` | Assembles the workbook, including Risk Summary, Data, Distribution, Worst Periods and Notes |
| `add_stop_lab` (in `stop_lab.py`) | All stop lab tabs |

### 12.5 How cells are written

- **Formulas or values.** Most statistics are Excel formulas. Values that need a path through each window are calculated in Python and shown in **blue**: max drawdown, stop results, target results, counts of separate episodes, and everything on First Hit and Stop-Target Analysis.
- **`put`, `header`, `widths`, `band`, `stat_cell`** write and format cells.
- **`rng(h, m)`** is the Data range for holding period `h`: `m` = 0 return, 1 annualized, 2 lowest vs entry, 3 max drawdown.
- **`up_rng(h, m)`** is the same for `m` = 0 highest vs entry, 1 gain given back.
- **`at_or_below` / `at_or_above`** build the comparison value for formulas, with a tiny allowance for computer rounding so that a move of exactly the level counts.
- **Array formulas** (`ArrayFormula`) are used where a median or percentile applies to only some windows. `ISNUMBER` keeps blank rows out.

### 12.6 Column layouts

Formulas depend on these positions, so change them with care.

| Tab | Layout |
|---|---|
| Data | Date, price; four columns per holding period; two moving-average columns (filtered runs only); then `highest vs entry` and `given back` per holding period |
| Stop Data | End date, No stop; then `return`, `hit` per rule: all fixed levels, then all trailing levels |
| Target Data | End date, No target; then five columns per target ([4.15](#415-target-data)) |

### 12.7 Making changes

| To change | Edit |
|---|---|
| Stop and fall levels | `STOP_LEVELS` |
| Target levels | `TARGET_LEVELS` |
| Stop or target rule | `stopped_returns` or `target_results`, **and** `first_exits` and `pair_stats`, which apply the same rules to pairs. Update the sheet text and this README too. The stop lab has its **own** stop calculation, `run_stops` |
| A Risk Summary row | The `sections` list in `build` |
| A new column on an analysis tab | Its `add_...` function. Check formulas that refer to other columns by letter |

After any change, compare a few results with a separate calculation.
