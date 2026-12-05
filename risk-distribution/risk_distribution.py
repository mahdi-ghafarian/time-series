"""
Holding-period RISK analysis over the whole price history -> one Excel workbook.

Install:  pip install -U yfinance pandas openpyxl
Run:      python risk_distribution.py                       (settings below)
          python risk_distribution.py --ticker ^GSPC
          python risk_distribution.py --csv prices.csv      (Date + 'Adj Close' or 'Close')
"""
import argparse
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.formula import ArrayFormula

from after_drawdown import add_after_drawdown
from stop_lab import add_stop_lab, entry_allowed, filter_text

# ---------------- SETTINGS (edit these) ----------------
TICKER = "^IXIC"

# holding period used for the stop and target analysis
STOP_MONTHS = 12 
# Stop distances and MAE/drawdown levels (0.10 = 10%)
STOP_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
# Target (take-profit) gains above entry, as decimals (0.10 = 10%, 1.00 = 100%)
TARGET_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                 0.60, 0.70, 0.80, 0.90, 1.00, 1.50, 2.00]
# how long each investment is held, in months    
HOLDING_MONTHS = [1, 3, 6, 12, 24, 36, 60, 120] 
# approximate number of histogram bars
HIST_BINS = 30 

# test entries: "all" (any day), "above" the MA, or "below" (at/below)
MA_FILTER = "all"
# simple moving average length in TRADING days (used by above/below)                
MA_PERIOD = 200                  

# switch for the stop testing lab: True = run, False = skip
RUN_STOP_LAB = False 
# switch for the After Drawdown sheets (buy now or wait): True = run, False = skip
RUN_AFTER_DRAWDOWN = True
# your loss limit for the stop scorecard. CHANGE to suit you            
MAX_CVAR = 0.50  
# per block length; 0 switches the bootstrap off                
BOOTSTRAP_RESAMPLES = 1000    

# -------------------------------------------------------

RESULTS_DIR = Path(__file__).resolve().parent / "results"   # next to this script

HEAD_FILL = PatternFill("solid", fgColor="1F3864")
PCT = '0.0%;-0.0%;0.0%'


def load_prices(ticker, csv=None):
    if csv:
        df = pd.read_csv(csv)
        df.columns = [c.strip() for c in df.columns]
        col = "Adj Close" if "Adj Close" in df.columns else "Close"
        s = pd.Series(pd.to_numeric(df[col], errors="coerce").values,
                      index=pd.to_datetime(df["Date"]))
        source = f"CSV file: {csv} (column '{col}')"
    else:
        import yfinance as yf
        df = yf.download(ticker, period="max", interval="1d", auto_adjust=True,
                         multi_level_index=False, progress=False)
        if df is None or df.empty:
            raise SystemExit(f"No data returned for {ticker}. Check the symbol and connection, "
                             "run 'pip install -U yfinance', or wait if rate-limited.")
        s = df["Close"]
        s.index = pd.to_datetime(s.index).tz_localize(None)
        # Drop today's bar, which may be an unfinished trading session
        s = s[s.index.normalize() < pd.Timestamp.today().normalize()]
        source = f"Yahoo Finance via yfinance {yf.__version__}, adjusted close (auto_adjust=True)"
    s = s.sort_index().dropna()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0]
    if len(s) < 300:
        raise SystemExit("Need at least ~300 daily prices.")
    return s, source


def tag(m):
    return f"{m // 12}Y" if m % 12 == 0 else f"{m}M"


def start_positions(dates, months):
    """For each end date, row of the last trading day on/before (end date - months); -1 if none."""
    targets = dates - pd.DateOffset(months=months)
    return dates.searchsorted(targets, side="right") - 1


def header(ws, row, values, col=1):
    for j, v in enumerate(values):
        c = ws.cell(row, col + j, v)
        c.font = Font(name="Arial", bold=True, color="FFFFFF")
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def put(ws, row, col, value, fmt=None, bold=False, color="000000"):
    c = ws.cell(row, col, value)
    c.font = Font(name="Arial", bold=bold, color=color)
    if fmt:
        c.number_format = fmt
    return c


def widths(ws, values):
    for i, w in enumerate(values, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def style_chart(ch, title, ytitle, xtitle):
    ch.title, ch.width, ch.height = title, 26, 9.5
    ch.y_axis.title, ch.x_axis.title = ytitle, xtitle
    ch.roundedCorners = False
    for t in (ch.title, ch.y_axis.title, ch.x_axis.title):
        t.overlay = False
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.y_axis.number_format = '0%'
    ch.legend = None


def path_drawdowns(p, starts):
    """Largest peak-to-trough fall inside each window (negative number), NaN if no window."""
    out = np.full(len(p), np.nan)
    for i, s in enumerate(starts):
        if s >= 0:
            w = p[s:i + 1]
            out[i] = (w / np.maximum.accumulate(w) - 1).min()
    return out


def worst_episodes(returns, starts, k=5):
    """End rows of the k worst windows that do not overlap each other."""
    chosen = []
    for i in np.argsort(returns, kind="stable"):
        if np.isnan(returns[i]):
            continue
        if all(i <= starts[j] or starts[i] >= j for j in chosen):
            chosen.append(int(i))
        if len(chosen) == k:
            break
    return chosen


def stopped_returns(p, starts, level, trailing):
    """Exit at the FIRST close at/below the stop (fill = that close), else hold to the end."""
    ret = np.full(len(p), np.nan)
    hit = np.zeros(len(p), dtype=int)
    for i, s in enumerate(starts):
        if s < 0:
            continue
        w = p[s:i + 1]
        ref = np.maximum.accumulate(w) if trailing else w[0]
        breach = np.flatnonzero(w / ref - 1 <= -level + 1e-12)
        hit[i] = int(len(breach) > 0)
        ret[i] = (w[breach[0]] if len(breach) else w[-1]) / w[0] - 1
    return ret, hit


def count_separate(sp):
    """Greedy count of windows that do not overlap (a window may start where one ends)."""
    count, reach = 0, -1
    for end, start in enumerate(sp):
        if start >= 0 and start >= reach:
            count, reach = count + 1, end
    return count


def check_levels(values):
    """Sorted, de-duplicated stop levels (the lab compares neighbors, so order matters)."""
    levels = sorted(set(values))
    if not levels or not all(0 < v < 1 for v in levels):
        raise SystemExit("STOP_LEVELS must be decimals between 0 and 1 (0.10 = 10%).")
    return levels


def at_or_below(level):
    """Excel criterion value for 'fell by level or more', with the same tolerance as the stop test."""
    return f"{-level + 1e-12:.12f}"


DEPTH_SHEETS = {
    "mae": dict(
        sheet="MAE Analysis", position=1, column=2, name="MAE",
        title="Maximum Adverse Excursion (MAE)",
        definition="MAE = lowest daily CLOSE during the window / entry price - 1. "
                   "0% = never closed below entry.",
        never="Never closed below entry", row="Fell {:g}% or more",
        chance="Chance of falling this far below entry at some point",
        by_outcome="share that fell this far below entry"),
    "drawdown": dict(
        sheet="Drawdown Analysis", position=2, column=3, name="max drawdown",
        title="Maximum drawdown",
        definition="Max drawdown = largest fall from the highest CLOSE so far in the window to a later "
                   "close. 0% = never closed below an earlier high.",
        never="Never closed below an earlier high", row="Drawdown of {:g}% or more",
        chance="Chance of a drawdown this large at some point",
        by_outcome="share that had a drawdown this large"),
}


def add_depth_analysis(wb, holds, rng, levels, kind, subtitle="full history"):
    """One statistics sheet about how deep windows fell. kind: "mae" or "drawdown" (see DEPTH_SHEETS).
    rng(h, m) gives a Data range: m = 0 return, 2 lowest vs entry, 3 max drawdown."""
    k = DEPTH_SHEETS[kind]
    name = k["name"]
    ws = wb.create_sheet(k["sheet"], k["position"])
    last_col = len(holds) + 1
    put(ws, 1, 1, f"{k['title']}, {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    put(ws, 2, 1, k["definition"] + " No stops applied. Intraday lows are not included.")
    put(ws, 3, 1, "'75% / 90% / 95% / 99% of windows' = that share fell no further than the value shown. "
        "Windows overlap, so they are not independent." + (
            " Drawdowns in Data are script values: re-run after changing prices."
            if kind == "drawdown" else ""))
    header(ws, 4, ["Measure"] + [f"Hold {tag(h)}" for h in holds])
    row = 5

    def section(title):
        nonlocal row
        put(ws, row, 1, title, bold=True)
        for c in range(1, last_col + 1):
            ws.cell(row, c).fill = PatternFill("solid", fgColor="D9E1F2")
        row += 1

    def line(label, make, fmt=PCT, array=False):
        nonlocal row
        put(ws, row, 1, label)
        for c, h in enumerate(holds, 2):
            formula = make(rng(h, k['column']), rng(h, 0))
            if array:      # needed for IF() over a whole range
                formula = ArrayFormula(f"{get_column_letter(c)}{row}", formula)
            put(ws, row, c, formula, fmt).alignment = Alignment(horizontal="right")
        row += 1

    depths = [(f"{q}% of windows fell no further than", (100 - q) / 100) for q in (75, 90, 95, 99)]

    section(f"{name} distribution: all windows")
    line("Windows", lambda L, R: f"=COUNT({L})", "#,##0")
    line(k["never"], lambda L, R: f'=COUNTIF({L},">=-0.000000000001")/COUNT({L})')
    line(f"Mean {name}", lambda L, R: f"=AVERAGE({L})")
    line(f"Median {name}", lambda L, R: f"=MEDIAN({L})")
    line(f"Std dev of {name}", lambda L, R: f"=STDEV({L})")
    for label, q in depths:
        line(label, lambda L, R, q=q: f"=PERCENTILE({L},{q})")
    line(f"Worst {name}", lambda L, R: f"=MIN({L})")

    section(k["chance"])
    for lv in levels:
        line(k["row"].format(lv * 100),
             lambda L, R, lv=lv: f'=COUNTIF({L},"<="&{at_or_below(lv)})/COUNT({L})')

    # ISNUMBER keeps blank rows (dropped by the MA filter) out of both groups
    for title, op in ((f"{name} of windows that ENDED UP", ">0"),
                      (f"{name} of windows that ENDED FLAT OR DOWN", "<=0")):
        section(title)

        def stat(func, extra="", op=op):
            return lambda L, R: (f'=IFERROR({func}(IF(ISNUMBER({R}),IF({R}{op},{L}))'
                                 f'{extra}),"-")')

        count_row = row
        line("Windows", lambda L, R, op=op: f'=COUNTIF({R},"{op}")', "#,##0")
        line(f"Mean {name}", stat("AVERAGE"), array=True)
        line(f"Median {name}", stat("MEDIAN"), array=True)
        for label, q in depths:
            line(label, stat("PERCENTILE", f",{q}"), array=True)
        line(f"Worst {name}", stat("MIN"), array=True)
        # MIN of no values returns 0, so show a dash when the group is empty
        for c in range(2, last_col + 1):
            x = ws.cell(row - 1, c)
            L_c = get_column_letter(c)
            x.value = ArrayFormula(x.coordinate, f'=IF({L_c}{count_row}=0,"-",{x.value.text[1:]})')

    for group, op in (("ENDED UP", ">0"), ("ENDED FLAT OR DOWN", "<=0")):
        section(f"Of windows that {group}: {k['by_outcome']}")
        for lv in levels:
            line(k["row"].format(lv * 100), lambda L, R, lv=lv, op=op:
                 f'=IFERROR(COUNTIFS({L},"<="&{at_or_below(lv)},{R},"{op}")/COUNTIF({R},"{op}"),"-")')
    widths(ws, [46] + [14] * len(holds))
    ws.freeze_panes = "B5"


def add_after_hit(wb, holds, rng, levels, sp, hits, subtitle="full history"):
    """What happened AFTER a window reached a level. R = return from ENTRY to the end of the window.
    Part 1 (STOP_MONTHS) compares holding with exiting, using Stop Data. sp and hits (from
    add_stop_analysis) are None if that holding period is unavailable.
    Part 2 describes holding only, for every holding period, using Data."""
    ws = wb.create_sheet("After the Hit", wb.sheetnames.index("Drawdown Analysis") + 1)
    put(ws, 1, 1, f"After the hit: what happened once a level was reached? ({subtitle})").font = Font(
        name="Arial", bold=True, size=14)
    put(ws, 2, 1, "R = return from ENTRY to the END of the window, also for drawdown levels. Levels are "
        "checked on daily closes. Historical results of overlapping windows, not forecasts.")

    def title(r, text, last_col):
        put(ws, r, 1, text, bold=True)
        for c in range(1, last_col + 1):
            ws.cell(r, c).fill = PatternFill("solid", fgColor="D9E1F2")

    def number(r, c, value, fmt=PCT, array=False, color="000000"):
        if array:      # needed for IF() over a whole range
            value = ArrayFormula(f"{get_column_letter(c)}{r}", value)
        put(ws, r, c, value, fmt, color=color).alignment = Alignment(horizontal="right")

    labels = ["Level", "Windows hit", "% of windows hit", "Separate hit episodes",
              "Mean R", "Median R", "P(R > 0)", "Average gain (R > 0)",
              "Average return when flat or down", "5th percentile R", "95th percentile R",
              "Average exit return", "Average price return after exit",
              "Stop benefit when hit (exit - held)", "% of hits where stop helped",
              "Benefit: 1st half", "Benefit: 2nd half"]
    groups = [(2, 4, "EVIDENCE"), (5, 11, "IF HELD"), (12, 13, "IF EXITED"),
              (14, 17, "DIFFERENCE (positive = stop did better)")]
    row = 8
    title(7, f"1. Holding compared with exiting: {tag(STOP_MONTHS)} windows", len(labels))
    if sp is None:
        put(ws, 8, 1, f"Not available: the {tag(STOP_MONTHS)} holding period is not in this report.")
        row = 10
    else:
        put(ws, 3, 1, "A stop raised the MEAN only if average exit return > mean R if held (benefit above 0). "
            "A mean R below zero is not enough. Check risk (CVaR, worst) on Stop Analysis.")
        put(ws, 4, 1, "Price return after exit = end price / exit price - 1, per window; below 0 = price "
            "ended lower than the exit. Exit = first close at or past the level; cash then earns 0%. "
            "No costs, slippage or re-entry.")
        put(ws, 5, 1, "Link to Stop Analysis: mean change vs no stop = % of windows hit x stop benefit when "
            "hit. Separate episodes = hit windows that do not overlap (a rough guide to the evidence).")
        count = int((sp >= 0).sum())
        first, last, half = 2, count + 1, count // 2

        def col(c, a=first, b=last):
            L = get_column_letter(c)
            return f"'Stop Data'!${L}${a}:${L}${b}"

        combos = [(t, lv) for t in (False, True) for lv in levels]      # Stop Data column order
        for trailing, text in ((False, "FIXED stop: price fell this far below ENTRY"),
                               (True, "TRAILING stop: price fell this far below the HIGHEST close since entry")):
            put(ws, row, 1, text, bold=True)
            for a, b, name in groups:
                header(ws, row + 1, [name] + [""] * (b - a), col=a)
                ws.merge_cells(start_row=row + 1, start_column=a, end_row=row + 1, end_column=b)
            header(ws, row + 2, labels)
            ws.row_dimensions[row + 2].height = 45
            r = row + 3
            for j, (t, lv) in enumerate(combos):
                if t != trailing:
                    continue
                c = 3 + 2 * j
                X, H, B = col(c), col(c + 1), col(2)      # exit return, hit flag, held return
                put(ws, r, 1, lv, "0.0%")
                number(r, 2, f"=SUM({H})", "#,##0")
                number(r, 3, f"=AVERAGE({H})")
                number(r, 4, count_separate(np.where(hits[j] == 1, sp, -1)), "0", color="0000FF")

                def when_hit(c_out, formula, array=False):
                    number(r, c_out, f'=IF($B{r}=0,"-",{formula})', array=array)

                when_hit(5, f"AVERAGEIF({H},1,{B})")
                when_hit(6, f"MEDIAN(IF({H}=1,{B}))", True)
                when_hit(7, f'COUNTIFS({H},1,{B},">0")/$B{r}')
                number(r, 8, f'=IFERROR(AVERAGEIFS({B},{H},1,{B},">0"),"-")')
                number(r, 9, f'=IFERROR(AVERAGEIFS({B},{H},1,{B},"<=0"),"-")')
                when_hit(10, f"PERCENTILE(IF({H}=1,{B}),0.05)", True)
                when_hit(11, f"PERCENTILE(IF({H}=1,{B}),0.95)", True)
                when_hit(12, f"AVERAGEIF({H},1,{X})")
                when_hit(13, f"AVERAGE(IF({H}=1,(1+{B})/(1+{X})-1))", True)
                when_hit(14, f"L{r}-E{r}")
                when_hit(15, f"SUMPRODUCT({H},--({X}>{B}+1E-9))/$B{r}")
                for c_out, (a, b) in ((16, (first, first + half - 1)), (17, (first + half, last))):
                    h, x, y = col(c + 1, a, b), col(c, a, b), col(2, a, b)
                    number(r, c_out, f'=IFERROR(AVERAGEIF({h},1,{x})-AVERAGEIF({h},1,{y}),"-")')
                r += 1
            row = r + 1
        put(ws, row, 1, "1st / 2nd half = the same split of windows by end date as on Stop Analysis.")
        row += 2

    width = len(holds) + 1
    title(row, "2. If held: every holding period (no stop applied)", width)
    row += 2
    for column, kind in ((2, "Fell this far below ENTRY (MAE)"),
                         (3, "Had a DRAWDOWN this large from the highest close since entry")):
        for stat, text in (("count", "Windows hit"), ("mean", "Mean R"), ("median", "Median R"),
                           ("up", "P(R > 0)")):
            put(ws, row, 1, f"{kind}: {text}", bold=True)
            header(ws, row + 1, ["Level"] + [f"Hold {tag(h)}" for h in holds])
            row += 2
            for lv in levels:
                put(ws, row, 1, lv, "0.0%")
                for c, h in enumerate(holds, 2):
                    D, R, x = rng(h, column), rng(h, 0), at_or_below(lv)
                    if stat == "count":
                        number(row, c, f'=COUNTIF({D},"<="&{x})', "#,##0")
                    elif stat == "mean":
                        number(row, c, f'=IFERROR(AVERAGEIF({D},"<="&{x},{R}),"-")')
                    elif stat == "median":      # ISNUMBER drops blank rows (MA filter)
                        number(row, c, f'=IF(COUNTIF({D},"<="&{x})=0,"-",'
                                       f'MEDIAN(IF(ISNUMBER({D}),IF({D}<={x},{R}))))', array=True)
                    else:
                        number(row, c, f'=IFERROR(COUNTIFS({D},"<="&{x},{R},">0")/COUNTIF({D},"<="&{x}),"-")')
                row += 1
            row += 1
    widths(ws, [14] + [15] * max(16, len(holds)))
    ws.freeze_panes = "B7"


def add_stop_analysis(wb, dates, p, sp, ret_letter, levels, subtitle="full history"):
    name = tag(STOP_MONTHS)
    ws = wb.create_sheet("Stop Analysis", wb.sheetnames.index("Drawdown Analysis") + 1)
    sd = wb.create_sheet("Stop Data", wb.sheetnames.index("Data") + 1)
    valid = np.flatnonzero(sp >= 0)
    first, last = 2, len(valid) + 1
    half = len(valid) // 2

    combos = [(t, lv) for t in (False, True) for lv in levels]
    header(sd, 1, ["End date", "No stop"] + [
        f"{'Trail' if t else 'Fixed'} {lv:.1%} {x}" for t, lv in combos for x in ("return", "hit")])
    results = [stopped_returns(p, sp, lv, t) for t, lv in combos]
    for k, i in enumerate(valid):
        r = k + 2
        put(sd, r, 1, f"=Data!A{i + 2}", "yyyy-mm-dd")
        put(sd, r, 2, f"=Data!{ret_letter}{i + 2}", PCT)
        for j, (ret, hit) in enumerate(results):
            put(sd, r, 3 + 2 * j, float(ret[i]), PCT, color="0000FF")
            put(sd, r, 4 + 2 * j, int(hit[i]), "0", color="0000FF")
    sd.freeze_panes = "C2"
    widths(sd, [13, 11] + [17] * (2 * len(combos)))

    def col(c, a=first, b=last):
        L = get_column_letter(c)
        return f"'Stop Data'!${L}${a}:${L}${b}"

    def tail(R):
        return f'-AVERAGEIF({R},"<="&(SMALL({R},ROUNDUP(COUNT({R})*0.05,0))+1E-12),{R})'

    put(ws, 1, 1, f"Stop-loss comparison: {name} holding window, {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    put(ws, 2, 1, "Trigger and fill at the daily CLOSE. After a stop: stay in cash at 0% until "
        "the window ends. No re-entry, costs or slippage. What happened in the stopped windows: "
        "see After the Hit.")
    labels = ["Stop distance", "% windows stopped", "Mean return", "Median return",
              "% ending with a loss", "5th percentile", "95% CVaR (loss; negative = gain)", "Worst",
              "Mean change vs no stop", "Mean / CVaR", "Mean / CVaR: 1st half",
              "Mean / CVaR: 2nd half"]
    fmts = [PCT] * 9 + ["0.00"] * 3
    row = 4
    for trailing, title in ((False, "FIXED stop: distance below entry price"),
                            (True, "TRAILING stop: distance below highest close since entry")):
        put(ws, row, 1, title, bold=True)
        header(ws, row + 1, labels)
        ws.row_dimensions[row + 1].height = 45
        base_row = row + 2
        entries = [None] + [j for j, (t, _) in enumerate(combos) if t == trailing]
        for k, j in enumerate(entries):
            r = base_row + k
            c = 2 if j is None else 3 + 2 * j
            R = col(c)
            put(ws, r, 1, "No stop" if j is None else combos[j][1],
                None if j is None else "0.0%")
            f = {3: f"=AVERAGE({R})", 4: f"=MEDIAN({R})", 5: f'=COUNTIF({R},"<0")/COUNT({R})',
                 6: f"=PERCENTILE({R},0.05)", 7: f"={tail(R)}", 8: f"=MIN({R})",
                 9: f"=C{r}-$C${base_row}"}
            if j is None:
                put(ws, r, 2, "-").alignment = Alignment(horizontal="right")
            else:
                f[2] = f"=AVERAGE({col(c + 1)})"
            f[10] = f'=IF(G{r}>0,C{r}/G{r},"n/a")'
            for q, (a, b) in ((11, (first, first + half - 1)), (12, (first + half, last))):
                x = col(c, a, b)
                f[q] = f'=IF({tail(x)}>0,AVERAGE({x})/({tail(x)}),"n/a")'
            for q, formula in f.items():
                put(ws, r, q, formula, fmts[q - 1])
        row = base_row + len(entries) + 2

    put(ws, row, 1, f"1st half = windows ending {dates[valid[0]]:%Y-%m-%d} to "
        f"{dates[valid[half - 1]]:%Y-%m-%d}; 2nd half = the rest. Halves share some price history.")
    put(ws, row + 1, 1, "Stopped returns are values calculated by the script (blue in Stop Data). "
        "Re-run after changing prices or stop levels.")
    widths(ws, [34] + [15] * 11)
    ws.freeze_panes = "B4"
    return [hit for _, hit in results]     # same order as the Stop Data columns


# ---------------- TARGET (take-profit) analysis ----------------
# Same three questions as for stops:
#   MFE Analysis     -> how HIGH did prices go?              (add_mfe_analysis)
#   After the Target -> once reached, was selling better?    (add_after_target)
#   Target Analysis  -> what did a target change overall?   (add_target_analysis)

def target_results(dates, p, starts, level):
    """Sell the first time a daily CLOSE is at/above the target, counting the sale AT the target.

    Returns arrays with one value per end row (NaN where there is no window or no hit):
      ret    return using the target (= level if hit, otherwise the held return)
      hit    1 if the target was reached, else 0
      close  return at the close that triggered the sale (shows the effect of the fill assumption)
      to     calendar days from entry to that close
      left   calendar days from that close to the end of the window
    """
    n = len(p)
    ret, close, to, left = (np.full(n, np.nan) for _ in range(4))
    hit = np.zeros(n, dtype=int)
    for i, s in enumerate(starts):
        if s < 0:
            continue
        gain = p[s:i + 1] / p[s] - 1
        reached = np.flatnonzero(gain >= level - 1e-12)
        if len(reached):
            j = s + int(reached[0])
            hit[i], ret[i], close[i] = 1, level, gain[reached[0]]
            to[i], left[i] = (dates[j] - dates[s]).days, (dates[i] - dates[j]).days
        else:
            ret[i] = gain[-1]
    return ret, hit, close, to, left


def at_or_above(level):
    """Excel criterion value for 'rose by level or more', matching target_results."""
    return f"{level - 1e-12:.12f}"


def band(ws, row, text, last_col):
    """Shaded section title."""
    put(ws, row, 1, text, bold=True)
    for c in range(1, last_col + 1):
        ws.cell(row, c).fill = PatternFill("solid", fgColor="D9E1F2")


def stat_cell(ws, row, col, value, fmt=PCT, array=False, color="000000"):
    if array:      # needed for IF() over a whole range
        value = ArrayFormula(f"{get_column_letter(col)}{row}", value)
    put(ws, row, col, value, fmt, color=color).alignment = Alignment(horizontal="right")


def add_mfe_analysis(wb, holds, rng, up_rng, levels, subtitle="full history"):
    """How far windows ROSE above entry, and how much of that high was gone by the end.
    rng(h, 0) = held return; up_rng(h, 0) = highest vs entry (MFE); up_rng(h, 1) = given back."""
    ws = wb.create_sheet("MFE Analysis", wb.sheetnames.index("Distribution"))
    last_col = len(holds) + 1
    put(ws, 1, 1, f"Maximum Favorable Excursion (MFE), {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    put(ws, 2, 1, "MFE = highest daily CLOSE during the window / entry price - 1. 0% = never closed "
        "above entry. No targets applied. Intraday highs are not included.")
    put(ws, 3, 1, "Gain given back = MFE - ending return, in percentage points of the ENTRY price. "
        "'75% of windows ... no more than' = that share was at or below the value. Windows overlap.")
    header(ws, 4, ["Measure"] + [f"Hold {tag(h)}" for h in holds])
    row = 5

    def section(title):
        nonlocal row
        band(ws, row, title, last_col)
        row += 1

    def line(label, make, fmt=PCT, array=False):
        nonlocal row
        put(ws, row, 1, label)
        for c, h in enumerate(holds, 2):
            stat_cell(ws, row, c, make(up_rng(h, 0), up_rng(h, 1), rng(h, 0)), fmt, array)
        row += 1

    def block(name, column, text, op=None):
        """Count, mean, median, percentiles and maximum of MFE (column 0) or giveback (1),
        for all windows (op None) or one outcome group."""
        pick = lambda U, G: (U, G)[column]
        if op is None:
            line("Windows", lambda U, G, R: f"=COUNT({pick(U, G)})", "#,##0")
        else:
            line("Windows", lambda U, G, R: f'=COUNTIF({R},"{op}")', "#,##0")

        def stat(func, extra=""):
            def make(U, G, R):
                X = pick(U, G)
                if op is None:
                    return f"={func}({X}{extra})"
                # ISNUMBER keeps blank rows (dropped by the MA filter) out of both groups
                return (f'=IF(COUNTIF({R},"{op}")=0,"-",'
                        f'{func}(IF(ISNUMBER({R}),IF({R}{op},{X})){extra}))')
            return make

        grouped = op is not None
        line(f"Mean {name}", stat("AVERAGE"), array=grouped)
        line(f"Median {name}", stat("MEDIAN"), array=grouped)
        for q in (75, 90, 95, 99):
            line(f"{q}% of windows {text} no more than", stat("PERCENTILE", f",{q / 100}"),
                 array=grouped)
        line(f"Largest {name}", stat("MAX"), array=grouped)

    section("MFE distribution: all windows")
    line("Never closed above entry", lambda U, G, R: f'=COUNTIF({U},"<=0.000000000001")/COUNT({U})')
    block("MFE", 0, "rose")
    line("Std dev of MFE", lambda U, G, R: f"=STDEV({U})")

    section("Chance of rising this far above entry at some point")
    for lv in levels:
        line(f"Rose {lv * 100:g}% or more",
             lambda U, G, R, lv=lv: f'=COUNTIF({U},">="&{at_or_above(lv)})/COUNT({U})')

    groups = (("ENDED UP", ">0"), ("ENDED FLAT OR DOWN", "<=0"))
    for group, op in groups:
        section(f"MFE of windows that {group}")
        block("MFE", 0, "rose", op)
    for group, op in groups:
        section(f"Of windows that {group}: share that rose this far above entry")
        for lv in levels:
            line(f"Rose {lv * 100:g}% or more", lambda U, G, R, lv=lv, op=op:
                 f'=IFERROR(COUNTIFS({U},">="&{at_or_above(lv)},{R},"{op}")/COUNTIF({R},"{op}"),"-")')

    section("Gain given back: all windows")
    block("given back", 1, "gave back")
    for group, op in groups:
        section(f"Gain given back by windows that {group}")
        block("given back", 1, "gave back", op)
    widths(ws, [46] + [14] * len(holds))
    ws.freeze_panes = "B5"


def add_target_analysis(wb, dates, p, sp, ret_letter, levels, subtitle="full history"):
    """Effect of each target across ALL windows (STOP_MONTHS). Also writes Target Data.
    Returns the per-level results of target_results, in the order of `levels`."""
    ws = wb.create_sheet("Target Analysis", wb.sheetnames.index("Distribution"))
    sd = wb.create_sheet("Target Data", wb.sheetnames.index("Notes"))
    valid = np.flatnonzero(sp >= 0)
    first, last = 2, len(valid) + 1
    half = len(valid) // 2

    # Target Data layout: A date, B no target, then 5 columns per level
    parts = ["return", "hit", "trigger close", "days to target", "days left"]
    header(sd, 1, ["End date", "No target"] + [f"Target {lv * 100:g}% {x}" for lv in levels for x in parts])
    results = [target_results(dates, p, sp, lv) for lv in levels]
    formats = [PCT, "0", PCT, "0", "0"]
    for k, i in enumerate(valid):
        r = k + 2
        put(sd, r, 1, f"=Data!A{i + 2}", "yyyy-mm-dd")
        put(sd, r, 2, f"=Data!{ret_letter}{i + 2}", PCT)
        for j, values in enumerate(results):
            for m, array in enumerate(values):
                v = array[i]
                if not np.isnan(v):          # leave "no hit" cells blank
                    put(sd, r, 3 + 5 * j + m, int(v) if formats[m] == "0" else float(v),
                        formats[m], color="0000FF")
    sd.freeze_panes = "C2"
    widths(sd, [13, 11] + [21] * (5 * len(levels)))

    def col(c, a=first, b=last):
        L = get_column_letter(c)
        return f"'Target Data'!${L}${a}:${L}${b}"

    def tail(R):
        return f'-AVERAGEIF({R},"<="&(SMALL({R},ROUNDUP(COUNT({R})*0.05,0))+1E-12),{R})'

    put(ws, 1, 1, f"Target comparison: {tag(STOP_MONTHS)} holding window, {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    put(ws, 2, 1, "Trigger: first daily CLOSE at or above the target. Sale counted AT the target (any "
        "overshoot is ignored). Then cash at 0%: no re-entry, costs or taxes. No stop is applied.")
    put(ws, 3, 1, "What happened in the windows that reached each target: see After the Target.")
    labels = ["Target", "% windows reaching it", "Mean return", "Median return",
              "% ending with a loss", "5th percentile", "95th percentile",
              "95% CVaR (loss; negative = gain)", "Worst", "Best", "Mean change vs no target",
              "Mean / CVaR", "Mean / CVaR: 1st half", "Mean / CVaR: 2nd half"]
    fmts = [None] + [PCT] * 10 + ["0.00"] * 3
    header(ws, 5, labels)
    ws.row_dimensions[5].height = 45
    base = 6
    for k, j in enumerate([None] + list(range(len(levels)))):
        r = base + k
        c = 2 if j is None else 3 + 5 * j
        R = col(c)
        put(ws, r, 1, "No target" if j is None else levels[j], None if j is None else "0.0%")
        f = {3: f"=AVERAGE({R})", 4: f"=MEDIAN({R})", 5: f'=COUNTIF({R},"<0")/COUNT({R})',
             6: f"=PERCENTILE({R},0.05)", 7: f"=PERCENTILE({R},0.95)", 8: f"={tail(R)}",
             9: f"=MIN({R})", 10: f"=MAX({R})", 11: f"=C{r}-$C${base}",
             12: f'=IF(H{r}>0,C{r}/H{r},"n/a")'}
        if j is None:
            put(ws, r, 2, "-").alignment = Alignment(horizontal="right")
        else:
            f[2] = f"=AVERAGE({col(c + 1)})"
        for q, (a, b) in ((13, (first, first + half - 1)), (14, (first + half, last))):
            x = col(c, a, b)
            f[q] = f'=IF({tail(x)}>0,AVERAGE({x})/({tail(x)}),"n/a")'
        for q, formula in f.items():
            put(ws, r, q, formula, fmts[q - 1])
    row = base + len(levels) + 2
    put(ws, row, 1, f"1st half = windows ending {dates[valid[0]]:%Y-%m-%d} to "
        f"{dates[valid[half - 1]]:%Y-%m-%d}; 2nd half = the rest. Halves share some price history.")
    put(ws, row + 1, 1, "Target results are values calculated by the script (blue in Target Data). "
        "Re-run after changing prices or target levels.")
    widths(ws, [14] + [15] * 13)
    ws.freeze_panes = "B6"
    return results


def add_after_target(wb, holds, rng, up_rng, levels, sp, results, subtitle="full history"):
    """What happened in windows that REACHED a target. R = held return from entry to window end.
    Part 1 (STOP_MONTHS) compares holding with selling; sp and results are None if unavailable.
    Part 2 describes holding only, for every holding period."""
    where = "Target Analysis" if "Target Analysis" in wb.sheetnames else "Distribution"
    ws = wb.create_sheet("After the Target", wb.sheetnames.index(where))
    put(ws, 1, 1, f"After the target: was selling better than holding? ({subtitle})").font = Font(
        name="Arial", bold=True, size=14)
    put(ws, 2, 1, "R = return from ENTRY to the END of the window if held. A window 'hits' if any "
        "daily close reached the target. Historical results of overlapping windows, not forecasts.")
    labels = ["Target", "Windows hit", "% of windows hit", "Separate hit episodes",
              "Median days to target", "Median days left after it", "Mean R", "Median R",
              "5th percentile R", "95th percentile R",
              "% ending below target (selling helped)", "% ending flat or down",
              "Exit return (the target)", "Target benefit when hit (exit - mean R)",
              "Benefit: 1st half", "Benefit: 2nd half", "Benefit if sold at trigger close"]
    groups = [(2, 4, "EVIDENCE"), (5, 6, "TIMING (calendar days)"), (7, 12, "IF HELD"),
              (13, 13, "IF SOLD"), (14, 17, "DIFFERENCE (positive = selling did better)")]
    band(ws, 7, f"1. Holding compared with selling at the target: {tag(STOP_MONTHS)} windows",
         len(labels))
    if sp is None:
        put(ws, 8, 1, f"Not available: the {tag(STOP_MONTHS)} holding period is not in this report.")
        row = 10
    else:
        put(ws, 3, 1, "A target raised the MEAN only if benefit is above 0, i.e. mean R of hit windows "
            "is below the target. A positive mean R, or often ending below the target, does not settle it.")
        put(ws, 4, 1, "Link to Target Analysis: mean change vs no target = % of windows hit x target "
            "benefit when hit.")
        put(ws, 5, 1, "'Benefit if sold at trigger close' = mean trigger-day close return - mean R. It "
            "shows how much counting the sale exactly at the target matters; it is not a tradable fill.")
        for a, b, name in groups:
            header(ws, 8, [name] + [""] * (b - a), col=a)
            if b > a:
                ws.merge_cells(start_row=8, start_column=a, end_row=8, end_column=b)
        header(ws, 9, labels)
        ws.row_dimensions[9].height = 58
        count = int((sp >= 0).sum())
        first, last, half = 2, count + 1, count // 2

        def col(c, a=first, b=last):
            L = get_column_letter(c)
            return f"'Target Data'!${L}${a}:${L}${b}"

        row = 10
        for j, lv in enumerate(levels):
            c = 3 + 5 * j
            H, T, D, A, B = col(c + 1), col(c + 2), col(c + 3), col(c + 4), col(2)
            put(ws, row, 1, lv, "0.0%")
            stat_cell(ws, row, 2, f"=SUM({H})", "#,##0")
            stat_cell(ws, row, 3, f"=AVERAGE({H})")
            stat_cell(ws, row, 4, count_separate(np.where(results[j][1] == 1, sp, -1)), "0",
                      color="0000FF")

            def when_hit(c_out, formula, fmt=PCT, array=False):
                stat_cell(ws, row, c_out, f'=IF($B{row}=0,"-",{formula})', fmt, array)

            when_hit(5, f"MEDIAN({D})", "#,##0")         # blank cells (no hit) are ignored
            when_hit(6, f"MEDIAN({A})", "#,##0")
            when_hit(7, f"AVERAGEIF({H},1,{B})")
            when_hit(8, f"MEDIAN(IF({H}=1,{B}))", array=True)
            when_hit(9, f"PERCENTILE(IF({H}=1,{B}),0.05)", array=True)
            when_hit(10, f"PERCENTILE(IF({H}=1,{B}),0.95)", array=True)
            when_hit(11, f'COUNTIFS({H},1,{B},"<"&($A{row}-0.000000001))/$B{row}')
            when_hit(12, f'COUNTIFS({H},1,{B},"<=0")/$B{row}')
            when_hit(13, f"$A{row}")
            when_hit(14, f"M{row}-G{row}")
            for c_out, (a, b) in ((15, (first, first + half - 1)), (16, (first + half, last))):
                h, y = col(c + 1, a, b), col(2, a, b)
                stat_cell(ws, row, c_out, f'=IFERROR($A{row}-AVERAGEIF({h},1,{y}),"-")')
            when_hit(17, f"AVERAGE({T})-G{row}")
            row += 1
        put(ws, row + 1, 1, "1st / 2nd half = the same split of windows by end date as on Target Analysis.")
        row += 3

    width = len(holds) + 1
    band(ws, row, "2. If held: every holding period (no target applied)", width)
    row += 2
    for stat, text in (("count", "Windows hit"), ("mean", "Mean R"), ("median", "Median R"),
                       ("below", "% ending below the target"), ("down", "% ending flat or down")):
        put(ws, row, 1, f"Rose this far above entry: {text}", bold=True)
        header(ws, row + 1, ["Target"] + [f"Hold {tag(h)}" for h in holds])
        row += 2
        for lv in levels:
            put(ws, row, 1, lv, "0.0%")
            for c, h in enumerate(holds, 2):
                U, R, x = up_rng(h, 0), rng(h, 0), at_or_above(lv)
                hit = f'COUNTIF({U},">="&{x})'
                if stat == "count":
                    stat_cell(ws, row, c, f"={hit}", "#,##0")
                elif stat == "mean":
                    stat_cell(ws, row, c, f'=IFERROR(AVERAGEIF({U},">="&{x},{R}),"-")')
                elif stat == "median":
                    stat_cell(ws, row, c, f'=IF({hit}=0,"-",MEDIAN(IF(ISNUMBER({U}),'
                                          f'IF({U}>={x},{R}))))', array=True)
                else:
                    crit = f'"<"&($A{row}-0.000000001)' if stat == "below" else '"<=0"'
                    stat_cell(ws, row, c,
                              f'=IFERROR(COUNTIFS({U},">="&{x},{R},{crit})/{hit},"-")')
            row += 1
        row += 1
    widths(ws, [14] + [15] * max(16, len(holds)))
    ws.freeze_panes = "B7"


# ---------------- STOP + TARGET together ----------------
#   First Hit            -> which came first, and was selling then better than holding?
#   Stop-Target Analysis -> what did each pair change overall?
# Both are grids (stops down, targets across). All numbers are calculated here, not by Excel.

def first_exits(dates, p, starts, stops, targets):
    """For each window and level, the day of the FIRST close that triggers it.

    Same rules as stopped_returns and target_results. Offsets count trading days from the window
    start; a value equal to the window's last offset + 1 means 'never triggered'.
    Returns a dict of arrays with one row per window (windows in end-date order)."""
    ends = np.flatnonzero(starts >= 0)
    first = starts[ends]
    size = ends - first + 1
    n = len(ends)
    out = {"ends": ends, "start": first, "size": size, "held": p[ends] / p[first] - 1}
    for key, levels in (("fixed", stops), ("trail", stops), ("target", targets)):
        out[key] = np.empty((n, len(levels)), dtype=int)
    cuts = np.asarray(stops) - 1e-12
    rises = np.asarray(targets) - 1e-12
    for k, (s, i) in enumerate(zip(first, ends)):
        w = p[s:i + 1]
        gain = w / w[0] - 1
        # The running worst (or best) value only moves one way, so the first crossing can be searched
        out["fixed"][k] = np.searchsorted(-np.minimum.accumulate(gain), cuts)
        trail = w / np.maximum.accumulate(w) - 1
        out["trail"][k] = np.searchsorted(-np.minimum.accumulate(trail), cuts)
        out["target"][k] = np.searchsorted(np.maximum.accumulate(gain), rises)
    return out


def result_stats(x):
    """Mean, median, % losing, 5th percentile, CVaR and Mean/CVaR, defined as on Target Analysis."""
    def tail(v):
        k = math.ceil(len(v) * 0.05)
        return -v[v <= np.partition(v, k - 1)[k - 1] + 1e-12].mean()

    def ratio(v):
        t = tail(v)
        return v.mean() / t if t > 0 else "n/a"

    half = len(x) // 2
    return {"mean": x.mean(), "median": np.median(x), "loss": np.mean(x < 0),
            "p5": np.percentile(x, 5), "cvar": tail(x), "ratio": ratio(x),
            "ratio1": ratio(x[:half]), "ratio2": ratio(x[half:])}


def pair_stats(dates, p, ex, stop_key, a, level, b):
    """Statistics for one stop (column a of ex[stop_key]) with one target (column b)."""
    ends, start, size, held = ex["ends"], ex["start"], ex["size"], ex["held"]
    js, jt = ex[stop_key][:, a], ex["target"][:, b]
    # One close cannot trigger both: a first close at the target is above entry and a new high
    stop_first = js < jt
    target_first = jt < js
    day_s = start + np.minimum(js, size - 1)
    day_t = start + np.minimum(jt, size - 1)
    sale_s = p[day_s] / p[start] - 1                 # stop: sold at the triggering close
    result = np.where(stop_first, sale_s, np.where(target_first, level, held))
    out = result_stats(result)
    out["p_stop"] = stop_first.mean()
    out["p_target"] = target_first.mean()
    out["p_neither"] = 1 - out["p_stop"] - out["p_target"]
    for key, mask, day in (("s", stop_first, day_s), ("t", target_first, day_t)):
        by_row = np.full(len(p), -1)                  # count_separate wants one start per price row
        by_row[ends[mask]] = start[mask]
        out[f"sep_{key}"] = count_separate(by_row)
        out[f"days_{key}"] = (float(np.median((dates[day[mask]] - dates[start[mask]]).days))
                              if mask.any() else "-")

    def among(mask, values):
        return values[mask].mean() if mask.any() else "-"

    # What happened later, had the first exit been ignored (an index below size means it triggered)
    out["s_later"] = among(stop_first, (jt < size).astype(float))
    out["s_sale"] = among(stop_first, sale_s)
    out["s_held"] = among(stop_first, held)
    out["s_benefit"] = among(stop_first, sale_s - held)
    out["s_better"] = among(stop_first, (held < sale_s - 1e-9).astype(float))
    out["t_later"] = among(target_first, (js < size).astype(float))
    out["t_held"] = among(target_first, held)
    out["t_benefit"] = among(target_first, level - held)
    out["t_better"] = among(target_first, (held < level - 1e-9).astype(float))
    return out


def put_grid(ws, row, title, row_items, col_items, value, fmt=PCT):
    """One labelled grid: stops down the side, targets across. None stands for 'no stop/target'.
    Returns the first free row after it."""
    put(ws, row, 1, title, bold=True)
    header(ws, row + 1, ["Stop \u2193   Target \u2192"] + [
        "No target" if t is None else f"{t * 100:g}%" for t in col_items])
    for k, a in enumerate(row_items):
        r = row + 2 + k
        put(ws, r, 1, "No stop" if a is None else a, None if a is None else "0.0%", bold=True)
        for q, b in enumerate(col_items):
            v = value(a, b)
            if not isinstance(v, str):
                v = float(v)                  # medians of days can end in .5
            put(ws, r, 2 + q, v, fmt, color="0000FF").alignment = Alignment(horizontal="right")
    return row + len(row_items) + 3


def contents(ws, row, entries):
    """Clickable list of the grids on a long sheet."""
    for k, (text, target_row) in enumerate(entries):
        cell = put(ws, row + k, 1, f"{text}  (row {target_row})")
        cell.hyperlink = f"#'{ws.title}'!A{target_row}"
        cell.font = Font(name="Arial", color="0563C1", underline="single")


def add_stop_target(wb, dates, p, sp, stops, targets, subtitle="full history"):
    """Writes First Hit and Stop-Target Analysis for the STOP_MONTHS holding period."""
    first_ws = wb.create_sheet("First Hit", wb.sheetnames.index("Distribution"))
    both_ws = wb.create_sheet("Stop-Target Analysis", wb.sheetnames.index("Distribution"))
    ex = first_exits(dates, p, sp, stops, targets)
    n = len(ex["ends"])
    ns, nt = len(stops), len(targets)
    kinds = [("fixed", "FIXED stop (distance below entry price)"),
             ("trail", "TRAILING stop (distance below highest close since entry)")]
    stats = {(key, a, b): pair_stats(dates, p, ex, key, i, b, j)
             for key, _ in kinds for i, a in enumerate(stops)
             for j, b in enumerate(targets)}

    # Reference results: no exit, each stop alone, each target alone
    held = ex["held"]
    alone_target = {b: result_stats(np.where(ex["target"][:, j] < ex["size"], b, held))
                    for j, b in enumerate(targets)}
    none_none = result_stats(held)
    alone_stop = {}
    for key, _ in kinds:
        for i, a in enumerate(stops):
            js = ex[key][:, i]
            sale = p[ex["start"] + np.minimum(js, ex["size"] - 1)] / p[ex["start"]] - 1
            alone_stop[key, a] = result_stats(np.where(js < ex["size"], sale, held))

    def combined(key, a, b):
        if a is None:
            return none_none if b is None else alone_target[b]
        return alone_stop[key, a] if b is None else stats[key, a, b]

    # ---- First Hit ----
    first_grids = [
        ("1. Which came first?", [
            ("% of windows: STOP first", "p_stop", PCT),
            ("% of windows: TARGET first", "p_target", PCT),
            ("% of windows: NEITHER hit", "p_neither", PCT),
            ("Separate episodes: stop first", "sep_s", "#,##0"),
            ("Separate episodes: target first", "sep_t", "#,##0"),
            ("Median calendar days to the stop, when stop first", "days_s", "#,##0.0"),
            ("Median calendar days to the target, when target first", "days_t", "#,##0.0")]),
        ("2a. When the STOP came first", [
            ("% that later reached the target (if not sold)", "s_later", PCT),
            ("Mean return from selling at the stop", "s_sale", PCT),
            ("Mean return if held to the end: stop-first windows", "s_held", PCT),
            ("Stop benefit (sale - held; positive = selling did better)", "s_benefit", PCT),
            ("% of stop-first windows where selling did better", "s_better", PCT)]),
        ("2b. When the TARGET came first", [
            ("% that later triggered the stop (if not sold)", "t_later", PCT),
            ("Mean return if held to the end: target-first windows", "t_held", PCT),
            ("Target benefit (target - held; positive = selling did better)", "t_benefit", PCT),
            ("% of target-first windows where selling did better", "t_better", PCT)])]

    ws = first_ws
    put(ws, 1, 1, f"Which was hit first? {tag(STOP_MONTHS)} windows ({n:,}), {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    notes_ = [
        "First exit wins, using daily CLOSES. Stop: sold at the triggering close. Target: sale counted "
        "AT the target. Then cash at 0%: no re-entry, costs or slippage.",
        "'Held' = return from entry to the end of the window with no stop or target. 'Later' = after "
        "the first exit, had you not sold.",
        "'-' = no window in that group. Check separate episodes before relying on a cell. All numbers "
        "are calculated by the script (blue): re-run after changes."]
    for k, text in enumerate(notes_):
        put(ws, 2 + k, 1, text)
    entries, blocks = [], []
    row = 7 + len(kinds) * len(first_grids)          # leave room for the contents list
    for key, kind_title in kinds:
        band(ws, row, kind_title, nt + 1)
        row += 2
        for section, grids in first_grids:
            entries.append((f"{kind_title.split(' stop')[0]} stop: {section}", row))
            put(ws, row, 1, section, bold=True).font = Font(name="Arial", bold=True, size=12)
            row += 1
            for title, field, fmt in grids:
                row = put_grid(ws, row, title, stops, targets,
                               lambda a, b: stats[key, a, b][field], fmt)
    contents(ws, 6, entries)
    widths(ws, [24] + [11] * nt)
    ws.freeze_panes = "B5"

    # ---- Stop-Target Analysis ----
    ws = both_ws
    put(ws, 1, 1, f"Stop and target together: {tag(STOP_MONTHS)} windows ({n:,}), {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    notes_ = [
        "In each results grid the 'No stop' ROW is the target alone, the 'No target' COLUMN is the stop "
        "alone, and their shared corner is no exit (held).",
        "Compare a pair with those three. Look for groups of neighboring cells that hold in both halves, "
        "not one best cell: many pairs are tried, so some will look good by chance.",
        f"1st half = windows ending {dates[ex['ends'][0]]:%Y-%m-%d} to "
        f"{dates[ex['ends'][n // 2 - 1]]:%Y-%m-%d}; 2nd half = the rest. Halves share some price history.",
        "Mean change vs no exit = % stop first x stop benefit + % target first x target benefit "
        "(from First Hit).",
        "All numbers are calculated by the script (blue): re-run after changes."]
    for k, text in enumerate(notes_):
        put(ws, 2 + k, 1, text)
    result_grids = [("Mean return", "mean", PCT), ("Median return", "median", PCT),
                    ("% ending with a loss", "loss", PCT), ("5th percentile", "p5", PCT),
                    ("95% CVaR (loss; negative = gain)", "cvar", PCT),
                    ("Mean / CVaR", "ratio", "0.00"), ("Mean / CVaR: 1st half", "ratio1", "0.00"),
                    ("Mean / CVaR: 2nd half", "ratio2", "0.00")]
    changes = [("Mean change vs NO EXIT", lambda key, a, b: none_none),
               ("Mean change vs the STOP ALONE (what adding the target did)",
                lambda key, a, b: alone_stop[key, a]),
               ("Mean change vs the TARGET ALONE (what adding the stop did)",
                lambda key, a, b: alone_target[b])]
    entries = []
    row = 9 + len(kinds) * (len(result_grids) + len(changes))
    for key, kind_title in kinds:
        band(ws, row, kind_title, nt + 2)
        row += 2
        short = f"{kind_title.split(' stop')[0]} stop: "
        for title, field, fmt in result_grids:
            entries.append((short + title, row))
            row = put_grid(ws, row, title, [None] + stops, [None] + targets,
                           lambda a, b: combined(key, a, b)[field], fmt)
        for title, base in changes:
            entries.append((short + title, row))
            row = put_grid(ws, row, title, stops, targets,
                           lambda a, b: stats[key, a, b]["mean"] - base(key, a, b)["mean"])
    contents(ws, 8, entries)
    widths(ws, [24] + [11] * (nt + 1))
    ws.freeze_panes = "B7"


def build(prices, name, source, out, max_cvar=MAX_CVAR, reps=BOOTSTRAP_RESAMPLES,
          run_lab=RUN_STOP_LAB, ma_filter=MA_FILTER, ma_period=MA_PERIOD,
          run_after_drawdown=RUN_AFTER_DRAWDOWN):
    dates, p = prices.index, prices.values
    levels = check_levels(STOP_LEVELS)
    targets = sorted(set(TARGET_LEVELS))
    if not targets or not all(v > 0 for v in targets):
        raise SystemExit("TARGET_LEVELS must be decimals above 0 (0.10 = 10%).")
    n = len(p)
    last = n + 1
    filtered = ma_filter != "all"
    if filtered and ma_period >= n:
        raise SystemExit(f"MA period {ma_period} is too long for {n} prices.")
    allowed = entry_allowed(p, ma_filter, ma_period)
    side = "above" if ma_filter == "above" else "at or below"
    subtitle = f"entries {side} {ma_period}-day MA" if filtered else "full history"
    holds, starts = [], {}
    for h in HOLDING_MONTHS:
        sp = start_positions(dates, h)
        if filtered:     # drop windows whose ENTRY day does not meet the condition
            sp = np.where((sp >= 0) & allowed[np.maximum(sp, 0)], sp, -1)
        if (sp >= 0).sum() >= 60:
            holds.append(h)
            starts[h] = sp
        else:
            print(f"Skipping {tag(h)} holding period: fewer than 60 windows"
                  + (" after the MA filter." if filtered else "."))
    if not holds:
        raise SystemExit("History is too short for every holding period.")

    wb = Workbook()
    summ = wb.active
    summ.title = "Risk Summary"
    hist = wb.create_sheet("Distribution")
    worst = wb.create_sheet("Worst Periods")
    data = wb.create_sheet("Data")
    notes = wb.create_sheet("Notes")

    # ---- Data ----
    blocks = ["return", "annualized", "lowest vs entry", "max drawdown"]
    header(data, 1, ["Date", "Adj. price"] + [f"{tag(h)} {b}" for h in holds for b in blocks])
    cols = {h: [get_column_letter(3 + 4 * k + m) for m in range(4)] for k, h in enumerate(holds)}
    rets, dd = {}, {}
    for h in holds:
        sp = starts[h]
        rets[h] = np.where(sp >= 0, p / p[np.maximum(sp, 0)] - 1, np.nan)
        dd[h] = path_drawdowns(p, sp)
    for i, d in enumerate(dates):
        r = i + 2
        put(data, r, 1, d.to_pydatetime(), "yyyy-mm-dd")
        put(data, r, 2, float(p[i]), "#,##0.00", color="0000FF")
        for k, h in enumerate(holds):
            s = starts[h][i]
            if s < 0:
                continue
            c = 3 + 4 * k
            ret = cols[h][0]
            put(data, r, c, f"=B{r}/B{s + 2}-1", PCT)
            if h >= 12:   # annualizing sub-1-year returns is misleading, so leave blank
                put(data, r, c + 1, f"=(1+{ret}{r})^(12/{h})-1", PCT)
            put(data, r, c + 2, f"=MIN(B{s + 2}:B{r})/B{s + 2}-1", PCT)
            # Static value: a path drawdown needs a running peak, impractical as a cell formula
            put(data, r, c + 3, float(dd[h][i]), PCT, color="0000FF")
    data.freeze_panes = "B2"
    widths(data, [13, 13] + [17] * (4 * len(holds)))
    if filtered:   # extra columns at the far right so the existing column positions do not move
        c = 3 + 4 * len(holds)
        header(data, 1, [f"{ma_period}-day SMA", "Qualifies as entry day?"], col=c)
        for i in range(ma_period - 1, n):
            r = i + 2
            put(data, r, c, f"=AVERAGE(B{r - ma_period + 1}:B{r})", "#,##0.00")
            put(data, r, c + 1, "Yes" if allowed[i] else "No", color="0000FF")
        for k in (c, c + 1):
            data.column_dimensions[get_column_letter(k)].width = 24

    # Highest vs entry (MFE) and gain given back: also at the far right, after any MA columns
    up_first = 3 + 4 * len(holds) + (2 if filtered else 0)
    header(data, 1, [f"{tag(h)} {b}" for h in holds for b in ("highest vs entry", "given back")],
           col=up_first)
    up_cols = {h: [get_column_letter(up_first + 2 * k + m) for m in range(2)]
               for k, h in enumerate(holds)}
    for k, h in enumerate(holds):
        for i in np.flatnonzero(starts[h] >= 0):
            r, s, c = i + 2, starts[h][i], up_first + 2 * k
            put(data, r, c, f"=MAX(B{s + 2}:B{r})/B{s + 2}-1", PCT)
            put(data, r, c + 1, f"={up_cols[h][0]}{r}-{cols[h][0]}{r}", PCT)
        for letter in up_cols[h]:
            data.column_dimensions[letter].width = 21

    def up_rng(h, m):
        """Data range: m = 0 highest vs entry, 1 gain given back."""
        first = int(np.argmax(starts[h] >= 0)) + 2
        return f"Data!${up_cols[h][m]}${first}:${up_cols[h][m]}${last}"

    def rng(h, m):
        first = int(np.argmax(starts[h] >= 0)) + 2
        return f"Data!${cols[h][m]}${first}:${cols[h][m]}${last}"

    # ---- Risk Summary: one column per holding period, full history ----
    def cvar(q):
        return ('=MAX(0,-AVERAGEIF({R},"<="&(SMALL({R},MAX(1,ROUNDUP(COUNT({R})*%s,0)))+1E-12),{R}))' % q)

    def prob(key, x):
        return '=COUNTIF({%s},"%s")/COUNT({%s})' % (key, x, key)

    sections = [
        ("Sample", [
            ("Windows (overlapping)", "=COUNT({R})", "#,##0"),
            ("Approx. non-overlapping periods", "=({LASTDATE}-{FIRSTDATE})/365.25*12/{H}", "0.0")]),
        ("Distribution of holding-period return (cumulative)", [
            ("Mean", "=AVERAGE({R})", PCT), ("Median", "=MEDIAN({R})", PCT),
            ("Std dev", "=STDEV({R})", PCT), ("Skew", "=SKEW({R})", "0.00"),
            ("Excess kurtosis", "=KURT({R})", "0.00"), ("Worst", "=MIN({R})", PCT)]
            + [(f"{q}th percentile" if q != 1 else "1st percentile",
                "=PERCENTILE({R},%s)" % (q / 100), PCT) for q in (1, 5, 10, 25, 75, 90, 95, 99)]
            + [("Best", "=MAX({R})", PCT)]),
        ("Chance of ENDING with a loss", [("Any loss", prob("R", "<0"), PCT)]
            + [(f"Loss worse than {lv * 100:g}%", prob("R", f"<{-lv - 1e-12:.12f}"), PCT)
               for lv in levels]),
        ("Tail risk (loss shown as a positive number; 0% = no loss at that level)", [
            ("95% VaR", "=MAX(0,-PERCENTILE({R},0.05))", PCT),
            ("95% CVaR (average of worst 5%)", cvar(0.05), PCT),
            ("99% VaR", "=MAX(0,-PERCENTILE({R},0.01))", PCT),
            ("99% CVaR (average of worst 1%)", cvar(0.01), PCT)]),
        ("Annualized returns", [
            ("Median", "=MEDIAN({A})", PCT), ("5th percentile", "=PERCENTILE({A},0.05)", PCT),
            ("1st percentile", "=PERCENTILE({A},0.01)", PCT), ("Worst", "=MIN({A})", PCT)]),
        ("DURING the holding period: fall below entry price (daily closes)", [
            (f"Chance of being down {lv * 100:g}% or more at some point",
             prob("L", f"<={at_or_below(lv)}"), PCT)
            for lv in levels]
            + [("Median lowest point", "=MEDIAN({L})", PCT),
               ("5th percentile lowest point", "=PERCENTILE({L},0.05)", PCT),
               ("Worst lowest point", "=MIN({L})", PCT)]),
        ("DURING the holding period: peak-to-trough drawdown (daily closes)", [
            ("Median max drawdown", "=MEDIAN({D})", PCT),
            ("Severe case (5th percentile)", "=PERCENTILE({D},0.05)", PCT),
            ("Worst max drawdown", "=MIN({D})", PCT)]
            + [(f"Chance of a drawdown of {lv * 100:g}% or more",
                prob("D", f"<={at_or_below(lv)}"), PCT) for lv in levels]),
    ]
    put(summ, 1, 1, f"{name}: holding-period risk, {subtitle}").font = Font(
        name="Arial", bold=True, size=14)
    put(summ, 2, 1, f"Prices {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}. Each trading day (once history allows) "
        "ends one window. Historical frequencies, not forecasts.")
    if filtered:
        put(summ, 3, 1, "ENTRY FILTER: " + filter_text(ma_filter, ma_period) + ".", bold=True,
            color="C00000")
    header(summ, 4, ["Measure"] + [f"Hold {tag(h)}" for h in holds])
    row = 5
    for title, items in sections:
        put(summ, row, 1, title, bold=True)
        for c in range(1, len(holds) + 2):
            summ.cell(row, c).fill = PatternFill("solid", fgColor="D9E1F2")
        row += 1
        for label, f, fmt in items:
            put(summ, row, 1, label)
            for c, h in enumerate(holds, 2):
                first = int(np.argmax(starts[h] >= 0)) + 2
                if title == "Annualized returns" and h < 12:
                    put(summ, row, c, "n/a").alignment = Alignment(horizontal="right")
                    continue
                if filtered and label == "Approx. non-overlapping periods":
                    # the date-span formula would overstate the evidence when windows are filtered out
                    put(summ, row, c, count_separate(starts[h]), "0", color="0000FF")
                    continue
                put(summ, row, c, f.format(R=rng(h, 0), A=rng(h, 1), L=rng(h, 2), D=rng(h, 3),
                                           H=h, FIRSTDATE=f"Data!$A${first}",
                                           LASTDATE=f"Data!$A${last}"), fmt)
            row += 1
    widths(summ, [50] + [14] * len(holds))
    summ.freeze_panes = "B5"

    for kind in DEPTH_SHEETS:
        add_depth_analysis(wb, holds, rng, levels, kind, subtitle)

    # ---- Distribution: histogram + cumulative probability ----
    row = 1
    for h in holds:
        vals = rets[h][~np.isnan(rets[h])]
        lo, hi = np.percentile(vals, [0.5, 99.5])
        raw = max((hi - lo) / HIST_BINS, 0.001)
        mag = 10 ** math.floor(math.log10(raw))
        width = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
        low = math.floor(lo / width) * width
        nb = max(int(math.ceil((hi - low) / width)), 5)
        put(hist, row, 1, f"{tag(h)} holding period", bold=True)
        put(hist, row + 1, 1, "First edge"); put(hist, row + 1, 2, round(low, 6), PCT, color="0000FF")
        put(hist, row + 2, 1, "Bin width"); put(hist, row + 2, 2, round(width, 6), PCT, color="0000FF")
        header(hist, row + 3, ["From", "To (below)", "Bin", "Windows", "Frequency", "Cumulative"])
        t = row + 4
        end = t + nb + 1
        x = rng(h, 0)
        for b in range(nb + 2):
            r = t + b
            cond = []
            if b > 0:
                put(hist, r, 1, f"=$B${row + 1}" if b == 1 else f"=B{r - 1}", PCT)
                cond.append(f'{x},">="&$A{r}')
            if b < nb + 1:
                put(hist, r, 2, f"=$B${row + 1}" if b == 0 else f"=A{r}+$B${row + 2}", PCT)
                cond.append(f'{x},"<"&$B{r}')
            lf = "0%" if abs(width * 100 - round(width * 100)) < 1e-9 else "0.0%"
            label = (f'="<"&TEXT(B{r},"{lf}")' if b == 0 else
                     f'=">="&TEXT(A{r},"{lf}")' if b == nb + 1 else f'=TEXT(A{r},"{lf}")')
            put(hist, r, 3, label).alignment = Alignment(horizontal="center")
            put(hist, r, 4, f"=COUNTIFS({','.join(cond)})", "#,##0")
            put(hist, r, 5, f"=D{r}/SUM($D${t}:$D${end})", PCT)
            put(hist, r, 6, f"=SUM($D${t}:D{r})/SUM($D${t}:$D${end})", PCT)
        ch = BarChart()
        ch.add_data(Reference(hist, min_col=5, min_row=t, max_row=end))
        ch.set_categories(Reference(hist, min_col=3, min_row=t, max_row=end))
        ch.gapWidth = 10
        ch.series[0].graphicalProperties.solidFill = "2F5597"
        chart_name = f"{name}: distribution of {tag(h)} returns"
        if filtered:
            chart_name += f" ({subtitle})"
        style_chart(ch, chart_name, "Share of windows",
                    "Holding-period return (bin lower edge)")
        hist.add_chart(ch, f"H{row}")
        row = max(end + 3, row + 22)
    widths(hist, [11, 11, 10, 11, 12, 12])

    # ---- Worst Periods ----
    put(worst, 1, 1, "Five worst windows per holding period. Windows in each list do not overlap "
        "(selected when the script runs).", bold=True)
    row = 3
    for h in holds:
        put(worst, row, 1, f"{tag(h)} holding period", bold=True)
        header(worst, row + 1, ["Rank", "Start date", "End date", "Return",
                                "Lowest vs entry", "Max drawdown"])
        row += 2
        for rank, i in enumerate(worst_episodes(rets[h], starts[h]), 1):
            r = i + 2
            put(worst, row, 1, rank)
            put(worst, row, 2, f"=Data!A{starts[h][i] + 2}", "yyyy-mm-dd")
            put(worst, row, 3, f"=Data!A{r}", "yyyy-mm-dd")
            for c, m in zip((4, 5, 6), (0, 2, 3)):
                put(worst, row, c, f"=Data!{cols[h][m]}{r}", PCT)
            row += 1
        row += 2
    widths(worst, [8, 14, 14, 13, 17, 15])

    # ---- Notes ----
    info = [
        ("Instrument", name), ("Data source", source), ("Run date", f"{dt.date.today():%Y-%m-%d}"),
        ("Window", "End price / start price - 1. Start = last trading day on or before the same "
                   "date N months earlier. A new window ends every trading day."),
        ("Overlap", "Windows overlap heavily, so they are not independent. Chances are shares of "
                    "historical windows. Long horizons and 99% tail figures rest on few episodes."),
        ("Annualized", "Shown only for holding periods of 1 year or more."),
        ("VaR / CVaR", "Historical, over the whole holding period (not scaled from daily data). "
                       "CVaR averages the worst 5% or 1% of windows (count rounded up; ties included)."),
        ("Lowest vs entry", "Lowest daily close in the window relative to the starting price."),
        ("Max drawdown", "Largest fall from a running peak to a later close within the window. "
                         "Stored as values calculated by the script."),
        ("Not captured", "Intraday lows, inflation, taxes, costs, currency effects."),
        ("Colors / editing", "Blue = values. Black = formulas. After changing prices or dates, "
                             "re-run the script (drawdowns and worst-period lists are not live)."),
    ]
    if filtered:
        info.append(("Entry filter", filter_text(ma_filter, ma_period).capitalize() + ". Checked on the "
                     "window's start date only; the holding period and stops then run as usual. "
                     "'Full history' and 'all windows' elsewhere mean all QUALIFYING windows. "
                     "'Approx. non-overlapping periods' is a count of qualifying windows that do not overlap. "
                     "Changing prices needs a re-run."))
    info += [
        ("Highest vs entry", "Highest daily close in the window relative to the starting price (MFE). "
                             "Given back = highest vs entry - ending return."),
        ("Targets", "Triggered by the first daily close at or above the target; the sale is counted at "
                    "the target itself. This only approximates a sell limit order: intraday highs and "
                    "price gaps are not modelled. Cash then earns 0%. No stop, re-entry, costs or taxes."),
        ("Stop + target", "First Hit and Stop-Target Analysis: whichever triggers first ends the "
                          "investment. The stop sells at its triggering close; the target sale is "
                          "counted at the target. Then cash at 0%. Values calculated by the script."),
    ]
    header(notes, 1, ["Item", "Detail"])
    for i, (a, b) in enumerate(info, 2):
        put(notes, i, 1, a, bold=True)
        put(notes, i, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
    widths(notes, [18, 100])

    hits = None
    if STOP_MONTHS in holds:
        hits = add_stop_analysis(wb, dates, p, starts[STOP_MONTHS], cols[STOP_MONTHS][0], levels,
                                 subtitle)
    add_after_hit(wb, holds, rng, levels, starts.get(STOP_MONTHS), hits, subtitle)
    if run_after_drawdown:
        add_after_drawdown(wb, dates, p, levels)
    else:
        print("After Drawdown: OFF (use --after-drawdown to run it)")
    if STOP_MONTHS in holds:
        if run_lab:
            add_stop_lab(wb, dates, p, starts[STOP_MONTHS], STOP_MONTHS, max_cvar, reps,
                         levels, levels, ma_filter, ma_period)
        else:
            print("Stop testing lab: OFF (use --stop-lab to run it)")

    # Target tabs go after all stop tabs, just before Distribution
    add_mfe_analysis(wb, holds, rng, up_rng, targets, subtitle)
    results = None
    if STOP_MONTHS in holds:
        results = add_target_analysis(wb, dates, p, starts[STOP_MONTHS], cols[STOP_MONTHS][0],
                                      targets, subtitle)
    add_after_target(wb, holds, rng, up_rng, targets, starts.get(STOP_MONTHS), results, subtitle)
    if STOP_MONTHS in holds:
        add_stop_target(wb, dates, p, starts[STOP_MONTHS], levels, targets, subtitle)

    for ws in wb.worksheets:
        ws.page_setup.orientation = "landscape"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToHeight = 0
    wb.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default=TICKER)
    ap.add_argument("--csv", help="use a local price file instead of downloading")
    ap.add_argument("--out", help="output .xlsx name (saved in results/) or a path with folders")
    ap.add_argument("--max-cvar", type=float, default=MAX_CVAR,
                    help="max acceptable 95%% CVaR as a decimal, e.g. 0.12")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES,
                    help="bootstrap resamples per block length (0 = off)")
    ap.add_argument("--stop-lab", action=argparse.BooleanOptionalAction, default=RUN_STOP_LAB,
                    help="run (--stop-lab) or skip (--no-stop-lab) the stop testing lab")
    ap.add_argument("--after-drawdown", action=argparse.BooleanOptionalAction, default=RUN_AFTER_DRAWDOWN,
                    help="run (--after-drawdown) or skip (--no-after-drawdown) the After Drawdown sheets")
    ap.add_argument("--ma-filter", choices=["all", "above", "below"], type=str.lower, default=MA_FILTER,
                    help="which entry days to test: all, above the MA, or below (at/below) it")
    ap.add_argument("--ma-period", type=int, default=MA_PERIOD,
                    help="simple moving average length in trading days")
    a = ap.parse_args()
    if a.ma_filter not in ("all", "above", "below"):
        ap.error('MA_FILTER must be "all", "above" or "below"')
    if a.ma_period < 2:
        ap.error("the MA period must be at least 2")
    if not 0 < a.max_cvar < 1:
        ap.error("--max-cvar must be a decimal between 0 and 1 (0.12 = 12%)")
    label = a.ticker if not a.csv else (a.ticker if a.ticker != TICKER else "CSV data")
    series, src = load_prices(a.ticker, a.csv)
    safe = "".join(ch for ch in label if ch.isalnum() or ch in "-_") or "output"
    if a.ma_filter != "all":        # separate default file name, so runs do not overwrite each other
        safe += f"_{'above' if a.ma_filter == 'above' else 'atbelow'}{a.ma_period}MA"
    out = Path(a.out or f"risk_distribution_{safe}.xlsx")
    if out.parent == Path("."):          # bare file name -> results folder
        out = RESULTS_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    build(series, label, src, out, a.max_cvar, a.bootstrap, a.stop_lab, a.ma_filter, a.ma_period,
          a.after_drawdown)
