"""
After Drawdown: the market is some % below its all-time high. Buy now, or wait?
Runs on its own, or as part of risk_distribution.py. Keep prices.py in the same folder.

Run:  python after_drawdown.py                       (settings below)
      python after_drawdown.py --ticker ^GSPC
      python after_drawdown.py --csv prices.csv      (Date + 'Adj Close' or 'Close')
"""
import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule, FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula

from prices import load_prices

# ---------------- SETTINGS (edit these) ----------------
# used when run on its own
TICKER = "BTC-USD"                        
# drawdown levels when run on its own 
# (inside the full report: STOP_LEVELS in risk_distribution.py)
 # 5% to 75% in 5% steps
DRAWDOWN_LEVELS = (np.arange(5, 80, 5) / 100).tolist()  
# further fall from the signal close (also the rebound size)
# 5% to 75% in 5% steps
FURTHER_DROPS = (np.arange(5, 80, 5) / 100).tolist()   
# longest wait, in months; then buy anyway 
WAIT_MONTHS = [1, 3, 6, 12, 18, 24] 
# results measured this many months after the signal              
RESULT_MONTHS = [12, 24, 36, 60]
# headline wait and result period (must be in the lists above)            
HEADLINE_WAIT_MONTHS, HEADLINE_RESULT_MONTHS = 3, 12
# ASSUMED yearly cash yield while waiting (e.g. 3% = 0.03)            
CASH_RATE = 0.0
# fewer cases than this is flagged                             
MIN_CASES = 10
# deepest episodes left out in the robustness check                            
CRASHES_EXCLUDED = 3                               
# -------------------------------------------------------

PCT = '0.0%;-0.0%;0.0%'
SHEET, DATA = "After Drawdown", "After Drawdown Data"


def episodes(p):
    """(peak row, end row exclusive, recovery row or None) for each fall from an all-time high."""
    out, peak, below = [], 0, False
    for i in range(1, len(p)):
        if p[i] >= p[peak]:
            if below:
                out.append((peak, i, i))
            peak, below = i, False
        else:
            below = True
    if below:
        out.append((peak, len(p), None))
    return out


def signals(p, eps, drawdown_level):
    """First close at least drawdown_level below the peak, once per episode: (episode number, row)."""
    out = []
    for k, (a, b, _) in enumerate(eps):
        hit = np.flatnonzero(p[a:b] / p[a] - 1 <= -drawdown_level + 1e-12)
        if len(hit):
            out.append((k, a + int(hit[0])))
    return out


def row_on(dates, s, months):
    """Last row on/before dates[s] + months; None if the history does not reach that date."""
    target = dates[s] + pd.DateOffset(months=months)
    if target > dates[-1]:
        return None
    return int(dates.searchsorted(target, side="right")) - 1


def case(dates, p, peak, s, drop, deadline_row, end_row):
    """One signal at row s: wait until deadline_row at the latest, measure at end_row."""
    def wealth(j):      # 1 unit of money: cash until row j, then invested until row e
        return (1 + CASH_RATE) ** ((dates[j] - dates[s]).days / 365.25) * p[end_row] / p[j]

    w = p[s + 1:deadline_row + 1]
    low = np.flatnonzero(w <= p[s] * (1 - drop) + 1e-9)
    up = np.flatnonzero(w >= p[s] * (1 + drop) - 1e-9)
    back = np.flatnonzero(w >= p[peak])
    jl = s + 1 + int(low[0]) if len(low) else None
    first = "Neither"
    if len(low) and (not len(up) or low[0] < up[0]):
        first = "Fall"
    elif len(up):
        first = "Rise"
    reb = np.flatnonzero(w >= np.minimum.accumulate(p[s:deadline_row + 1])[1:] * (1 + drop) - 1e-9)
    now = wealth(s) - 1
    wait = wealth(jl if jl is not None else deadline_row) - 1
    rebound = wealth(s + 1 + int(reb[0]) if len(reb) else deadline_row) - 1
    return dict(filled=int(jl is not None), days=(dates[jl] - dates[s]).days if jl is not None else None,
                first=first, regained=int(len(back) > 0), now=now, wait=wait, split=(now + wait) / 2,
                rebound=rebound, diff=wait - now, dsplit=(wait - now) / 2, dreb=rebound - now)


def all_cases(dates, p, levels):
    eps = episodes(p)
    rows = []
    for level in levels:
        for k, s in signals(p, eps, level):
            for horizon in RESULT_MONTHS:
                end_row = row_on(dates, s, horizon)
                if end_row is None:
                    continue
                path = p[s:end_row + 1] / p[s] - 1
                for wait_months in WAIT_MONTHS:
                    deadline_row = row_on(dates, s, wait_months)
                    if wait_months > horizon or deadline_row is None:
                        continue
                    for drop in FURTHER_DROPS:
                        c = case(dates, p, eps[k][0], s, drop, deadline_row, end_row)
                        c.update(drawdown_level=level, result_months=horizon,
                                 wait_months=wait_months, further_drop=drop,
                                 episode=k, date=dates[s],
                                 mae=float(path.min()), mfe=float(path.max()))
                        rows.append(c)
    cols = ["drawdown_level", "result_months", "wait_months", "further_drop", "episode", "date", "filled", "days", "first", "regained", "now",
            "wait", "split", "rebound", "diff", "dsplit", "dreb", "mae", "mfe"]
    return eps, pd.DataFrame(rows, columns=cols)


def add_after_drawdown(wb, dates, p, levels):
    for v, allowed in ((HEADLINE_WAIT_MONTHS, WAIT_MONTHS), (HEADLINE_RESULT_MONTHS, RESULT_MONTHS)):
        if v not in allowed:
            raise SystemExit("After Drawdown: headline settings must be in WAIT_MONTHS and RESULT_MONTHS.")
    eps, df = all_cases(dates, p, levels)
    if df.empty:
        print("After Drawdown: skipped, no completed cases.")
        return False
    # inside the full report the tabs sit after "After the Hit" and before "Notes"
    names_now = wb.sheetnames
    ws = wb.create_sheet(SHEET, names_now.index("After the Hit") + 1 if "After the Hit" in names_now else None)
    data = wb.create_sheet(DATA, wb.sheetnames.index("Notes") if "Notes" in names_now else None)

    def put(sh, r, c, v, fmt=None, bold=False, color="000000"):
        cell = sh.cell(r, c, v)
        cell.font = Font(name="Arial", bold=bold, color=color)
        if fmt:
            cell.number_format = fmt
        return cell

    def head(sh, r, values):
        for c, v in enumerate(values, 1):
            cell = put(sh, r, c, v, bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F3864")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def title(r, text, n=10):
        put(ws, r, 1, text, bold=True)
        for c in range(1, n + 1):
            ws.cell(r, c).fill = PatternFill("solid", fgColor="D9E1F2")

    # ---- data sheet ----
    names = ["Drawdown level", "Result months", "Wait months", "Further drop", "Episode", "Signal date", "Fell further in time",
             "Days to fall", "First: further fall / equal rise", "Regained peak within wait", "Buy now",
             "Wait for lower", "Half and half", "Wait for rebound", "Wait - now", "Split - now",
             "Rebound - now", "MAE (buy now)", "MFE (buy now)"]
    head(data, 1, names)
    for r, rec in enumerate(df.itertuples(index=False), 2):
        for c, v in enumerate(rec, 1):
            if c == 6:
                put(data, r, c, v.to_pydatetime(), "yyyy-mm-dd")
            elif c == 5:
                put(data, r, c, int(v) + 1)
            elif v is not None and not (isinstance(v, float) and np.isnan(v)):
                fmt = PCT if c in (1, 4) or c >= 11 else None
                put(data, r, c, v, fmt, color="0000FF")
    last = len(df) + 1
    data.freeze_panes = "A2"
    data.auto_filter.ref = f"A1:S{last}"
    for c in range(1, 20):
        data.column_dimensions[get_column_letter(c)].width = 15

    def col(name):
        letter = get_column_letter(names.index(name) + 1)
        return f"'{DATA}'!${letter}$2:${letter}${last}"

    put(ws, 1, 1, "After Drawdown: buy now, or wait?").font = Font(name="Arial", bold=True, size=14)
    for r, text in enumerate([
            "Signal = first daily close at the chosen drawdown or more below the all-time high, once per episode. "
            "Full price history (the MA filter is not applied here).",
            f"Wait for lower: buy at the first close lower than the SIGNAL close by the further drop or more; "
            f"if none within the longest wait, buy when it ends. Cash earns {CASH_RATE:.0%} a year (assumed).",
            "Value of waiting = ending wealth if waiting minus if buying now, same end date "
            "(% of the money invested). Above 0 = waiting did better.",
            f"Few cases = weak evidence (flagged below {MIN_CASES}). Historical results, not forecasts. "
            "No costs or taxes."], 2):
        put(ws, r, 1, text)

    # ---- 1. today ----
    peak = int(np.flatnonzero(p == np.maximum.accumulate(p))[-1])
    now_dd = p[-1] / p[peak] - 1
    deepest = p[peak:].min() / p[peak] - 1
    reached = [level for level in levels if deepest <= -level + 1e-12]
    title(7, "1. Today")
    for r, (a, v, fmt) in enumerate([
            ("Last price date", dates[-1].to_pydatetime(), "yyyy-mm-dd"),
            ("All-time high date", dates[peak].to_pydatetime(), "yyyy-mm-dd"),
            ("Drawdown now", float(now_dd), PCT),
            ("Deepest in this episode", float(deepest), PCT),
            ("Deepest level already signalled", max(reached) if reached else "none", PCT)], 8):
        put(ws, r, 1, a)
        put(ws, r, 2, v, fmt, color="0000FF")

    # ---- 2. chosen case (live formulas) ----
    title(14, "2. Choose a case (yellow cells)")
    default_level = max(reached) if reached else (0.20 if 0.20 in levels else levels[0])
    choices = [("Drawdown level", default_level, levels, PCT), ("Result after (months)", HEADLINE_RESULT_MONTHS, RESULT_MONTHS, "0"),
               ("Further drop (section 5)", 0.10 if 0.10 in FURTHER_DROPS else FURTHER_DROPS[0], FURTHER_DROPS, PCT),
               ("Longest wait in months (section 5)", HEADLINE_WAIT_MONTHS, WAIT_MONTHS, "0")]
    for r, (a, v, options, fmt) in enumerate(choices, 15):
        put(ws, r, 1, a)
        cell = put(ws, r, 2, v, fmt, bold=True)
        cell.fill = PatternFill("solid", fgColor="FFF2CC")
        dv = DataValidation(type="list", formula1='"' + ",".join(f"{o:g}" for o in options) + '"')
        ws.add_data_validation(dv)
        dv.add(cell)

    def crit(wait, drop):
        return f'{col("Drawdown level")},$B$15,{col("Result months")},$B$16,{col("Wait months")},{wait},{col("Further drop")},{drop}'

    def count(wait, drop, extra=""):
        return f"COUNTIFS({crit(wait, drop)}{extra})"

    def grid(r, text, formula, fmt):
        title(r, text)
        head(ws, r + 1, ["Further drop \\ longest wait"] + [f"{wait}M" for wait in WAIT_MONTHS])
        for i, drop in enumerate(FURTHER_DROPS):
            rr = r + 2 + i
            put(ws, rr, 1, drop, PCT, bold=True)
            for j, wait in enumerate(WAIT_MONTHS):
                put(ws, rr, 2 + j, f'=IFERROR({formula(wait, f"$A{rr}")},"n/a")', fmt)
        return r + len(FURTHER_DROPS) + 3

    r = grid(20, "3a. Value of waiting for a lower price (average)",
             lambda wait, drop: f'AVERAGEIFS({col("Wait - now")},{crit(wait, drop)})', PCT)
    r = grid(r, "3b. Cases behind each cell", lambda wait, drop: count(wait, drop), "0")
    r = grid(r, "3c. Share of cases where waiting beat buying now",
             lambda wait, drop: f'{count(wait, drop, "," + col("Wait - now") + chr(44) + chr(34) + ">0" + chr(34))}/{count(wait, drop)}', PCT)
    r = grid(r, "4a. Chance of the further drop within the wait",
             lambda wait, drop: f'AVERAGEIFS({col("Fell further in time")},{crit(wait, drop)})', PCT)
    for label, key in (("4b. Chance of falling by that amount BEFORE rising by it", "Fall"),
                       ("4c. Chance of rising by that amount BEFORE falling by it", "Rise"),
                       ("4d. Chance of neither within the wait", "Neither")):
        r = grid(r, label, lambda wait, drop, k=key:
                 f'{count(wait, drop, "," + col("First: further fall / equal rise") + ",\"" + k + "\"")}/{count(wait, drop)}', PCT)
    r = grid(r, "4e. Average days to the lower price (cases that got there)",
             lambda wait, drop: f'AVERAGEIFS({col("Days to fall")},{crit(wait, drop)},{col("Fell further in time")},1)', "0")
    r = grid(r, "4f. When the lower price never came: average value of waiting (the cost of missing)",
             lambda wait, drop: f'AVERAGEIFS({col("Wait - now")},{crit(wait, drop)},{col("Fell further in time")},0)', PCT)
    r = grid(r, "4g. Chance of regaining the old high within the wait",
             lambda wait, drop: f'AVERAGEIFS({col("Regained peak within wait")},{crit(wait, drop)})', PCT)

    # ---- 5. rules for the chosen case ----
    title(r, "5. Entry rules compared for the chosen case. Return on the money after the result period")
    head(ws, r + 1, ["Rule", "Cases", "Mean", "Median", "% positive", "5th percentile", "Worst",
                     "Mean minus buy now"])
    mask = "*".join(f"({col(n)}={v})" for n, v in
                    (("Drawdown level", "$B$15"), ("Result months", "$B$16"),
                     ("Further drop", "$B$17"), ("Wait months", "$B$18")))
    base = r + 2
    for i, name in enumerate(["Buy now", "Wait for lower", "Half and half", "Wait for rebound"]):
        rr = base + i
        v = col(name)
        put(ws, rr, 1, name)
        put(ws, rr, 2, "=" + count("$B$18", "$B$17"), "0")
        put(ws, rr, 3, f'=IFERROR(AVERAGEIFS({v},{crit("$B$18", "$B$17")}),"n/a")', PCT)
        for c, f, fmt in ((4, f"MEDIAN(IF({mask},{v}))", PCT),
                          (5, f"SUM({mask}*({v}>0))/SUM({mask})", PCT),
                          (6, f"PERCENTILE(IF({mask},{v}),0.05)", PCT),
                          (7, f"MIN(IF({mask},{v}))", PCT)):
            ref = f"{get_column_letter(c)}{rr}"
            put(ws, rr, c, ArrayFormula(ref, f'=IF($B{rr}=0,"n/a",{f})'), fmt)
        put(ws, rr, 8, f'=IFERROR(C{rr}-C${base},"n/a")', PCT)
    put(ws, base + 4, 1, "Rebound = buy at the first close above the lowest close since the signal by the further drop; "
        "else buy when the wait ends.")
    r = base + 6

    # ---- 5b. value of waiting: drawdown level x further drop, one table per wait ----
    last_col = len(FURTHER_DROPS) + 2
    last_letter = get_column_letter(last_col)
    title(r, "5b. Value of waiting maps (average), one table per longest wait. "
             "Result period = yellow cell B16", last_col)
    put(ws, r + 1, 1, "Rows: drawdown level. Columns: further drop. Green = waiting did better, "
        f"red = buying now did better. Grey italic rows have fewer than {MIN_CASES} cases. "
        "n/a = no cases, or the wait is longer than the result period.")
    r += 3
    for months in WAIT_MONTHS:
        put(ws, r, 1, f"Longest wait: {months}M", bold=True)
        head(ws, r + 1, ["Drawdown level \\ further drop", "Cases"] + list(FURTHER_DROPS))
        for c in range(3, last_col + 1):
            ws.cell(r + 1, c).number_format = PCT
        first = r + 2
        for i, level in enumerate(levels):
            rr = first + i
            put(ws, rr, 1, level, PCT, bold=True)
            base_crit = (f'{col("Drawdown level")},$A{rr},{col("Result months")},$B$16,'
                         f'{col("Wait months")},{months}')
            put(ws, rr, 2, f'=COUNTIFS({base_crit},{col("Further drop")},{FURTHER_DROPS[0]})', "0")
            for c in range(3, last_col + 1):
                letter = get_column_letter(c)
                put(ws, rr, c, f'=IFERROR(AVERAGEIFS({col("Wait - now")},{base_crit},'
                    f'{col("Further drop")},{letter}${r + 1}),"n/a")', PCT)
        end = first + len(levels) - 1
        # few cases first, so the grey italic font applies to the whole row
        ws.conditional_formatting.add(f"A{first}:{last_letter}{end}", FormulaRule(
            formula=[f"$B{first}<{MIN_CASES}"], font=Font(italic=True, color="808080")))
        ws.conditional_formatting.add(f"C{first}:{last_letter}{end}", ColorScaleRule(
            start_type="num", start_value=-0.5, start_color="F8696B",
            mid_type="num", mid_value=0, mid_color="FFFFFF",
            end_type="num", end_value=0.5, end_color="63BE7B"))
        r = end + 3

    # ---- 6. headline for every level ----
    hd = df[(df["wait_months"] == HEADLINE_WAIT_MONTHS) & (df["result_months"] == HEADLINE_RESULT_MONTHS)]
    title(r, f"6. Every level: wait up to {HEADLINE_WAIT_MONTHS}M, result after {HEADLINE_RESULT_MONTHS}M", 11)
    head(ws, r + 1, ["Drawdown level", "Cases", "Evidence", "Buy now: mean", "Buy now: median",
                     "Buy now: % positive", "Buy now: median MAE", "Buy now: median MFE"]
         + [f"Value of waiting for {drop:.0%} more" for drop in FURTHER_DROPS])
    r += 2
    for level in levels:
        g = hd[hd["drawdown_level"] == level]
        one = g[g["further_drop"] == FURTHER_DROPS[0]]
        n = len(one)
        put(ws, r, 1, level, PCT, bold=True)
        put(ws, r, 2, n, "0", color="0000FF")
        put(ws, r, 3, "none" if n == 0 else "FEW CASES" if n < MIN_CASES else "ok",
            color="C00000" if n < MIN_CASES else "000000")
        if n:
            vals = [one["now"].mean(), one["now"].median(), (one["now"] > 0).mean(),
                    one["mae"].median(), one["mfe"].median()]
            vals += [g[g["further_drop"] == drop]["diff"].mean() for drop in FURTHER_DROPS]
            for c, v in enumerate(vals, 4):
                put(ws, r, c, float(v), PCT, color="0000FF")
        r += 1
    every = [row_on(dates, s, HEADLINE_RESULT_MONTHS) for s in range(len(p))]
    allr = np.array([p[e] / p[s] - 1 for s, e in enumerate(every) if e is not None])
    put(ws, r, 1, "Any day (baseline)")
    for c, v in ((4, allr.mean()), (5, np.median(allr)), (6, (allr > 0).mean())):
        put(ws, r, c, float(v), PCT, color="0000FF")
    r += 2

    # ---- 7. robustness ----
    depth = {k: p[a:b].min() / p[a] - 1 for k, (a, b, _) in enumerate(eps)}
    big = sorted(depth, key=depth.get)[:CRASHES_EXCLUDED]
    title(r, f"7. Does it hold up? Average value of waiting ({HEADLINE_WAIT_MONTHS}M wait, {HEADLINE_RESULT_MONTHS}M result)")
    head(ws, r + 1, ["Drawdown level", "Further drop", "All cases", "Earlier half", "Later half",
                     f"Without {CRASHES_EXCLUDED} deepest crashes", "Cases", "Cases without crashes"])
    r += 2
    for level in levels:
        for drop in FURTHER_DROPS:
            g = hd[(hd["drawdown_level"] == level) & (hd["further_drop"] == drop)].sort_values("date")
            if g.empty:
                continue
            half = len(g) // 2
            rest = g[~g["episode"].isin(big)]
            put(ws, r, 1, level, PCT)
            put(ws, r, 2, drop, PCT)
            for c, part in enumerate((g, g.iloc[:half], g.iloc[half:], rest), 3):
                put(ws, r, c, float(part["diff"].mean()) if len(part) else "n/a", PCT, color="0000FF")
            put(ws, r, 7, len(g), "0", color="0000FF")
            put(ws, r, 8, len(rest), "0", color="0000FF")
            r += 1
    r += 1

    # ---- 8. episodes ----
    title(r, f"8. Episodes that fell {min(levels):.0%} or more")
    head(ws, r + 1, ["Episode", "Peak date", "Trough date", "Recovery date", "Depth",
                     "Days peak to trough", "Days trough to recovery"])
    r += 2
    for k, (a, b, rec) in enumerate(eps):
        if depth[k] > -min(levels) + 1e-12:
            continue
        low = a + int(np.argmin(p[a:b]))
        values = [(k + 1, "0"), (dates[a].to_pydatetime(), "yyyy-mm-dd"),
                  (dates[low].to_pydatetime(), "yyyy-mm-dd"),
                  (dates[rec].to_pydatetime() if rec is not None else "open", "yyyy-mm-dd"),
                  (float(depth[k]), PCT), ((dates[low] - dates[a]).days, "#,##0"),
                  ((dates[rec] - dates[low]).days if rec is not None else "open", "#,##0")]
        for c, (v, fmt) in enumerate(values, 1):
            put(ws, r, c, v, fmt, color="0000FF")
        r += 1

    for c, w in enumerate([34, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18], 1):
        ws.column_dimensions[get_column_letter(c)].width = w
    for c in range(13, len(FURTHER_DROPS) + 3):    # extra columns used by the maps
        ws.column_dimensions[get_column_letter(c)].width = 18
    return True


def build_standalone(prices, name, source, out, levels=DRAWDOWN_LEVELS):
    """A workbook with only the After Drawdown tabs."""
    levels = sorted(set(levels))
    if not levels or not all(0 < v < 1 for v in levels):
        raise SystemExit("DRAWDOWN_LEVELS must be decimals between 0 and 1 (0.10 = 10%).")
    wb = Workbook()
    blank = wb.active
    if not add_after_drawdown(wb, prices.index, prices.values, levels):
        raise SystemExit("No workbook written.")
    wb.remove(blank)
    notes = wb.create_sheet("Notes")
    for r, (item, detail) in enumerate([
            ("Instrument", name), ("Data source", source), ("Run date", f"{dt.date.today():%Y-%m-%d}"),
            ("Prices", f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")], 1):
        notes.cell(r, 1, item).font = Font(name="Arial", bold=True)
        notes.cell(r, 2, detail).font = Font(name="Arial")
    notes.column_dimensions["A"].width = 18
    notes.column_dimensions["B"].width = 100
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
    a = ap.parse_args()
    label = a.ticker if not a.csv else (a.ticker if a.ticker != TICKER else "CSV data")
    series, src = load_prices(a.ticker, a.csv)
    safe = "".join(ch for ch in label if ch.isalnum() or ch in "-_") or "output"
    out = Path(a.out or f"after_drawdown_{safe}.xlsx")
    if out.parent == Path("."):          # bare file name -> results folder
        out = Path(__file__).resolve().parent / "results" / out
    out.parent.mkdir(parents=True, exist_ok=True)
    build_standalone(series, label, src, out)
