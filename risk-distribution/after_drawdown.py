"""
After Drawdown: the market is X% below its all-time high. Buy now, or wait?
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
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula

from prices import load_prices

# ---------------- SETTINGS (edit these) ----------------
TICKER = "BTC-USD"                        # used when run on its own
# drawdown levels X when run on its own (inside the full report: STOP_LEVELS in risk_distribution.py)
LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.6, 0.70, 0.80]
 # y: further fall from the signal close (also the rebound z)
FURTHER_DROPS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50] 
WAIT_MONTHS = [1, 3, 6, 12]               # T: longest wait; then buy anyway
RESULT_MONTHS = [12, 36, 60]              # H: results measured this long after the signal
HEAD_WAIT, HEAD_RESULT = 3, 12            # headline T and H (must be in the lists above)
CASH = 0.03                               # ASSUMED yearly cash yield while waiting
MIN_CASES = 10                            # fewer cases than this is flagged
CRASHES = 3                               # deepest episodes left out in the robustness check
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


def signals(p, eps, x):
    """First close x or more below the peak, once per episode: (episode number, row)."""
    out = []
    for k, (a, b, _) in enumerate(eps):
        hit = np.flatnonzero(p[a:b] / p[a] - 1 <= -x + 1e-12)
        if len(hit):
            out.append((k, a + int(hit[0])))
    return out


def row_on(dates, s, months):
    """Last row on/before dates[s] + months; None if the history does not reach that date."""
    target = dates[s] + pd.DateOffset(months=months)
    if target > dates[-1]:
        return None
    return int(dates.searchsorted(target, side="right")) - 1


def case(dates, p, peak, s, y, d, e):
    """One signal at row s: wait until row d at the latest, measure at row e."""
    def wealth(j):      # 1 unit of money: cash until row j, then invested until row e
        return (1 + CASH) ** ((dates[j] - dates[s]).days / 365.25) * p[e] / p[j]

    w = p[s + 1:d + 1]
    low = np.flatnonzero(w <= p[s] * (1 - y) + 1e-9)
    up = np.flatnonzero(w >= p[s] * (1 + y) - 1e-9)
    back = np.flatnonzero(w >= p[peak])
    jl = s + 1 + int(low[0]) if len(low) else None
    first = "Neither"
    if len(low) and (not len(up) or low[0] < up[0]):
        first = "Fall"
    elif len(up):
        first = "Rise"
    reb = np.flatnonzero(w >= np.minimum.accumulate(p[s:d + 1])[1:] * (1 + y) - 1e-9)
    now = wealth(s) - 1
    wait = wealth(jl if jl is not None else d) - 1
    rebound = wealth(s + 1 + int(reb[0]) if len(reb) else d) - 1
    return dict(filled=int(jl is not None), days=(dates[jl] - dates[s]).days if jl is not None else None,
                first=first, regained=int(len(back) > 0), now=now, wait=wait, split=(now + wait) / 2,
                rebound=rebound, diff=wait - now, dsplit=(wait - now) / 2, dreb=rebound - now)


def all_cases(dates, p, levels):
    eps = episodes(p)
    rows = []
    for x in levels:
        for k, s in signals(p, eps, x):
            for h in RESULT_MONTHS:
                e = row_on(dates, s, h)
                if e is None:
                    continue
                path = p[s:e + 1] / p[s] - 1
                for t in WAIT_MONTHS:
                    d = row_on(dates, s, t)
                    if t > h or d is None:
                        continue
                    for y in FURTHER_DROPS:
                        c = case(dates, p, eps[k][0], s, y, d, e)
                        c.update(X=x, H=h, T=t, y=y, episode=k, date=dates[s],
                                 mae=float(path.min()), mfe=float(path.max()))
                        rows.append(c)
    cols = ["X", "H", "T", "y", "episode", "date", "filled", "days", "first", "regained", "now",
            "wait", "split", "rebound", "diff", "dsplit", "dreb", "mae", "mfe"]
    return eps, pd.DataFrame(rows, columns=cols)


def add_after_drawdown(wb, dates, p, levels):
    for v, allowed in ((HEAD_WAIT, WAIT_MONTHS), (HEAD_RESULT, RESULT_MONTHS)):
        if v not in allowed:
            raise SystemExit("After Drawdown: headline settings must be in the T and H lists.")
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
    names = ["X", "H months", "T months", "y", "Episode", "Signal date", "Fell y in time",
             "Days to fall", "First: fall y / rise y", "Regained peak within T", "Buy now",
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
            "Signal = first daily close X or more below the all-time high, once per episode. "
            "Full price history (the MA filter is not applied here).",
            f"Wait for lower: buy at the first close y or more below the SIGNAL close; if none within T, "
            f"buy at the end of T. Cash earns {CASH:.0%} a year (assumed).",
            "Value of waiting = ending wealth if waiting minus if buying now, same end date "
            "(% of the money invested). Above 0 = waiting did better.",
            f"Few cases = weak evidence (flagged below {MIN_CASES}). Historical results, not forecasts. "
            "No costs or taxes."], 2):
        put(ws, r, 1, text)

    # ---- 1. today ----
    peak = int(np.flatnonzero(p == np.maximum.accumulate(p))[-1])
    now_dd = p[-1] / p[peak] - 1
    deepest = p[peak:].min() / p[peak] - 1
    reached = [x for x in levels if deepest <= -x + 1e-12]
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
    default_x = max(reached) if reached else (0.20 if 0.20 in levels else levels[0])
    choices = [("Drawdown X", default_x, levels, PCT), ("Result after H months", HEAD_RESULT, RESULT_MONTHS, "0"),
               ("Further drop y (sections 4-5)", 0.10 if 0.10 in FURTHER_DROPS else FURTHER_DROPS[0], FURTHER_DROPS, PCT),
               ("Longest wait T months (section 5)", HEAD_WAIT, WAIT_MONTHS, "0")]
    for r, (a, v, options, fmt) in enumerate(choices, 15):
        put(ws, r, 1, a)
        cell = put(ws, r, 2, v, fmt, bold=True)
        cell.fill = PatternFill("solid", fgColor="FFF2CC")
        dv = DataValidation(type="list", formula1='"' + ",".join(f"{o:g}" for o in options) + '"')
        ws.add_data_validation(dv)
        dv.add(cell)

    def crit(t, y):
        return f'{col("X")},$B$15,{col("H months")},$B$16,{col("T months")},{t},{col("y")},{y}'

    def count(t, y, extra=""):
        return f"COUNTIFS({crit(t, y)}{extra})"

    def grid(r, text, formula, fmt):
        title(r, text)
        head(ws, r + 1, ["Further drop y \\ wait T"] + [f"{t}M" for t in WAIT_MONTHS])
        for i, y in enumerate(FURTHER_DROPS):
            rr = r + 2 + i
            put(ws, rr, 1, y, PCT, bold=True)
            for j, t in enumerate(WAIT_MONTHS):
                put(ws, rr, 2 + j, f'=IFERROR({formula(t, f"$A{rr}")},"n/a")', fmt)
        return r + len(FURTHER_DROPS) + 3

    r = grid(20, "3a. Value of waiting for a lower price (average)",
             lambda t, y: f'AVERAGEIFS({col("Wait - now")},{crit(t, y)})', PCT)
    r = grid(r, "3b. Cases behind each cell", lambda t, y: count(t, y), "0")
    r = grid(r, "3c. Share of cases where waiting beat buying now",
             lambda t, y: f'{count(t, y, "," + col("Wait - now") + chr(44) + chr(34) + ">0" + chr(34))}/{count(t, y)}', PCT)
    r = grid(r, "4a. Chance of falling another y within T",
             lambda t, y: f'AVERAGEIFS({col("Fell y in time")},{crit(t, y)})', PCT)
    for label, key in (("4b. Chance of falling y BEFORE rising y", "Fall"),
                       ("4c. Chance of rising y BEFORE falling y", "Rise"),
                       ("4d. Chance of neither within T", "Neither")):
        r = grid(r, label, lambda t, y, k=key:
                 f'{count(t, y, "," + col("First: fall y / rise y") + ",\"" + k + "\"")}/{count(t, y)}', PCT)
    r = grid(r, "4e. Average days to the lower price (cases that got there)",
             lambda t, y: f'AVERAGEIFS({col("Days to fall")},{crit(t, y)},{col("Fell y in time")},1)', "0")
    r = grid(r, "4f. When the lower price never came: average value of waiting (the cost of missing)",
             lambda t, y: f'AVERAGEIFS({col("Wait - now")},{crit(t, y)},{col("Fell y in time")},0)', PCT)
    r = grid(r, "4g. Chance of regaining the old high within T",
             lambda t, y: f'AVERAGEIFS({col("Regained peak within T")},{crit(t, y)})', PCT)

    # ---- 5. rules for the chosen X, H, y, T ----
    title(r, "5. Entry rules compared (chosen X, H, y and T). Return on the money after H months")
    head(ws, r + 1, ["Rule", "Cases", "Mean", "Median", "% positive", "5th percentile", "Worst",
                     "Mean minus buy now"])
    mask = "*".join(f"({col(n)}={v})" for n, v in
                    (("X", "$B$15"), ("H months", "$B$16"), ("y", "$B$17"), ("T months", "$B$18")))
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
    put(ws, base + 4, 1, "Rebound = buy at the first close y above the lowest close since the signal; "
        "else buy at the end of T.")
    r = base + 6

    # ---- 6. headline for every level ----
    hd = df[(df["T"] == HEAD_WAIT) & (df["H"] == HEAD_RESULT)]
    title(r, f"6. Every level: wait up to {HEAD_WAIT}M, result after {HEAD_RESULT}M", 11)
    head(ws, r + 1, ["Drawdown X", "Cases", "Evidence", "Buy now: mean", "Buy now: median",
                     "Buy now: % positive", "Buy now: median MAE", "Buy now: median MFE"]
         + [f"Value of waiting for {y:.0%} more" for y in FURTHER_DROPS])
    r += 2
    for x in levels:
        g = hd[hd["X"] == x]
        one = g[g["y"] == FURTHER_DROPS[0]]
        n = len(one)
        put(ws, r, 1, x, PCT, bold=True)
        put(ws, r, 2, n, "0", color="0000FF")
        put(ws, r, 3, "none" if n == 0 else "FEW CASES" if n < MIN_CASES else "ok",
            color="C00000" if n < MIN_CASES else "000000")
        if n:
            vals = [one["now"].mean(), one["now"].median(), (one["now"] > 0).mean(),
                    one["mae"].median(), one["mfe"].median()]
            vals += [g[g["y"] == y]["diff"].mean() for y in FURTHER_DROPS]
            for c, v in enumerate(vals, 4):
                put(ws, r, c, float(v), PCT, color="0000FF")
        r += 1
    every = [row_on(dates, s, HEAD_RESULT) for s in range(len(p))]
    allr = np.array([p[e] / p[s] - 1 for s, e in enumerate(every) if e is not None])
    put(ws, r, 1, "Any day (baseline)")
    for c, v in ((4, allr.mean()), (5, np.median(allr)), (6, (allr > 0).mean())):
        put(ws, r, c, float(v), PCT, color="0000FF")
    r += 2

    # ---- 7. robustness ----
    depth = {k: p[a:b].min() / p[a] - 1 for k, (a, b, _) in enumerate(eps)}
    big = sorted(depth, key=depth.get)[:CRASHES]
    title(r, f"7. Does it hold up? Average value of waiting ({HEAD_WAIT}M wait, {HEAD_RESULT}M result)")
    head(ws, r + 1, ["Drawdown X", "Further drop y", "All cases", "Earlier half", "Later half",
                     f"Without {CRASHES} deepest crashes", "Cases", "Cases without crashes"])
    r += 2
    for x in levels:
        for y in FURTHER_DROPS:
            g = hd[(hd["X"] == x) & (hd["y"] == y)].sort_values("date")
            if g.empty:
                continue
            half = len(g) // 2
            rest = g[~g["episode"].isin(big)]
            put(ws, r, 1, x, PCT)
            put(ws, r, 2, y, PCT)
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
    return True


def build_standalone(prices, name, source, out, levels=LEVELS):
    """A workbook with only the After Drawdown tabs."""
    levels = sorted(set(levels))
    if not levels or not all(0 < v < 1 for v in levels):
        raise SystemExit("LEVELS must be decimals between 0 and 1 (0.10 = 10%).")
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
