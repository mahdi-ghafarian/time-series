"""
After Drawdown: the market is some % below its all-time high. Buy now, or wait?
Keep prices.py in the same folder.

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
TICKER = "BTC-USD"                        
# fall from the all-time high that triggers a signal
 # 5% to 95% in 5% steps
DRAWDOWN_LEVELS = (np.arange(5, 100, 5) / 100).tolist()  
# further fall from the signal close (also the rebound size)
# 5% to 75% in 5% steps
FURTHER_DROPS = (np.arange(5, 80, 5) / 100).tolist()   
# longest wait, in months; then buy anyway 
WAIT_MONTHS = [1, 3, 6, 12] 
# results measured this many months after the signal              
RESULT_MONTHS = [12, 24, 36, 60]
# wait and result period selected when the workbook opens (must be in the lists above)
HEADLINE_WAIT_MONTHS, HEADLINE_RESULT_MONTHS = 3, 12
# ASSUMED yearly cash yield while waiting (e.g. 3% = 0.03)            
CASH_RATE = 0.0
# fewer cases than this is flagged                             
MIN_CASES = 10
# Map tab: rows with fewer cases than this get no colour
MIN_COLOR_CASES = 5
# Decision tab: only further drops up to this size are scored
DECISION_MAX_DROP = 0.20
# Decision tab: share of settings that must agree for a verdict
DECISION_AGREE = 0.75
# deepest episodes left out in the robustness check                            
CRASHES_EXCLUDED = 3                               
# -------------------------------------------------------

PCT = '0.0%;-0.0%;0.0%'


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


def stats_table(eps, df):
    """One row of summary numbers for every drawdown level, result period, wait and further drop."""
    depth = {k: v for k, v in eps}
    big = sorted(depth, key=depth.get)[:CRASHES_EXCLUDED]
    rows = []
    for (level, horizon, wait, drop), g in df.groupby(
            ["drawdown_level", "result_months", "wait_months", "further_drop"]):
        g = g.sort_values("date")
        half, rest = len(g) // 2, g[~g["episode"].isin(big)]
        rec = {"key": key_of(level, horizon, wait, drop), "level": level, "result": horizon,
               "wait": wait, "drop": drop, "cases": len(g),
               "diff_mean": g["diff"].mean(), "diff_median": g["diff"].median(),
               "win": (g["diff"] > 0).mean(), "arrived_n": int(g["filled"].sum()),
               "arrived": g["filled"].mean(), "fall_first": (g["first"] == "Fall").mean(),
               "rise_first": (g["first"] == "Rise").mean(), "neither": (g["first"] == "Neither").mean(),
               "days": pd.to_numeric(g.loc[g["filled"] == 1, "days"]).mean(),
               "missed": g.loc[g["filled"] == 0, "diff"].mean(), "regained": g["regained"].mean(),
               "mae": g["mae"].median(), "mfe": g["mfe"].median(),
               "earlier": g["diff"].iloc[:half].mean(), "later": g["diff"].iloc[half:].mean(),
               "no_crash": rest["diff"].mean(), "no_crash_cases": len(rest)}
        for rule in ("now", "wait", "split", "rebound"):
            v = g[rule if rule != "wait" else "wait"].to_numpy(float)
            rec.update({f"{rule}_mean": v.mean(), f"{rule}_median": np.median(v),
                        f"{rule}_positive": (v > 0).mean(), f"{rule}_p5": np.percentile(v, 5),
                        f"{rule}_worst": v.min()})
        rows.append(rec)
    return pd.DataFrame(rows)


def key_of(level, horizon, wait, drop):
    return f"{round(level * 10000)}|{int(horizon)}|{int(wait)}|{round(drop * 10000)}"


def drawdown_metrics(dates, p, eps, level):
    """Facts about the falls that reached one level. Outcomes use recovered episodes only."""
    hits = signals(p, eps, level)
    done = []
    for k, s in hits:
        a, b, rec = eps[k]
        if rec is None:
            continue
        low = a + int(np.argmin(p[a:b]))
        done.append(((p[low] / p[a] - 1), (p[low] / p[s] - 1), (dates[low] - dates[s]).days,
                     (dates[rec] - dates[s]).days))
    years = (dates[-1] - dates[0]).days / 365.25
    out = {"episodes": len(hits), "recovered": len(done), "open": len(hits) - len(done),
           "every_years": years / len(hits) if hits else None}
    if done:
        depth, further, to_low, to_rec = (np.array(v, float) for v in zip(*done))
        out.update(depth_median=np.median(depth), depth_worst=depth.min(),
                   further_median=np.median(further), further_worst=further.min(),
                   low_median=np.median(to_low), low_longest=to_low.max(),
                   rec_median=np.median(to_rec), rec_longest=to_rec.max())
    return out


def delay_table(dates, p, eps, levels):
    """Buy a fixed number of months after the signal, whatever the price, versus buying at the signal."""
    rows = []
    for level in levels:
        for k, s in signals(p, eps, level):
            for horizon in RESULT_MONTHS:
                end_row = row_on(dates, s, horizon)
                if end_row is None:
                    continue
                for delay in WAIT_MONTHS:
                    j = row_on(dates, s, delay)
                    if delay > horizon or j is None:
                        continue
                    grow = lambda row: (1 + CASH_RATE) ** ((dates[row] - dates[s]).days / 365.25) * p[end_row] / p[row]
                    rows.append((level, horizon, delay, grow(j) - grow(s), grow(s) - 1))
    df = pd.DataFrame(rows, columns=["level", "result", "delay", "diff", "now"])
    out = []
    for (level, horizon, delay), g in df.groupby(["level", "result", "delay"]):
        out.append({"key": f"{round(level * 10000)}|{int(horizon)}|{int(delay)}", "level": level,
                    "result": horizon, "delay": delay, "cases": len(g), "diff_mean": g["diff"].mean(),
                    "diff_median": g["diff"].median(), "win": (g["diff"] > 0).mean(),
                    "worst": g["diff"].min(), "now_mean": g["now"].mean()})
    return pd.DataFrame(out)


def add_after_drawdown(wb, dates, p, levels, info=()):
    for v, allowed in ((HEADLINE_WAIT_MONTHS, WAIT_MONTHS), (HEADLINE_RESULT_MONTHS, RESULT_MONTHS)):
        if v not in allowed:
            raise SystemExit("After Drawdown: default wait and result period must be in WAIT_MONTHS and RESULT_MONTHS.")
    eps, df = all_cases(dates, p, levels)
    if df.empty:
        print("After Drawdown: skipped, no completed cases.")
        return False
    depth = {k: p[a:b].min() / p[a] - 1 for k, (a, b, _) in enumerate(eps)}
    stats = stats_table(list(depth.items()), df)

    summary, map_ws, path, lev, robust, epi, guide, data, st = [
        wb.create_sheet(n) for n in ("Summary", "Map", "Path", "Levels", "Robustness",
                                     "Episodes", "Guide", "Data", "Stats")]

    def put(sh, r, c, v, fmt=None, bold=False, color="000000", italic=False, size=10):
        cell = sh.cell(r, c, v)
        cell.font = Font(name="Arial", bold=bold, color=color, italic=italic, size=size)
        if fmt:
            cell.number_format = fmt
            if isinstance(v, str) and v.startswith("="):
                cell.alignment = Alignment(horizontal="right")   # keeps "n/a" in line with numbers
        return cell

    def head(sh, r, values, fmt=None):
        for c, v in enumerate(values, 1):
            cell = put(sh, r, c, v, fmt if not isinstance(v, str) else None, bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F3864")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def band(sh, r, text, n):
        put(sh, r, 1, text, bold=True)
        for c in range(1, n + 1):
            sh.cell(r, c).fill = PatternFill("solid", fgColor="D9E1F2")

    def widths(sh, first, rest, n):
        sh.column_dimensions["A"].width = first
        for c in range(2, n + 1):
            sh.column_dimensions[get_column_letter(c)].width = rest

    def selector(sh, ref, value, options, fmt):
        cell = put(sh, int(ref[1:]), ord(ref[0]) - 64, value, fmt, bold=True)
        cell.fill = PatternFill("solid", fgColor="FFF2CC")
        text = ",".join(o if isinstance(o, str) else f"{o:g}" for o in options)
        dv = DataValidation(type="list", formula1=f'"{text}"')
        sh.add_data_validation(dv)
        dv.add(cell)

    # ---- Stats (lookup source for the result tabs) ----
    cols = list(stats.columns)
    head(st, 1, cols)
    for r, row in enumerate(stats.itertuples(index=False), 2):
        for c, v in enumerate(row, 1):
            if isinstance(v, str):
                put(st, r, c, v)
            elif not pd.isna(v):
                put(st, r, c, float(v), color="0000FF")
    n_stats = len(stats) + 1
    st.freeze_panes = "B2"
    widths(st, 22, 14, len(cols))

    LEVEL, DROP, WAIT, RESULT = (f"Summary!$B${r}" for r in (12, 13, 14, 15))

    def look(field, level=LEVEL, result=RESULT, wait=WAIT, drop=DROP):
        """Formula text (no '=') returning a Stats value, or "n/a"."""
        letter = get_column_letter(cols.index(field) + 1)
        key = f'ROUND({level}*10000,0)&"|"&{result}&"|"&{wait}&"|"&ROUND({drop}*10000,0)'
        found = f"INDEX(Stats!${letter}$2:${letter}${n_stats},MATCH({key},Stats!$A$2:$A${n_stats},0))"
        return f'IFERROR(IF(ISBLANK({found}),"n/a",{found}),"n/a")'

    def cases(**kw):
        return f'IFERROR(N({look("cases", **kw)}),0)'

    banner = {
        "level": f'"Drawdown level "&TEXT({LEVEL},"0%")',
        "drop": f'"Further drop "&TEXT({DROP},"0%")',
        "wait": f'"Wait "&{WAIT}&"M"',
        "result": f'"Result after "&{RESULT}&"M"'}

    def selection(sh, *parts):
        put(sh, 2, 1, "=" + '&"   |   "&'.join(banner[k] for k in parts), bold=True, color="1F3864")
        put(sh, 3, 1, "Change these on the Summary tab.", italic=True, color="808080")

    # ---- Summary ----
    peak = int(np.flatnonzero(p == np.maximum.accumulate(p))[-1])
    now_dd = p[-1] / p[peak] - 1
    deepest = p[peak:].min() / p[peak] - 1
    reached = [x for x in levels if deepest <= -x + 1e-12]
    default_level = max(reached) if reached else (0.20 if 0.20 in levels else levels[0])
    put(summary, 1, 1, "After Drawdown: buy now, or wait?", bold=True, size=14)
    put(summary, 2, 1, "Historical results, not forecasts. Definitions are on the Guide tab.", italic=True)
    band(summary, 4, "TODAY (as of the last price date)", 7)
    for r, (a, v, fmt) in enumerate([
            ("Last price date", dates[-1].to_pydatetime(), "yyyy-mm-dd"),
            ("All-time high date", dates[peak].to_pydatetime(), "yyyy-mm-dd"),
            ("Drawdown now", float(now_dd), PCT),
            ("Deepest in this episode", float(deepest), PCT),
            ("Deepest level already signalled", max(reached) if reached else "none", PCT)], 5):
        put(summary, r, 1, a)
        put(summary, r, 2, v, fmt, color="0000FF")
    band(summary, 11, "SELECT (yellow cells; every tab follows these)", 7)
    for r, (label, value, options, fmt) in enumerate([
            ("Drawdown level", default_level, levels, PCT),
            ("Further drop", 0.10 if 0.10 in FURTHER_DROPS else FURTHER_DROPS[0], FURTHER_DROPS, PCT),
            ("Longest wait (months)", HEADLINE_WAIT_MONTHS, WAIT_MONTHS, "0"),
            ("Result after (months)", HEADLINE_RESULT_MONTHS, RESULT_MONTHS, "0")], 12):
        put(summary, r, 1, label)
        selector(summary, f"B{r}", value, options, fmt)
    band(summary, 17, "EVIDENCE", 7)
    put(summary, 18, 1, "Past cases")
    put(summary, 18, 2, "=" + cases(), "0", bold=True)
    put(summary, 19, 1, f'=IF({WAIT}>{RESULT},"The wait is longer than the result period.",'
        f'IF(B18=0,"No completed cases for this selection.",IF(B18<{MIN_CASES},"FEW CASES: weak evidence.",'
        f'"At least {MIN_CASES} cases.")))', bold=True, color="C00000")
    band(summary, 21, "COMPARE: return on the money after the result period", 7)
    head(summary, 22, ["Rule", "Mean", "Median", "% positive", "5th percentile", "Worst", "Mean minus buy now"])
    for r, (label, rule) in enumerate([("Buy now", "now"), ("Wait for lower", "wait"),
                                       ("Half and half", "split"), ("Wait for rebound", "rebound")], 23):
        put(summary, r, 1, label)
        for c, stat in enumerate(("mean", "median", "positive", "p5", "worst"), 2):
            put(summary, r, c, "=" + look(f"{rule}_{stat}"), PCT)
        put(summary, r, 7, f'=IFERROR(B{r}-B$23,"n/a")', PCT)
    band(summary, 28, "WHILE WAITING FOR THE LOWER PRICE", 7)
    for r, (label, field, fmt) in enumerate([
            ("Share of cases where the drop arrived", "arrived", PCT),
            ("Average days until it arrived", "days", "0"),
            ("Value of waiting when it did not arrive", "missed", PCT),
            ("Value of waiting, all cases (average)", "diff_mean", PCT),
            ("Share of cases where waiting won", "win", PCT)], 29):
        put(summary, r, 1, label)
        put(summary, r, 2, "=" + look(field), fmt)
    widths(summary, 40, 18, 7)

    # ---- Drawdowns (history of the falls themselves; does not follow the selectors) ----
    dd = wb.create_sheet("Drawdowns", wb.sheetnames.index("Summary") + 1)
    put(dd, 1, 1, "Drawdowns: how far the market fell, and how long it took", bold=True, size=14)
    put(dd, 2, 1, f"All levels, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}. The Summary selections do not "
        "change this tab.", italic=True)
    band(dd, 4, "CURRENT DRAWDOWN compared with past, recovered falls", 14)
    items = [("Drawdown now", float(now_dd), PCT), ("Deepest so far", float(deepest), PCT),
             ("Days since the all-time high", (dates[-1] - dates[peak]).days if now_dd < 0 else 0, "#,##0")]
    if deepest < 0:
        similar = [(depth[k], (dates[rec] - dates[a]).days) for k, (a, b, rec) in enumerate(eps)
                   if rec is not None and depth[k] <= deepest + 1e-12]
        items.append(("Past falls at least this deep", len(similar), "0"))
        if similar:
            d, days = (np.array(v, float) for v in zip(*similar))
            items += [("Their median final depth", float(np.median(d)), PCT),
                      ("Their worst final depth", float(d.min()), PCT),
                      ("Their median days, high to recovery", float(np.median(days)), "#,##0"),
                      ("Their longest, high to recovery (days)", float(days.max()), "#,##0")]
    else:
        items.append(("Status", "at the all-time high", None))
    for r, (label, v, fmt) in enumerate(items, 5):
        put(dd, r, 1, label)
        put(dd, r, 2, v, fmt, color="0000FF").alignment = Alignment(horizontal="right")

    top = 15
    metrics = [("Episodes", "episodes", "0"), ("Recovered", "recovered", "0"), ("Still open", "open", "0"),
               ("About once every (years)", "every_years", "0.0"),
               ("Final depth: median", "depth_median", PCT), ("Final depth: worst", "depth_worst", PCT),
               ("Further fall after signal: median", "further_median", PCT),
               ("Further fall after signal: worst", "further_worst", PCT),
               ("Days signal to bottom: median", "low_median", "#,##0"),
               ("Days signal to bottom: longest", "low_longest", "#,##0"),
               ("Days signal to recovery: median", "rec_median", "#,##0"),
               ("Days signal to recovery: longest", "rec_longest", "#,##0")]
    band(dd, top, "BY DRAWDOWN LEVEL (depth, further fall and days use recovered episodes only)", 14)
    head(dd, top + 1, ["Drawdown level", "Evidence"] + [m[0] for m in metrics])
    dd.row_dimensions[top + 1].height = 42
    found = {level: drawdown_metrics(dates, p, eps, level) for level in levels}
    for r, level in enumerate(levels, top + 2):
        m = found[level]
        put(dd, r, 1, level, PCT, bold=True)
        weak = m["recovered"] < MIN_CASES
        put(dd, r, 2, "none" if not m["recovered"] else "FEW CASES" if weak else "ok",
            color="C00000" if weak else "000000")
        for c, (_, key, fmt) in enumerate(metrics, 3):
            v = m.get(key)
            put(dd, r, c, "n/a" if v is None else float(v), fmt,
                color="808080" if weak and c > 6 else "000000", italic=weak and c > 6
                ).alignment = Alignment(horizontal="right")

    grid_top = top + len(levels) + 4
    width = max(len(levels) + 2, 14)
    band(dd, grid_top, "HAVING REACHED A LEVEL, HOW OFTEN DID THE FALL REACH A DEEPER ONE? (recovered episodes)",
         width)
    head(dd, grid_top + 1, ["Reached \\ went on to", "Cases"] + list(levels), PCT)
    for r, level in enumerate(levels, grid_top + 2):
        base = [depth[k] for k, _ in signals(p, eps, level) if eps[k][2] is not None]
        put(dd, r, 1, level, PCT, bold=True)
        put(dd, r, 2, len(base), "0")
        for c, deeper in enumerate(levels, 3):
            if deeper <= level:
                continue
            v = float(np.mean([x <= -deeper + 1e-12 for x in base])) if base else "n/a"
            weak = len(base) < MIN_COLOR_CASES
            cell = put(dd, r, c, v, PCT, color="808080" if weak else "000000", italic=weak)
            cell.alignment = Alignment(horizontal="right")
            if base and not weak and v >= 0.33:
                shade = "5B9BD5" if v >= 0.66 else "BDD7EE"
                cell.fill = PatternFill("solid", fgColor=shade)
    reached_now = [x for x in levels if deepest <= -x + 1e-12]
    if reached_now:
        i = levels.index(max(reached_now))
        for r in (top + 2 + i, grid_top + 2 + i):
            dd.cell(r, 1).fill = PatternFill("solid", fgColor="FFD966")
    end = grid_top + len(levels) + 3
    for r, text in enumerate([
            "Signal = first close at the level, once per episode. An episode still open is counted in Episodes "
            "and frequency, but left out of outcomes.",
            f"Further fall = lowest close in the episode compared with the signal close. Fewer than {MIN_CASES} "
            "recovered episodes is flagged.",
            "Gold label = deepest level already reached in the current drawdown. Past results are not forecasts."], end):
        put(dd, r, 1, text, italic=True)
    dd.freeze_panes = "B4"
    widths(dd, 40, 14, width)

    # ---- Map ----
    views = ["Average value", "Median value", "Share waiting won", "Share drop arrived"]
    n = len(FURTHER_DROPS) + 2
    last = get_column_letter(n)
    put(map_ws, 1, 1, "Map: drawdown level by further drop", bold=True, size=14)
    selection(map_ws, "wait", "result")
    put(map_ws, 4, 1, "Show", bold=True)
    selector(map_ws, "B4", views[0], views, None)
    map_ws.merge_cells("B4:C4")
    head(map_ws, 6, ["Drawdown level \\ further drop", "Cases"] + list(FURTHER_DROPS), PCT)
    first, end = 7, 6 + len(levels)
    helper = end + 12          # hidden block: how many cases saw the drop arrive
    fields = ("diff_mean", "diff_median", "win", "arrived")
    for i, level in enumerate(levels):
        r = first + i
        put(map_ws, r, 1, level, PCT, bold=True)
        put(map_ws, r, 2, "=" + cases(level=f"$A{r}", drop=repr(float(FURTHER_DROPS[0]))), "0")
        for j, drop in enumerate(FURTHER_DROPS):
            c = 3 + j
            kw = dict(level=f"$A{r}", drop=f"{get_column_letter(c)}$6")
            f = look(fields[3], **kw)
            for view, field in reversed(list(zip(views[:3], fields[:3]))):
                f = f'IF($B$4="{view}",{look(field, **kw)},{f})'
            put(map_ws, r, c, "=" + f, PCT)
            put(map_ws, helper + i, c, "=" + look("arrived_n", **kw), "0")
        map_ws.row_dimensions[helper + i].hidden = True
    area = f"C{first}:{last}{end}"
    c0 = f"C{first}"

    def rule(ref, formula, fill=None, **font):
        kw = dict(formula=[formula], stopIfTrue=True)
        if fill:
            kw["fill"] = PatternFill("solid", start_color=fill, end_color=fill)
        if font:
            kw["font"] = Font(**font)
        map_ws.conditional_formatting.add(ref, FormulaRule(**kw))

    rule(area, f'AND($B{first}>0,N(C{helper})=0)', "D9D9D9", color="7F7F7F")
    rule(area, f"$B{first}<{MIN_COLOR_CASES}", color="808080", italic=True)
    value = f'ISNUMBER({c0}),LEFT($B$4,5)<>"Share"'
    won = f'ISNUMBER({c0}),$B$4="Share waiting won"'
    came = f'ISNUMBER({c0}),$B$4="Share drop arrived"'
    for cond, fill in ((f"{value},{c0}>=0.15", "63BE7B"), (f"{value},{c0}>0", "C6EFCE"),
                       (f"{value},{c0}<=-0.15", "F8696B"), (f"{value},{c0}<0", "FFC7CE"),
                       (f"{won},{c0}>=0.65", "63BE7B"), (f"{won},{c0}>0.5", "C6EFCE"),
                       (f"{won},{c0}<=0.35", "F8696B"), (f"{won},{c0}<0.5", "FFC7CE"),
                       (f"{came},{c0}>=0.66", "5B9BD5"), (f"{came},{c0}>=0.33", "BDD7EE")):
        rule(area, f"AND({cond})", fill)
    # mark the deepest level already signalled in the current drawdown
    if reached:
        r = first + levels.index(max(reached))
        for c in (1, 2):
            map_ws.cell(r, c).fill = PatternFill("solid", fgColor="FFD966")
    for k, text in enumerate([
            "Value views: green = waiting did better, red = buying now did better (darker beyond 15%).",
            "Share waiting won: green above 50%, red below. Share drop arrived: darker blue = more often.",
            f"Grey cell = the drop never arrived within the wait. Plain grey italic = fewer than {MIN_COLOR_CASES} cases.",
            "Gold row label = deepest level already signalled in the current drawdown."], end + 2):
        put(map_ws, k, 1, text, italic=True)
    map_ws.freeze_panes = "C7"
    widths(map_ws, 30, 10, n)

    # ---- Delay (buy a fixed time after the signal, whatever the price) ----
    dly = wb.create_sheet("Delay", wb.sheetnames.index("Map") + 1)
    dstats = wb.create_sheet("DelayStats")
    dtab = delay_table(dates, p, eps, levels)
    dcols = list(dtab.columns)
    head(dstats, 1, dcols)
    for r, row in enumerate(dtab.itertuples(index=False), 2):
        for c, v in enumerate(row, 1):
            put(dstats, r, c, v if isinstance(v, str) else float(v), color="0000FF")
    nd = len(dtab) + 1
    widths(dstats, 16, 14, len(dcols))

    def dlook(field, level, delay):
        letter = get_column_letter(dcols.index(field) + 1)
        key = f'ROUND({level}*10000,0)&"|"&{RESULT}&"|"&{delay}'
        found = f"INDEX(DelayStats!${letter}$2:${letter}${nd},MATCH({key},DelayStats!$A$2:$A${nd},0))"
        return f'IFERROR(IF(ISBLANK({found}),"n/a",{found}),"n/a")'

    dviews = [("Average value", "diff_mean"), ("Median value", "diff_median"),
              ("Share delaying won", "win"), ("Worst case", "worst")]
    put(dly, 1, 1, "Delay: buy a fixed time after the signal, whatever the price", bold=True, size=14)
    selection(dly, "result")
    put(dly, 4, 1, "Show", bold=True)
    selector(dly, "B4", dviews[0][0], [v[0] for v in dviews], None)
    dly.merge_cells("B4:C4")
    head(dly, 6, ["Drawdown level \\ delay", "Cases", "Buy now: mean"] + [f"{d}M" for d in WAIT_MONTHS])
    dfirst, dend = 7, 6 + len(levels)
    for i, level in enumerate(levels):
        r = dfirst + i
        put(dly, r, 1, level, PCT, bold=True)
        put(dly, r, 2, f"=IFERROR(N({dlook('cases', f'$A{r}', WAIT_MONTHS[0])}),0)", "0")
        put(dly, r, 3, "=" + dlook("now_mean", f"$A{r}", WAIT_MONTHS[0]), PCT).alignment = Alignment(horizontal="right")
        for j, delay in enumerate(WAIT_MONTHS):
            f = dlook(dviews[-1][1], f"$A{r}", delay)
            for label, field in reversed(dviews[:-1]):
                f = f'IF($B$4="{label}",{dlook(field, f"$A{r}", delay)},{f})'
            put(dly, r, 4 + j, "=" + f, PCT).alignment = Alignment(horizontal="right")
    darea = f"D{dfirst}:{get_column_letter(3 + len(WAIT_MONTHS))}{dend}"
    d0 = f"D{dfirst}"

    def drule(formula, fill=None, **font):
        kw = dict(formula=[formula], stopIfTrue=True)
        if fill:
            kw["fill"] = PatternFill("solid", start_color=fill, end_color=fill)
        if font:
            kw["font"] = Font(**font)
        dly.conditional_formatting.add(darea, FormulaRule(**kw))

    drule(f"$B{dfirst}<{MIN_COLOR_CASES}", color="808080", italic=True)
    val = f'ISNUMBER({d0}),OR($B$4="Average value",$B$4="Median value")'
    shr = f'ISNUMBER({d0}),$B$4="Share delaying won"'
    for cond, fill in ((f"{val},{d0}>=0.15", "63BE7B"), (f"{val},{d0}>0", "C6EFCE"),
                       (f"{val},{d0}<=-0.15", "F8696B"), (f"{val},{d0}<0", "FFC7CE"),
                       (f"{shr},{d0}>=0.65", "63BE7B"), (f"{shr},{d0}>0.5", "C6EFCE"),
                       (f"{shr},{d0}<=0.35", "F8696B"), (f"{shr},{d0}<0.5", "FFC7CE")):
        drule(f"AND({cond})", fill)
    if reached:
        r = dfirst + levels.index(max(reached))
        for c in (1, 2):
            dly.cell(r, c).fill = PatternFill("solid", fgColor="FFD966")
    for k, text in enumerate([
            "Value of delaying = return if you buy after the delay minus return if you buy at the signal, "
            "same end date. Green = delaying did better, red = buying at the signal did better.",
            "Share delaying won: green above 50%, red below. Worst case = the lowest value of delaying in any case. "
            "No colour on Worst case.",
            f"Grey italic = fewer than {MIN_COLOR_CASES} cases. n/a = no cases, or the delay is longer than the result period.",
            "Buy now: mean = average return from buying at the signal. Gold label = deepest level already signalled."],
            dend + 2):
        put(dly, k, 1, text, italic=True)
    dly.freeze_panes = "D7"
    widths(dly, 30, 12, 3 + len(WAIT_MONTHS))

    # ---- Decision (plain statistical summary of the selected case) ----
    dec = wb.create_sheet("Decision", wb.sheetnames.index("Summary") + 1)
    d_drops = [d for d in FURTHER_DROPS if d <= DECISION_MAX_DROP + 1e-9]
    nw = len(WAIT_MONTHS)
    put(dec, 1, 1, "Decision: wait for a further drop, or buy now?", bold=True, size=14)
    selection(dec, "level", "result")
    band(dec, 5, "WHAT THE HISTORY SAYS", 8)
    s_top = 18                       # first row of the setting-by-setting block
    g1 = s_top + 2                   # first status row
    g2 = g1 + len(d_drops) + 4       # first row of the average-value grid
    status = f"$B${g1}:${get_column_letter(1 + nw)}${g1 + len(d_drops) - 1}"
    for r, (label, f, fmt) in enumerate([
            ("Past cases at this drawdown level", "=" + cases(wait=WAIT_MONTHS[0], drop=repr(float(d_drops[0]))), "0"),
            ("Settings tested (further drop and wait)", f'=COUNTIF({status},"?*")-COUNTIF({status},"n/a")', "0"),
            ("Waiting did better", f'=COUNTIF({status},"waiting")', "0"),
            ("Buying now did better", f'=COUNTIF({status},"buy now")', "0"),
            ("Mixed", f'=COUNTIF({status},"mixed")', "0"),
            ("Too few cases to score", f'=COUNTIF({status},"few cases")', "0")], 10):
        put(dec, r, 1, label)
        put(dec, r, 2, f, fmt)
    used = "(B12+B13+B14)"
    verdict = (f'=IF(B11=0,"The wait is longer than the result period. Change it on Summary.",'
               f'IF({used}=0,"Not enough history at this drawdown level: "&B10&" past cases, "&{MIN_CASES}&" needed. No conclusion.",'
               f'IF(B12/{used}>={DECISION_AGREE},"Waiting did better in most settings ("&B12&" of "&{used}&").",'
               f'IF(B13/{used}>={DECISION_AGREE},"Buying now did better in most settings ("&B13&" of "&{used}&").",'
               f'"No clear edge: the results are mixed across settings ("&B12&" favour waiting, "&B13&" favour buying now, "&B14&" mixed)."))))')
    put(dec, 6, 1, verdict, bold=True, size=12, color="1F3864").alignment = Alignment(wrap_text=True, vertical="top")
    dec.merge_cells("A6:H6")
    dec.row_dimensions[6].height = 36
    put(dec, 7, 1, f"A setting counts for waiting when its average, its median and its share of wins (above 50%) all "
        f"favour waiting, with at least {MIN_CASES} cases. A verdict needs {DECISION_AGREE:.0%} of the scored settings "
        "to agree. A statistical summary of the past, not a forecast or advice.", italic=True).alignment = Alignment(
        wrap_text=True, vertical="top")
    dec.merge_cells("A7:H7")
    dec.row_dimensions[7].height = 40
    put(dec, 16, 1, "Change the drawdown level and result period on the Summary tab.", italic=True, color="808080")

    band(dec, s_top, f"SETTING BY SETTING: further drops up to {DECISION_MAX_DROP:.0%}, by longest wait", 8)
    head(dec, s_top + 1, ["Further drop \\ longest wait"] + list(WAIT_MONTHS), '0"M"')
    for i, drop in enumerate(d_drops):
        r = g1 + i
        put(dec, r, 1, drop, PCT, bold=True)
        for j, wait in enumerate(WAIT_MONTHS):
            kw = dict(drop=f"$A{r}", wait=f"{get_column_letter(2 + j)}${s_top + 1}")
            f = (f'=IF({kw["wait"]}>{RESULT},"n/a",IF(N({look("cases", **kw)})<{MIN_CASES},"few cases",'
                 f'IF(AND({look("diff_mean", **kw)}>0,{look("diff_median", **kw)}>0,{look("win", **kw)}>0.5),"waiting",'
                 f'IF(AND({look("diff_mean", **kw)}<0,{look("diff_median", **kw)}<0,{look("win", **kw)}<0.5),"buy now","mixed"))))')
            put(dec, r, 2 + j, f).alignment = Alignment(horizontal="center")
    area = f"B{g1}:{get_column_letter(1 + nw)}{g1 + len(d_drops) - 1}"
    for text, fill, color in (("waiting", "C6EFCE", "000000"), ("buy now", "FFC7CE", "000000"),
                              ("mixed", "FFFFFF", "000000"), ("few cases", "FFFFFF", "808080"),
                              ("n/a", "FFFFFF", "808080")):
        dec.conditional_formatting.add(area, FormulaRule(
            formula=[f'B{g1}="{text}"'], fill=PatternFill("solid", start_color=fill, end_color=fill),
            font=Font(color=color, italic=color != "000000")))

    band(dec, g2 - 2, "THE NUMBERS BEHIND IT: average value of waiting (points of return)", 8)
    head(dec, g2 - 1, ["Further drop \\ longest wait"] + list(WAIT_MONTHS), '0"M"')
    for i, drop in enumerate(d_drops):
        r = g2 + i
        put(dec, r, 1, drop, PCT, bold=True)
        for j, wait in enumerate(WAIT_MONTHS):
            kw = dict(drop=f"$A{r}", wait=f"{get_column_letter(2 + j)}${g2 - 1}")
            put(dec, r, 2 + j, "=" + look("diff_mean", **kw), PCT).alignment = Alignment(horizontal="right")
    dec.conditional_formatting.add(f"B{g2}:{get_column_letter(1 + nw)}{g2 + len(d_drops) - 1}", FormulaRule(
        formula=[f"AND(ISNUMBER(B{g2}),B{g2}>0)"], fill=PatternFill("solid", start_color="C6EFCE", end_color="C6EFCE")))
    dec.conditional_formatting.add(f"B{g2}:{get_column_letter(1 + nw)}{g2 + len(d_drops) - 1}", FormulaRule(
        formula=[f"AND(ISNUMBER(B{g2}),B{g2}<0)"], fill=PatternFill("solid", start_color="FFC7CE", end_color="FFC7CE")))
    dl = g2 + len(d_drops) + 1
    put(dec, dl, 1, "Delay only: buy after the wait, whatever the price", bold=True)
    for j, wait in enumerate(WAIT_MONTHS):
        put(dec, dl, 2 + j, "=" + dlook("diff_mean", LEVEL, f"{get_column_letter(2 + j)}${g2 - 1}"),
            PCT).alignment = Alignment(horizontal="right")
    put(dec, dl + 1, 1, "Positive = simply buying later did better, with no price condition. Negative = it did not.",
        italic=True)
    dec.freeze_panes = "A5"
    widths(dec, 46, 13, 8)

    # ---- Path ----
    measures = [("Value of waiting (average)", "diff_mean", PCT), ("Share waiting won", "win", PCT),
                ("Drop arrived", "arrived", PCT), ("Fell by that much before rising", "fall_first", PCT),
                ("Rose by that much before falling", "rise_first", PCT), ("Neither", "neither", PCT),
                ("Value of waiting when drop missed", "missed", PCT),
                ("Old high regained within wait", "regained", PCT)]
    put(path, 1, 1, "Path: what happened while waiting", bold=True, size=14)
    selection(path, "level", "result")
    put(path, 4, 1, "Show", bold=True)
    selector(path, "B4", "Drop arrived", [m[0] for m in measures], None)
    path.merge_cells("B4:D4")
    head(path, 6, ["Further drop \\ longest wait"] + [f"{w}M" for w in WAIT_MONTHS])
    put(path, 7, 1, "Cases", bold=True)
    for j, w in enumerate(WAIT_MONTHS):
        put(path, 7, 2 + j, "=" + cases(wait=str(w), drop=repr(float(FURTHER_DROPS[0]))), "0", bold=True)
    for i, drop in enumerate(FURTHER_DROPS):
        r = 8 + i
        put(path, r, 1, drop, PCT, bold=True)
        for j, w in enumerate(WAIT_MONTHS):
            kw = dict(wait=str(w), drop=f"$A{r}")
            f = look(measures[-1][1], **kw)
            for label, field, _ in reversed(measures[:-1]):
                f = f'IF($B$4="{label}",{look(field, **kw)},{f})'
            put(path, r, 2 + j, "=" + f, PCT)
    for row in path[f"B8:{get_column_letter(len(WAIT_MONTHS) + 1)}{7 + len(FURTHER_DROPS)}"]:
        for cell in row:
            cell.number_format = PCT
    put(path, 9 + len(FURTHER_DROPS), 1, f"Fewer than {MIN_CASES} cases (see the Cases row) is weak evidence.",
        italic=True)
    days_top = 11 + len(FURTHER_DROPS)
    band(path, days_top, "Average days until the drop arrived (cases where it did)", len(WAIT_MONTHS) + 1)
    head(path, days_top + 1, ["Further drop \\ longest wait"] + [f"{w}M" for w in WAIT_MONTHS])
    for i, drop in enumerate(FURTHER_DROPS):
        r = days_top + 2 + i
        put(path, r, 1, drop, PCT, bold=True)
        for j, w in enumerate(WAIT_MONTHS):
            put(path, r, 2 + j, "=" + look("days", wait=str(w), drop=f"$A{r}"), "0")
    path.freeze_panes = "B8"
    widths(path, 34, 14, len(WAIT_MONTHS) + 1)

    # ---- Levels ----
    put(lev, 1, 1, "Levels: results for every drawdown level", bold=True, size=14)
    selection(lev, "drop", "wait", "result")
    head(lev, 5, ["Drawdown level", "Cases", "Evidence", "Buy now: mean", "Buy now: median",
                  "Buy now: % positive", "Buy now: median MAE", "Buy now: median MFE",
                  "Value of waiting (average)", "Share waiting won"])
    for i, level in enumerate(levels):
        r = 6 + i
        kw = dict(level=f"$A{r}")
        put(lev, r, 1, level, PCT, bold=True)
        put(lev, r, 2, "=" + cases(**kw), "0")
        put(lev, r, 3, f'=IF(B{r}=0,"none",IF(B{r}<{MIN_CASES},"FEW CASES","ok"))')
        for c, field in enumerate(("now_mean", "now_median", "now_positive", "mae", "mfe",
                                   "diff_mean", "win"), 4):
            put(lev, r, c, "=" + look(field, **kw), PCT)
    base = 6 + len(levels)
    table = base + 6
    put(lev, base, 1, "Any day (baseline)", bold=True)
    put(lev, table - 1, 1, "Baseline: return from any day, by result period", italic=True)
    for i, horizon in enumerate(RESULT_MONTHS):
        ends = [row_on(dates, s, horizon) for s in range(len(p))]
        v = np.array([p[e] / p[s] - 1 for s, e in enumerate(ends) if e is not None])
        put(lev, table + i, 1, horizon, '0"M"')
        if len(v):
            for c, x in ((4, v.mean()), (5, np.median(v)), (6, (v > 0).mean())):
                put(lev, table + i, c, float(x), PCT, color="0000FF")
    for c in (4, 5, 6):
        col = get_column_letter(c)
        put(lev, base, c, f'=IFERROR(INDEX({col}${table}:{col}${table + len(RESULT_MONTHS) - 1},'
            f'MATCH({RESULT},$A${table}:$A${table + len(RESULT_MONTHS) - 1},0)),"n/a")', PCT)
    lev.freeze_panes = "B6"
    widths(lev, 22, 17, 10)

    # ---- Robustness ----
    put(robust, 1, 1, "Robustness: does the value of waiting hold up?", bold=True, size=14)
    selection(robust, "drop", "wait", "result")
    head(robust, 5, ["Drawdown level", "Cases", "All cases", "Earlier half", "Later half",
                     f"Without {CRASHES_EXCLUDED} deepest crashes", "Cases without crashes", "Same sign in all?"])
    for i, level in enumerate(levels):
        r = 6 + i
        kw = dict(level=f"$A{r}")
        put(robust, r, 1, level, PCT, bold=True)
        put(robust, r, 2, "=" + cases(**kw), "0")
        for c, field in enumerate(("diff_mean", "earlier", "later", "no_crash"), 3):
            put(robust, r, c, "=" + look(field, **kw), PCT)
        put(robust, r, 7, "=" + look("no_crash_cases", **kw), "0")
        put(robust, r, 8, f'=IF(COUNT(C{r}:F{r})<4,"n/a",IF(OR(COUNTIF(C{r}:F{r},">0")=4,'
            f'COUNTIF(C{r}:F{r},"<0")=4),"yes","NO"))')
    put(robust, 7 + len(levels), 1, f"Check the case counts too: a matching sign with fewer than {MIN_CASES} "
        "cases is still weak.", italic=True)
    robust.freeze_panes = "B6"
    widths(robust, 22, 18, 8)

    # ---- Data (one row per case) ----
    names = ["Drawdown level", "Result months", "Wait months", "Further drop", "Episode", "Signal date",
             "Fell further in time", "Days to fall", "First: further fall / equal rise",
             "Regained peak within wait", "Buy now", "Wait for lower", "Half and half", "Wait for rebound",
             "Wait - now", "Split - now", "Rebound - now", "MAE (buy now)", "MFE (buy now)"]
    head(data, 1, names)
    for r, rec in enumerate(df.itertuples(index=False), 2):
        for c, v in enumerate(rec, 1):
            if c == 6:
                put(data, r, c, v.to_pydatetime(), "yyyy-mm-dd")
            elif c == 5:
                put(data, r, c, int(v) + 1)
            elif v is not None and not (isinstance(v, float) and np.isnan(v)):
                put(data, r, c, v, PCT if c in (1, 4) or c >= 11 else None, color="0000FF")
    end_data = len(df) + 1
    data.freeze_panes = "A2"
    data.auto_filter.ref = f"A1:S{end_data}"
    widths(data, 15, 15, 19)

    def col(name):
        letter = get_column_letter(names.index(name) + 1)
        return f"Data!${letter}$2:${letter}${end_data}"

    # ---- Episodes ----
    put(epi, 1, 1, f"Episodes that fell {min(levels):.0%} or more, with the selected case", bold=True, size=14)
    selection(epi, "level", "drop", "wait", "result")
    head(epi, 5, ["Episode", "Peak date", "Trough date", "Recovery date", "Depth", "Days peak to trough",
                  "Days trough to recovery", "Signal date", "Drop arrived?", "Buy now", "Wait for lower",
                  "Value of waiting"])
    r = 6
    for k, (a, b, rec) in enumerate(eps):
        if depth[k] > -min(levels) + 1e-12:
            continue
        low = a + int(np.argmin(p[a:b]))
        for c, (v, fmt) in enumerate([
                (k + 1, "0"), (dates[a].to_pydatetime(), "yyyy-mm-dd"),
                (dates[low].to_pydatetime(), "yyyy-mm-dd"),
                (dates[rec].to_pydatetime() if rec is not None else "open", "yyyy-mm-dd"),
                (float(depth[k]), PCT), ((dates[low] - dates[a]).days, "#,##0"),
                ((dates[rec] - dates[low]).days if rec is not None else "open", "#,##0")], 1):
            put(epi, r, c, v, fmt, color="0000FF")
        crit = (f'{col("Episode")},$A{r},{col("Drawdown level")},{LEVEL},{col("Result months")},{RESULT},'
                f'{col("Wait months")},{WAIT},{col("Further drop")},{DROP}')
        for c, name, fmt in ((8, "Signal date", "yyyy-mm-dd"), (9, "Fell further in time", None),
                             (10, "Buy now", PCT), (11, "Wait for lower", PCT), (12, "Wait - now", PCT)):
            f = f"SUMIFS({col(name)},{crit})"
            if c == 9:
                f = f'IF({f}=1,"yes","no")'
            put(epi, r, c, f'=IF(COUNTIFS({crit})=0,"-",{f})', fmt)
        r += 1
    put(epi, r + 1, 1, '"-" = no completed case: the level was not reached, or the result period has not ended.',
        italic=True)
    epi.freeze_panes = "B6"
    widths(epi, 10, 16, 12)

    # ---- Guide ----
    put(guide, 1, 1, "Guide", bold=True, size=14)
    items = [
        ("Signal", "First daily close at the drawdown level or more below the all-time high, once per episode."),
        ("Further drop", "Extra fall measured from the signal close."),
        ("Buy now", "Invest at the signal close."),
        ("Wait for lower", "Buy at the first close lower than the signal close by the further drop or more; otherwise when the wait ends."),
        ("Half and half", "Half now, half by the wait rule."),
        ("Wait for rebound", "Buy at the first close above the lowest close since the signal by the further drop; otherwise when the wait ends."),
        ("Value of waiting", "Return if waiting minus return if buying now, same end date. Above 0 = waiting did better."),
        ("MAE / MFE", "Lowest / highest close from the signal to the result date, relative to the signal close."),
        ("Cash", f"Earns {CASH_RATE:.0%} a year while waiting (assumed)."),
        ("Evidence", f"Fewer than {MIN_CASES} cases is flagged. Many combinations are tested, so some look good by chance."),
        ("Limits", "Full price history, daily closes only, no costs or taxes. Past results are not forecasts."),
        ("Suggested order", "Summary, then Decision, Drawdowns, Map, Delay, Path, Levels, Robustness and Episodes."),
        ("Data, Stats and DelayStats tabs", "Data: one row per case. Stats and DelayStats: summary numbers the result tabs look up. Re-run the script to update them.")]
    for r, (a, b) in enumerate(items + list(info), 3):
        put(guide, r, 1, a, bold=True)
        put(guide, r, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
        guide.cell(r, 1).alignment = Alignment(vertical="top")
    guide.column_dimensions["A"].width = 22
    guide.column_dimensions["B"].width = 100
    return True


def build_standalone(prices, name, source, out, levels=DRAWDOWN_LEVELS):
    """Create and save the After Drawdown workbook."""
    levels = sorted(set(levels))
    if not levels or not all(0 < v < 1 for v in levels):
        raise SystemExit("DRAWDOWN_LEVELS must be decimals between 0 and 1 (0.10 = 10%).")
    wb = Workbook()
    blank = wb.active
    info = [("Instrument", name), ("Data source", source), ("Run date", f"{dt.date.today():%Y-%m-%d}"),
            ("Prices", f"{prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")]
    if not add_after_drawdown(wb, prices.index, prices.values, levels, info):
        raise SystemExit("No workbook written.")
    wb.remove(blank)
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
