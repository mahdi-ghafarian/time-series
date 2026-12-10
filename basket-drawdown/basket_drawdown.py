"""
Basket Drawdown: tests the sigma-based drawdown idea on a basket of stock indices.

Question 1: after the market is some multiple of its yearly volatility (sigma) below its all-time high,
            is buying at that moment profitable, and does it beat buying on any day?
Question 2: is waiting for a further drop (also in sigma) better than buying at the signal?

Falls are measured in units of each index's own yearly volatility (standard deviation of daily log returns
over a trailing window, no look-ahead), so one level means about the same thing for every index.
Indices fall together, so results are pooled with equal weight per index and the confidence intervals
resample calendar years (cluster bootstrap), not single cases.

Keep prices.py in the same folder.

Run:  python basket_drawdown.py                          (basket and settings below, downloads from Yahoo)
      python basket_drawdown.py --csv-dir folder         (folder holds <ticker>.csv for each index)
      python basket_drawdown.py --tickers "^GSPC,^IXIC"  (only these)
"""
import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from prices import load_prices

# ---------------- SETTINGS (edit these) ----------------
# the basket: name -> Yahoo Finance symbol (price indices: dividends are not included)
INDICES = {
    "S&P 500": "^GSPC", "Nasdaq Composite": "^IXIC", "Dow Jones": "^DJI", "Russell 2000": "^RUT",
    "FTSE 100": "^FTSE", "DAX": "^GDAXI", "CAC 40": "^FCHI", "Euro Stoxx 50": "^STOXX50E",
    "Nikkei 225": "^N225", "Hang Seng": "^HSI", "TSX Composite": "^GSPTSE", "ASX 200": "^AXJO"}
# drawdown levels and further drops, in yearly sigmas: 0.25 to 3 in steps of 0.25
LEVELS = (np.arange(1, 13) * 0.25).tolist()
FURTHER_DROPS = (np.arange(1, 13) * 0.25).tolist()
# longest wait in months; then buy anyway
WAIT_MONTHS = [1, 3, 6, 12]
# results are measured this many months after the signal
RESULT_MONTHS = [12, 24, 36, 60]
# the small grid fixed in advance; only these get a verdict (the rest is exploratory)
HEADLINE_LEVELS = [0.5, 1.0, 1.5, 2.0]
HEADLINE_DROPS = [0.25, 0.5, 1.0, 1.5]
HEADLINE_RESULTS = [12, 36]
# ASSUMED yearly cash yield while waiting (e.g. 3% = 0.03)
CASH_RATE = 0.0
# bootstrap repeats, confidence level, and the false discovery rate allowed across the headline grid
BOOTSTRAP = 2000
CONFIDENCE = 0.95
FDR = 0.10
SEED = 1
# Yearly volatility is measured over this many years of daily returns (1.0 = one year, so about 252
# stock days or 365 BTC days). 0 = all data up to each day. Tested on the S&P 500: windows from 6 months
# to 2 years predict next year's volatility about equally well; much shorter is noisy, much longer lags.
VOL_WINDOW_YEARS = 1.0
# "signal": the ruler is the volatility on the day of the test. "peak": the volatility on the day of the
# all-time high, so a crash cannot stretch its own ruler (needs a year of data before that peak).
SIGMA_AT = "signal"
# -------------------------------------------------------

MIN_HISTORY = 252       # no signals until this many daily returns exist
MIN_YEARS = 5           # fewer distinct signal years than this: no verdict
PCT = '0.0%;-0.0%;0.0%'
SIGMA = '0.00"σ"'
GREEN, RED, GREY, BLUE = "C6EFCE", "FFC7CE", "E7E6E6", "DDEBF7"


# ---------------- engine ----------------
def sigma_series(dates, p):
    """Yearly volatility known on each day: std of daily log returns over the trailing window (or all data so far),
    times sqrt(observations per year). With SIGMA_AT = "peak" each day carries the value from its all-time-high day."""
    r = np.diff(np.log(p))
    years = (dates[-1] - dates[0]).days / 365.25
    per_year = len(r) / years
    if VOL_WINDOW_YEARS > 0:
        sd = pd.Series(r).rolling(max(int(round(VOL_WINDOW_YEARS * per_year)), 20)).std().to_numpy()
    else:
        sd = pd.Series(r).expanding().std().to_numpy()
    sig = np.full(len(p), np.nan)
    sig[1:] = sd * np.sqrt(per_year)
    sig[:MIN_HISTORY] = np.nan
    if SIGMA_AT == "peak":
        high = np.maximum.accumulate(p)
        sig = sig[np.maximum.accumulate(np.where(p >= high, np.arange(len(p)), 0))]
    return sig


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


def falls(p, sig, a, b):
    """Fall below the peak at row a, in yearly sigmas, for rows a..b-1 (NaN before there is enough history)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return -np.log(p[a:b] / p[a]) / sig[a:b]


def end_rows(dates, months, first=0):
    """For every day from `first`, the last row on or before day + months (-1 where history does not reach)."""
    target = dates[first:] + pd.DateOffset(months=months)
    rows = dates.searchsorted(target, side="right") - 1
    rows[target > dates[-1]] = -1
    return rows


def row_on(dates, s, months):
    t = dates[s] + pd.DateOffset(months=months)
    return None if t > dates[-1] else int(dates.searchsorted(t, side="right")) - 1


def index_cases(dates, p):
    """All signals of one index and their outcomes.
    Returns (buy rows, wait blocks, baseline, info). Everything is looked up from prices known at the time."""
    n = len(p)
    sig = sigma_series(dates, p)
    eps = episodes(p)
    by_level = {}
    for lv in LEVELS:
        rows = []
        for a, b, _ in eps:
            hit = np.flatnonzero(falls(p, sig, a, b) >= lv - 1e-12)
            if len(hit):
                rows.append(a + int(hit[0]))
        by_level[lv] = rows
    unique = sorted({s for v in by_level.values() for s in v})
    drops = np.array(FURTHER_DROPS)

    # baseline: return from any day (with enough history) over each result period
    base = {}
    for R in RESULT_MONTHS:
        e = end_rows(dates, R, MIN_HISTORY)
        ok = e >= 0
        r = p[e[ok]] / p[MIN_HISTORY:][ok] - 1
        base[R] = (float(r.mean()), float((r > 0).mean())) if len(r) else (np.nan, np.nan)

    per = {}
    for s in unique:
        for R in RESULT_MONTHS:
            e = row_on(dates, s, R)
            if e is None:
                continue
            per[(s, R, None)] = p[e] / p[s] - 1
            for W in WAIT_MONTHS:
                dl = row_on(dates, s, W)
                if W > R or dl is None or dl <= s:
                    continue
                cm = np.minimum.accumulate(p[s + 1:dl + 1])
                thr = p[s] * np.exp(-drops * sig[s]) + 1e-9
                pos = np.searchsorted(-cm, -thr, side="left")       # first day at or below the threshold
                arrived = pos < len(cm)
                j = np.where(arrived, s + 1 + pos, dl)
                days = np.asarray((dates[j] - dates[s]).days, float)
                waited = (1 + CASH_RATE) ** (days / 365.25) * p[e] / p[j] - 1
                per[(s, R, W)] = (waited - (p[e] / p[s] - 1), arrived)

    buy, wait = [], []
    for lv, rows in by_level.items():
        for s in rows:
            year = dates[s].year
            for R in RESULT_MONTHS:
                if (s, R, None) not in per:
                    continue
                ret = per[(s, R, None)]
                buy.append((lv, R, year, dates[s], ret, ret - base[R][0], ret > 0))
                for W in WAIT_MONTHS:
                    if (s, R, W) in per:
                        diff, arrived = per[(s, R, W)]
                        wait.append((lv, R, W, year, diff, arrived))
    deepest = max((1 - p[a:b].min() / p[a] for a, b, _ in eps), default=0.0)
    info = dict(first=dates[0], last=dates[-1], years=(dates[-1] - dates[0]).days / 365.25,
                per_year=(n - 1) / ((dates[-1] - dates[0]).days / 365.25), sigma_now=float(sig[-1]),
                episodes=len(eps), recovered=sum(1 for e in eps if e[2] is not None),
                deepest=float(deepest), signals={lv: len(v) for lv, v in by_level.items()})
    return buy, wait, base, info


# ---------------- statistics ----------------
def pooled(S, C, years_mask=None):
    """Equal weight per index: average of each index's own mean. S, C are index x year sums and counts."""
    if years_mask is not None:
        S, C = S[:, years_mask], C[:, years_mask]
    s, c = S.sum(1), C.sum(1)
    ok = c > 0
    return float(np.mean(s[ok] / c[ok])) if ok.any() else np.nan


def check_stability(S, C, labels):
    """Leave-one-index-out, leave-one-year-out and early/late halves of the pooled mean."""
    out = {}
    ok = np.flatnonzero(C.sum(1) > 0)
    loo_i = []
    if len(ok) > 1:
        m = S.sum(1)[ok] / C.sum(1)[ok]
        loo_i = [np.delete(m, k).mean() for k in range(len(ok))]
    cols = np.flatnonzero(C.sum(0) > 0)
    loo_y = []
    if len(cols) > 1:
        for y in cols:
            mask = np.ones(C.shape[1], bool)
            mask[y] = False
            loo_y.append(pooled(S, C, mask))
    half = np.median(labels[cols]) if len(cols) else 0
    early = pooled(S, C, labels <= half)
    late = pooled(S, C, labels > half)
    out["loo_index_min"] = float(np.min(loo_i)) if len(loo_i) else np.nan
    out["loo_index_max"] = float(np.max(loo_i)) if len(loo_i) else np.nan
    out["loo_year_min"] = float(np.nanmin(loo_y)) if len(loo_y) else np.nan
    out["loo_year_max"] = float(np.nanmax(loo_y)) if len(loo_y) else np.nan
    out["early"], out["late"] = early, late
    return out


def bootstrap(S, C, rng):
    """Resample calendar years (clusters) with replacement; return the pooled mean of each repeat."""
    cols = np.flatnonzero(C.sum(0) > 0)
    if len(cols) < 2:
        return np.array([np.nan])
    S, C = S[:, cols], C[:, cols]
    M = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=BOOTSTRAP).astype(float)
    num, den = M @ S.T, M @ C.T
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(den > 0, num / den, np.nan)
    return np.nanmean(ratio, axis=1)


def bh(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if not len(ok):
        return q
    order = ok[np.argsort(p[ok])]
    ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return q


def dense(sub, n_idx, n_years, value, mask=None):
    """Index x year tables of sums and counts of `value` (optionally only where mask)."""
    S, C = np.zeros((n_idx, n_years)), np.zeros((n_idx, n_years))
    d = sub if mask is None else sub[mask]
    if len(d):
        g = d.groupby(["ii", "yy"])[value].agg(["sum", "count"])
        ii, yy = g.index.get_level_values(0), g.index.get_level_values(1)
        S[ii, yy], C[ii, yy] = g["sum"].to_numpy(), g["count"].to_numpy()
    return S, C


def verdict(mean, lo, hi, q, stab, years, good, bad):
    if np.isnan(mean) or years < MIN_YEARS:
        return "Too few years"
    mins = [stab["loo_index_min"], stab["loo_year_min"], stab["early"], stab["late"]]
    maxs = [stab["loo_index_max"], stab["loo_year_max"], stab["early"], stab["late"]]
    if q < FDR and mean > 0 and lo > 0 and all(np.isnan(x) or x > 0 for x in mins):
        return good
    if q < FDR and mean < 0 and hi < 0 and all(np.isnan(x) or x < 0 for x in maxs):
        return bad
    return "Inconclusive"


def analyse(df, keys, value, n_idx, years, rng, good, bad, with_ci=True):
    """One row per combination of `keys`: pooled mean, interval, q-value and stability checks."""
    rows = []
    n_years = len(years)
    for key, sub in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        S, C = dense(sub, n_idx, n_years, value)
        row = dict(zip(keys, key))
        row.update(cases=int(C.sum()), years=int((C.sum(0) > 0).sum()), indices=int((C.sum(1) > 0).sum()),
                   mean=pooled(S, C))
        if with_ci:
            b = bootstrap(S, C, rng)
            if np.isfinite(b).any():
                lo, hi = np.nanpercentile(b, [(1 - CONFIDENCE) / 2 * 100, (1 + CONFIDENCE) / 2 * 100])
                pv = 2 * min((np.sum(b <= 0) + 1) / (len(b) + 1), (np.sum(b >= 0) + 1) / (len(b) + 1))
            else:
                lo = hi = pv = np.nan
            row.update(low=float(lo), high=float(hi), p=min(1.0, pv))
            row.update(check_stability(S, C, years))
        rows.append(row)
    out = pd.DataFrame(rows)
    if with_ci and len(out):
        out["q"] = bh(out["p"].to_numpy())
        out["verdict"] = [verdict(r["mean"], r["low"], r["high"], r["q"],
                                  {k: r[k] for k in ("loo_index_min", "loo_index_max", "loo_year_min",
                                                     "loo_year_max", "early", "late")},
                                  r["years"], good, bad) for r in out.to_dict("records")]
    return out


def share(df, keys, value, n_idx, n_years):
    """Equal-weight-per-index share (or mean) of a 0/1 or numeric column, for each combination of keys."""
    rows = []
    for key, sub in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        S, C = dense(sub, n_idx, n_years, value)
        rows.append((*key, pooled(S, C)))
    return pd.DataFrame(rows, columns=list(keys) + [value + "_pooled"])


# ---------------- workbook ----------------
def font(**kw):
    return Font(name="Arial", size=kw.pop("size", 10), **kw)


def put(ws, r, c, v, fmt=None, bold=False, color="000000", italic=False, size=10, fill=None, wrap=False):
    cell = ws.cell(r, c, None if (isinstance(v, float) and np.isnan(v)) else v)
    cell.font = font(bold=bold, color=color, italic=italic, size=size)
    if fmt:
        cell.number_format = fmt
    if fill:
        cell.fill = PatternFill("solid", fgColor=fill)
    if wrap:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    return cell


def head(ws, r, labels, height=None):
    for c, t in enumerate(labels, 1):
        cell = put(ws, r, c, t, bold=True, color="FFFFFF", fill="1F3864")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if height:
        ws.row_dimensions[r].height = height


def band(ws, r, text, width):
    for c in range(1, width + 1):
        ws.cell(r, c).fill = PatternFill("solid", fgColor="D9E1F2")
    put(ws, r, 1, text, bold=True, color="1F3864", fill="D9E1F2")


def widths(ws, first, rest, n):
    ws.column_dimensions["A"].width = first
    for c in range(2, n + 1):
        ws.column_dimensions[get_column_letter(c)].width = rest


def verdict_fill(v):
    if v in ("Supported", "Beats any day", "Profitable", "Waiting wins"):
        return GREEN
    if v in ("Worse than any day", "Loses money", "Waiting loses"):
        return RED
    return GREY


def sign_fill(v, thresh=0.0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return GREEN if v > thresh else RED if v < -thresh else None


def ci_text(r):
    return "n/a" if np.isnan(r["mean"]) or "low" not in r or np.isnan(r["low"]) else f"{r['low']:+.1%} to {r['high']:+.1%}"


def lvl(x):
    return f"{x:g}σ"


def write_workbook(out, names, tickers, infos, buy, wait, base, sources, notes):
    n_idx = len(names)
    rng = np.random.default_rng(SEED)
    buy = buy.copy()
    wait = wait.copy()
    years = np.array(sorted(set(buy["year"]) | set(wait["year"])))
    ymap = {y: i for i, y in enumerate(years)}
    for d in (buy, wait):
        d["yy"] = d["year"].map(ymap)
    n_years = len(years)

    # ---- Question 1: buy at the level ----
    buy["win"] = buy["positive"].astype(float)
    q_ret = analyse(buy, ["level", "result"], "ret", n_idx, years, rng, "Profitable", "Loses money")
    q_exc = analyse(buy, ["level", "result"], "excess", n_idx, years, rng, "Beats any day", "Worse than any day")
    q1 = q_ret.merge(q_exc, on=["level", "result"], suffixes=("_ret", "_exc"))
    pos = share(buy, ["level", "result"], "win", n_idx, n_years)
    q1 = q1.merge(pos, on=["level", "result"])
    base_pooled = {R: float(np.mean([b[R][0] for b in base if not np.isnan(b[R][0])])) for R in RESULT_MONTHS}
    base_pos = {R: float(np.mean([b[R][1] for b in base if not np.isnan(b[R][1])])) for R in RESULT_MONTHS}

    # ---- Question 2: wait for a further drop ----
    wait["arrived"] = wait["arrived"].astype(float)
    wait["win"] = (wait["diff"] > 0).astype(float)
    wait["missed"] = np.where(wait["arrived"] == 0, wait["diff"], np.nan)
    keys = ["level", "drop", "wait", "result"]
    allq = wait.dropna(subset=["diff"])
    expl = analyse(allq, keys, "diff", n_idx, years, rng, "", "", with_ci=False)
    for col in ("win", "arrived"):
        expl = expl.merge(share(allq, keys, col, n_idx, n_years), on=keys)
    miss = allq[allq["arrived"] == 0]
    expl = expl.merge(share(miss, keys, "diff", n_idx, n_years).rename(columns={"diff_pooled": "missed_pooled"}),
                      on=keys, how="left")
    head_mask = (wait["level"].isin(HEADLINE_LEVELS) & wait["drop"].isin(HEADLINE_DROPS)
                 & wait["result"].isin(HEADLINE_RESULTS))
    hq = analyse(wait[head_mask], keys, "diff", n_idx, years, rng, "Waiting wins", "Waiting loses")
    hq = hq.merge(expl[keys + ["win_pooled", "arrived_pooled", "missed_pooled"]], on=keys)

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    buy_ws, wait_ws, expl_ws, cov, guide = (wb.create_sheet(n) for n in
                                             ("Buy at the level", "Wait for a drop", "Explore", "Coverage", "Guide"))
    datab = wb.create_sheet("Data buy")
    dataw = wb.create_sheet("Data wait")

    # ---- Buy tab ----
    put(buy_ws, 1, 1, "Buy at the level: is it profitable, and does it beat buying on any day?", bold=True, size=14)
    put(buy_ws, 2, 1, f"Pooled across {n_idx} indices, equal weight per index. Intervals resample signal years "
        f"({BOOTSTRAP} repeats, {CONFIDENCE:.0%}). Verdicts use a false discovery rate of {FDR:.0%} over all rows "
        "and need the sign to hold leaving out any one index or year and in both halves of history.", italic=True)
    cols = ["Level", "Result after (months)", "Cases", "Years", "Indices", "Mean return", "Interval", "Share positive",
            "Profitable?", "Any-day mean return", "Excess return", "Interval", "Beats any day?", "q-value",
            "Min without one index", "Min without one year", "Early half", "Late half"]
    head(buy_ws, 4, cols, 42)
    r = 5
    for row in q1.sort_values(["result", "level"]).to_dict("records"):
        vals = [(row["level"], SIGMA), (row["result"], '0"M"'), (row["cases_ret"], "0"), (row["years_ret"], "0"),
                (row["indices_ret"], "0"), (row["mean_ret"], PCT), (ci_text({**row, "mean": row["mean_ret"],
                                                                              "low": row["low_ret"], "high": row["high_ret"]}), None),
                (row["win_pooled"], "0%"), (row["verdict_ret"], None), (base_pooled[row["result"]], PCT),
                (row["mean_exc"], PCT), (ci_text({**row, "mean": row["mean_exc"], "low": row["low_exc"],
                                                   "high": row["high_exc"]}), None),
                (row["verdict_exc"], None), (row["q_exc"], "0.000"),
                (row["loo_index_min_exc"], PCT), (row["loo_year_min_exc"], PCT),
                (row["early_exc"], PCT), (row["late_exc"], PCT)]
        for c, (v, fmt) in enumerate(vals, 1):
            fill = None
            if c in (9, 13):
                fill = verdict_fill(v)
            elif c == 11:
                fill = sign_fill(v)
            cell = put(buy_ws, r, c, v, fmt, bold=c in (1, 9, 13), fill=fill)
            cell.alignment = Alignment(horizontal="right" if c not in (7, 12) else "center")
        r += 1
    put(buy_ws, r + 1, 1, "Any-day mean return = the average return from every day with enough history, over the same "
        "result period (equal weight per index). Excess = return from the signal minus that.", italic=True)
    # per-index table of excess return, headline results
    r += 3
    for R in HEADLINE_RESULTS:
        band(buy_ws, r, f"MEAN EXCESS RETURN BY INDEX, result after {R} months (cases in brackets in the next table)", 14)
        head(buy_ws, r + 1, ["Index"] + [lvl(x) for x in LEVELS])
        sub = buy[buy["result"] == R]
        grid = sub.groupby(["ii", "level"])["excess"].agg(["mean", "count"])
        for i, name in enumerate(names):
            put(buy_ws, r + 2 + i, 1, name, bold=True)
            for j, x in enumerate(LEVELS):
                if (i, x) in grid.index:
                    m, cnt = grid.loc[(i, x)]
                    put(buy_ws, r + 2 + i, 2 + j, float(m), PCT, fill=sign_fill(float(m)) if cnt >= 3 else GREY)
                else:
                    put(buy_ws, r + 2 + i, 2 + j, "-", color="808080").alignment = Alignment(horizontal="right")
        r += n_idx + 4
    put(buy_ws, r, 1, "Grey = fewer than 3 signals for that index and level. A dash = the level was never reached.",
        italic=True)
    buy_ws.freeze_panes = "B5"
    widths(buy_ws, 20, 13, len(cols))
    buy_ws.column_dimensions["G"].width = 20
    buy_ws.column_dimensions["L"].width = 20
    for c in ("I", "M"):
        buy_ws.column_dimensions[c].width = 18

    # ---- Wait tab ----
    put(wait_ws, 1, 1, "Wait for a further drop: does waiting beat buying at the signal?", bold=True, size=14)
    put(wait_ws, 2, 1, f"Headline grid fixed in advance: {len(hq)} combinations. Value of waiting = return if you wait "
        "for the further drop (or buy when the wait ends) minus return if you buy at the signal, same end date. "
        f"False discovery rate {FDR:.0%} across the {len(hq)} rows; sign must also hold leaving out any index or year and "
        "in both halves of history.", italic=True)
    wcols = ["Level", "Further drop", "Longest wait", "Result after", "Cases", "Years", "Indices", "Mean value of waiting",
             "Interval", "Share waiting won", "Drop arrived", "Value when it did not arrive", "Verdict", "q-value",
             "Min without one index", "Min without one year", "Early half", "Late half"]
    head(wait_ws, 4, wcols, 42)
    r = 5
    for row in hq.sort_values(["result", "level", "drop", "wait"]).to_dict("records"):
        vals = [(row["level"], SIGMA), (row["drop"], SIGMA), (row["wait"], '0"M"'), (row["result"], '0"M"'),
                (row["cases"], "0"), (row["years"], "0"), (row["indices"], "0"), (row["mean"], PCT),
                (ci_text(row), None), (row["win_pooled"], "0%"), (row["arrived_pooled"], "0%"),
                (row["missed_pooled"], PCT), (row["verdict"], None), (row["q"], "0.000"),
                (row["loo_index_min"], PCT), (row["loo_year_min"], PCT), (row["early"], PCT), (row["late"], PCT)]
        for c, (v, fmt) in enumerate(vals, 1):
            fill = verdict_fill(v) if c == 13 else sign_fill(v) if c == 8 else None
            put(wait_ws, r, c, v, fmt, bold=c in (1, 13), fill=fill).alignment = Alignment(
                horizontal="center" if c == 9 else "right")
        r += 1
    wait_ws.freeze_panes = "E5"
    wait_ws.auto_filter.ref = f"A4:{get_column_letter(len(wcols))}{r - 1}"
    widths(wait_ws, 9, 13, len(wcols))
    wait_ws.column_dimensions["I"].width = 20
    wait_ws.column_dimensions["M"].width = 16

    # ---- Explore tab ----
    put(expl_ws, 1, 1, "Explore: every level, further drop, wait and result period (no verdicts)", bold=True, size=14)
    put(expl_ws, 2, 1, "Many combinations are tested here, so some look good by chance. Use the Wait for a drop tab "
        "for verdicts; use this to see the neighbourhood around a result.", italic=True)
    ecols = ["Level", "Further drop", "Longest wait", "Result after", "Cases", "Years", "Indices",
             "Mean value of waiting", "Share waiting won", "Drop arrived", "Value when it did not arrive"]
    head(expl_ws, 4, ecols, 42)
    r = 5
    for row in expl.sort_values(["result", "wait", "level", "drop"]).to_dict("records"):
        vals = [(row["level"], SIGMA), (row["drop"], SIGMA), (row["wait"], '0"M"'), (row["result"], '0"M"'),
                (row["cases"], "0"), (row["years"], "0"), (row["indices"], "0"), (row["mean"], PCT),
                (row["win_pooled"], "0%"), (row["arrived_pooled"], "0%"), (row["missed_pooled"], PCT)]
        for c, (v, fmt) in enumerate(vals, 1):
            put(expl_ws, r, c, v, fmt, fill=sign_fill(v) if c == 8 else None)
        r += 1
    expl_ws.freeze_panes = "E5"
    expl_ws.auto_filter.ref = f"A4:{get_column_letter(len(ecols))}{r - 1}"
    widths(expl_ws, 9, 14, len(ecols))

    # ---- Coverage ----
    put(cov, 1, 1, "Coverage: the data behind the basket", bold=True, size=14)
    ccols = ["Index", "Symbol", "First date", "Last date", "Years", "Days per year", "Yearly sigma now", "Episodes",
             "Recovered", "Deepest fall"] + [f"Signals at {lvl(x)}" for x in HEADLINE_LEVELS] + ["Source"]
    head(cov, 3, ccols, 42)
    for i, (name, tick, info, src) in enumerate(zip(names, tickers, infos, sources)):
        vals = [(name, None), (tick, None), (info["first"].to_pydatetime(), "yyyy-mm-dd"),
                (info["last"].to_pydatetime(), "yyyy-mm-dd"), (info["years"], "0.0"), (info["per_year"], "0"),
                (info["sigma_now"], PCT), (info["episodes"], "0"), (info["recovered"], "0"), (info["deepest"], PCT)]
        vals += [(info["signals"][x], "0") for x in HEADLINE_LEVELS] + [(src, None)]
        for c, (v, fmt) in enumerate(vals, 1):
            put(cov, 4 + i, c, v, fmt, bold=c == 1)
    widths(cov, 20, 13, len(ccols))
    cov.column_dimensions["B"].width = 11
    cov.column_dimensions[get_column_letter(len(ccols))].width = 60

    # ---- Summary ----
    put(summary, 1, 1, "Basket Drawdown: does the sigma drawdown idea hold across indices?", bold=True, size=14)
    put(summary, 2, 1, "Historical results, not forecasts and not financial advice. Definitions are on the Guide tab.",
        italic=True)
    band(summary, 4, "WHAT WAS TESTED", 9)
    lines = [f"{n_idx} indices: {', '.join(names)}.",
             f"Data {min(i['first'] for i in infos):%Y-%m-%d} to {max(i['last'] for i in infos):%Y-%m-%d}. "
             "Falls are measured in each index's own yearly volatility (sigma). Equal weight per index; "
             "intervals resample calendar years because indices fall together."]
    for k, text in enumerate(lines):
        put(summary, 5 + k, 1, text, wrap=True)
        summary.merge_cells(start_row=5 + k, start_column=1, end_row=5 + k, end_column=9)
        summary.row_dimensions[5 + k].height = 30
    band(summary, 8, "QUESTION 1: IS BUYING AT THE LEVEL PROFITABLE, AND DOES IT BEAT ANY DAY?", 9)
    head(summary, 9, ["Level", "Result after", "Mean return", "Profitable?", "Any-day mean return", "Excess return",
                      "Interval", "Beats any day?", "Cases (years)"], 30)
    r = 10
    h1 = q1[q1["level"].isin(HEADLINE_LEVELS) & q1["result"].isin(HEADLINE_RESULTS)].sort_values(["result", "level"])
    for row in h1.to_dict("records"):
        vals = [(row["level"], SIGMA), (row["result"], '0"M"'), (row["mean_ret"], PCT), (row["verdict_ret"], None),
                (base_pooled[row["result"]], PCT), (row["mean_exc"], PCT),
                (ci_text({**row, "mean": row["mean_exc"], "low": row["low_exc"], "high": row["high_exc"]}), None),
                (row["verdict_exc"], None), (f"{row['cases_ret']} ({row['years_ret']})", None)]
        for c, (v, fmt) in enumerate(vals, 1):
            fill = verdict_fill(v) if c in (4, 8) else sign_fill(v) if c == 6 else None
            put(summary, r, c, v, fmt, bold=c in (1, 4, 8), fill=fill).alignment = Alignment(
                horizontal="center" if c in (4, 7, 8, 9) else "right")
        r += 1
    n_ok = int((h1["verdict_exc"] == "Beats any day").sum())
    n_bad = int((h1["verdict_exc"] == "Worse than any day").sum())
    put(summary, r, 1, f"Beats any day in {n_ok} of {len(h1)} headline cells, worse in {n_bad}, inconclusive in "
        f"{len(h1) - n_ok - n_bad}. Profitable means the mean return is above zero with the same checks.", italic=True)
    r += 2
    band(summary, r, "QUESTION 2: IS WAITING FOR A FURTHER DROP BETTER THAN BUYING AT THE SIGNAL?", 9)
    r += 1
    n_w = int((hq["verdict"] == "Waiting wins").sum())
    n_l = int((hq["verdict"] == "Waiting loses").sum())
    put(summary, r, 1, f"Of {len(hq)} headline combinations: waiting wins in {n_w}, waiting loses in {n_l}, "
        f"inconclusive in {len(hq) - n_w - n_l} (false discovery rate {FDR:.0%}, sign must hold leaving out any index "
        "or year and in both halves).", bold=True)
    summary.merge_cells(start_row=r, start_column=1, end_row=r, end_column=9)
    summary.cell(r, 1).alignment = Alignment(wrap_text=True, vertical="top")
    summary.row_dimensions[r].height = 30
    r += 1
    head(summary, r, ["Level", "Result after", "Combinations", "Waiting wins", "Waiting loses", "Inconclusive",
                      "Average value of waiting", "Share of cases waiting won", "Drop arrived"], 30)
    r += 1
    for R in HEADLINE_RESULTS:
        for lv in HEADLINE_LEVELS:
            g = hq[(hq["result"] == R) & (hq["level"] == lv)]
            vals = [(lv, SIGMA), (R, '0"M"'), (len(g), "0"), (int((g["verdict"] == "Waiting wins").sum()), "0"),
                    (int((g["verdict"] == "Waiting loses").sum()), "0"),
                    (int(g["verdict"].isin(["Inconclusive", "Too few years"]).sum()), "0"),
                    (float(g["mean"].mean()), PCT), (float(g["win_pooled"].mean()), "0%"),
                    (float(g["arrived_pooled"].mean()), "0%")]
            for c, (v, fmt) in enumerate(vals, 1):
                put(summary, r, c, v, fmt, bold=c == 1, fill=sign_fill(v) if c == 7 else None)
            r += 1
    r += 1
    best = hq.sort_values("mean", ascending=False).head(5)
    worst = hq.sort_values("mean").head(5)
    for title, g in (("HIGHEST VALUE OF WAITING (headline grid)", best), ("LOWEST VALUE OF WAITING (headline grid)", worst)):
        band(summary, r, title, 9)
        head(summary, r + 1, ["Level", "Further drop", "Longest wait", "Result after", "Mean value", "Interval",
                              "Verdict", "q-value", "Cases (years)"], 30)
        r += 2
        for row in g.to_dict("records"):
            vals = [(row["level"], SIGMA), (row["drop"], SIGMA), (row["wait"], '0"M"'), (row["result"], '0"M"'),
                    (row["mean"], PCT), (ci_text(row), None), (row["verdict"], None), (row["q"], "0.000"),
                    (f"{row['cases']} ({row['years']})", None)]
            for c, (v, fmt) in enumerate(vals, 1):
                put(summary, r, c, v, fmt, fill=verdict_fill(v) if c == 7 else sign_fill(v) if c == 5 else None
                    ).alignment = Alignment(horizontal="center" if c in (6, 7, 9) else "right")
            r += 1
        r += 1
    band(summary, r, "READ THIS FIRST", 9)
    for k, text in enumerate(notes):
        put(summary, r + 1 + k, 1, text, wrap=True)
        summary.merge_cells(start_row=r + 1 + k, start_column=1, end_row=r + 1 + k, end_column=9)
        summary.row_dimensions[r + 1 + k].height = 42
    widths(summary, 14, 17, 9)
    summary.column_dimensions["G"].width = 22

    # ---- Guide ----
    put(guide, 1, 1, "Guide", bold=True, size=14)
    items = [
        ("Sigma", "Yearly volatility = standard deviation of daily log returns over the last "
                  + (f"{VOL_WINDOW_YEARS:g} year(s)" if VOL_WINDOW_YEARS > 0 else "all data so far")
                  + (" up to the day of the test" if SIGMA_AT == "signal" else
                     " up to the day of the all-time high that started the fall")
                  + ", times the square root of the observations per year. No look-ahead. A level of 1.0 "
                  "is a fall of one yearly sigma; % fall = 1 - exp(-level x sigma)."),
        ("Signal", "First daily close where ln(peak / close) is at least the level times sigma, once per fall from "
                   "an all-time high. No signals until 252 daily returns exist."),
        ("Further drop", "A fall from the signal close of the further drop times sigma on the signal day (a log move)."),
        ("Buy at the signal", "Invest at the signal close and measure the return the result period later."),
        ("Any-day mean return", "The average return from buying on every day (with enough history) over the same "
                                "result period. The excess return is the signal return minus this."),
        ("Wait for a drop", "Buy at the first close at or below the further drop; if it does not arrive within the "
                            "longest wait, buy when the wait ends. Cash earns the assumed rate meanwhile."),
        ("Value of waiting", "Return if waiting minus return if buying at the signal, same end date."),
        ("Pooling", "Each index's own mean is calculated first, then the means are averaged, so every index counts "
                    "the same however many signals it has."),
        ("Intervals", f"Cluster bootstrap: calendar years of the signal are resampled with replacement ({BOOTSTRAP} "
                      f"repeats), because a crash hits many indices at once. Interval = {CONFIDENCE:.0%} percentile."),
        ("q-value", f"p-value adjusted for the number of rows tested (Benjamini-Hochberg). A row needs q below {FDR}."),
        ("Verdicts", "Supported or Waiting wins / Beats any day / Profitable: mean above zero, interval above zero, "
                     "q below the limit, and the mean stays above zero leaving out any one index, any one year, and "
                     "in both the early and the late half of the years. The negative verdicts mirror this. "
                     f"Anything else is Inconclusive; fewer than {MIN_YEARS} signal years is Too few years."),
        ("Headline grid", "The levels, further drops and result periods in the settings, fixed before looking at "
                          "results. Explore shows everything else without verdicts."),
        ("Limits", "Price indices exclude dividends; surviving indices flatter results; falls that have not "
                   "recovered are included in signals but results need a completed result period; daily closes only; "
                   "no costs or taxes. Past results are not forecasts.")]
    for r, (a, b) in enumerate(items + notes_info(sources), 3):
        put(guide, r, 1, a, bold=True).alignment = Alignment(vertical="top")
        put(guide, r, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
    guide.column_dimensions["A"].width = 22
    guide.column_dimensions["B"].width = 100

    # ---- Data ----
    head(datab, 1, ["Index", "Level", "Result after", "Signal date", "Return", "Excess return", "Positive"])
    for r, row in enumerate(buy.sort_values(["ii", "level", "result", "date"]).itertuples(), 2):
        for c, (v, fmt) in enumerate([(names[row.ii], None), (row.level, SIGMA), (row.result, "0"),
                                      (row.date.to_pydatetime(), "yyyy-mm-dd"), (row.ret, PCT), (row.excess, PCT),
                                      (int(row.positive), "0")], 1):
            put(datab, r, c, v, fmt, color="0000FF" if c > 4 else "000000")
    datab.freeze_panes = "A2"
    datab.auto_filter.ref = f"A1:G{len(buy) + 1}"
    widths(datab, 18, 13, 7)
    head(dataw, 1, ["Index", "Level", "Further drop", "Longest wait", "Result after", "Signal year", "Value of waiting",
                    "Drop arrived"])
    hw = wait[head_mask].sort_values(["ii", "level", "drop", "wait", "result", "year"])
    for r, row in enumerate(hw.itertuples(), 2):
        for c, (v, fmt) in enumerate([(names[row.ii], None), (row.level, SIGMA), (row.drop, SIGMA), (row.wait, "0"),
                                      (row.result, "0"), (row.year, "0"), (row.diff, PCT), (int(row.arrived), "0")], 1):
            put(dataw, r, c, v, fmt, color="0000FF" if c > 6 else "000000")
    dataw.freeze_panes = "A2"
    dataw.auto_filter.ref = f"A1:H{len(hw) + 1}"
    widths(dataw, 18, 13, 8)

    for ws in wb.worksheets:
        ws.page_setup.orientation = "landscape"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToHeight = 0
    wb.save(out)
    print(f"Saved {out}")
    return q1, hq, expl


def notes_info(sources):
    return [("Run date", f"{dt.date.today():%Y-%m-%d}"), ("Data sources", "; ".join(sorted(set(sources))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", help="comma separated symbols to use instead of the basket")
    ap.add_argument("--csv-dir", help="folder with <symbol>.csv files (Date + 'Adj Close' or 'Close') instead of Yahoo")
    ap.add_argument("--out", help="output .xlsx name (saved in results/) or a path with folders")
    a = ap.parse_args()
    if SIGMA_AT not in ("signal", "peak") or VOL_WINDOW_YEARS < 0:
        raise SystemExit('SIGMA_AT must be "signal" or "peak" and VOL_WINDOW_YEARS 0 or more.')
    for lst, label in ((HEADLINE_LEVELS, LEVELS), (HEADLINE_DROPS, FURTHER_DROPS)):
        if not all(any(abs(x - y) < 1e-9 for y in label) for x in lst):
            raise SystemExit("HEADLINE_LEVELS and HEADLINE_DROPS must be in LEVELS and FURTHER_DROPS.")
    if not all(r in RESULT_MONTHS for r in HEADLINE_RESULTS):
        raise SystemExit("HEADLINE_RESULTS must be in RESULT_MONTHS.")
    basket = dict(INDICES)
    if a.tickers:
        wanted = [t.strip() for t in a.tickers.split(",") if t.strip()]
        inv = {v: k for k, v in INDICES.items()}
        basket = {inv.get(t, t): t for t in wanted}
    names, tickers, infos, sources = [], [], [], []
    buy_rows, wait_rows, bases = [], [], []
    for name, tick in basket.items():
        try:
            csv = None
            if a.csv_dir:
                csv = Path(a.csv_dir) / f"{tick}.csv"
                if not csv.exists():
                    print(f"{name}: no file {csv}, skipped")
                    continue
            series, src = load_prices(tick, str(csv) if csv else None)
        except SystemExit as e:
            print(f"{name}: skipped ({e})")
            continue
        i = len(names)
        buy, wait, base, info = index_cases(series.index, series.values)
        names.append(name)
        tickers.append(tick)
        infos.append(info)
        sources.append(src)
        bases.append(base)
        buy_rows += [(i, *r) for r in buy]
        wait_rows += [(i, *r) for r in wait]
        print(f"{name}: {info['years']:.0f} years, {info['episodes']} falls, {len(buy)} signals")
    if not names:
        raise SystemExit("No index data loaded.")
    buy_df = pd.DataFrame(buy_rows, columns=["ii", "level", "result", "year", "date", "ret", "excess", "positive"])
    wait_df = pd.DataFrame(wait_rows, columns=["ii", "level", "result", "wait", "year", "diff", "arrived"])
    # one row per further drop: the engine returns arrays per signal; expand them
    wait_df = expand(wait_df)
    notes = [
        "Price indices exclude dividends, so every return here is lower than the total return; the comparison "
        "between strategies is less affected. Indices that exist today are the survivors, which flatters results.",
        "Indices fall together, so the number of independent episodes is the number of signal years, not the number "
        "of cases. Check the Years column: a verdict on a handful of years is weak whatever the case count.",
        "A verdict of Inconclusive is not evidence that waiting or buying does not work; there may simply not be "
        "enough history to tell."]
    if len(names) < 3:
        notes.insert(0, f"Only {len(names)} index loaded: this is not a basket. Pooling and the leave-one-index-out "
                        "check have little meaning.")
    out = Path(a.out or "basket_drawdown_sigma.xlsx")
    if out.parent == Path("."):
        out = Path(__file__).resolve().parent / "results" / out
    out.parent.mkdir(parents=True, exist_ok=True)
    write_workbook(out, names, tickers, infos, buy_df, wait_df, bases, sources, notes)


def expand(wait_df):
    """index_cases stores the value of waiting for every further drop as an array; make one row per drop."""
    drops = np.array(FURTHER_DROPS)
    n = len(wait_df)
    diff = np.concatenate(wait_df["diff"].to_numpy()) if n else np.array([])
    arr = np.concatenate(wait_df["arrived"].to_numpy()) if n else np.array([])
    rep = np.repeat(np.arange(n), len(drops))
    out = wait_df.iloc[rep].reset_index(drop=True)
    out["diff"], out["arrived"] = diff, arr
    out["drop"] = np.tile(drops, n)
    return out


if __name__ == "__main__":
    main()
