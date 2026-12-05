"""
Daily price loading, shared by risk_distribution.py and after_drawdown.py.
"""
import pandas as pd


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
