import yfinance as yf
import pandas as pd


# ==================================================================
# USER CONFIGURATION
# ==================================================================

TOTAL_CAPITAL = 40000

TICKERS = ["NVDA", "ANT", "COPX", "URA"]

# Set to None for equal weighting
WEIGHTS = None # [30, 20, 30, 20]

ALLOW_FRACTIONAL = False

# ==================================================================

def portfolio_shares(
    tickers,
    total_capital,
    weights=None,
    allow_fractional=False,
):
    n = len(tickers)

    if weights is None:
        weights = [100 / n] * n

    if abs(sum(weights) - 100) > 0.001:
        raise ValueError("Weights must sum to 100.")

    results = []

    for ticker, weight in zip(tickers, weights):

        stock = yf.Ticker(ticker)
        hist = stock.history(period="5d")

        if hist.empty:
            raise ValueError(f"Could not retrieve data for {ticker}")

        price = float(hist["Close"].iloc[-1])

        allocation = total_capital * weight / 100

        if allow_fractional:
            shares = allocation / price
            invested = shares * price
            cash_left = 0
        else:
            shares = int(allocation // price)
            invested = shares * price
            cash_left = allocation - invested

        results.append(
            {
                "Ticker": ticker,
                "Weight %": round(weight, 2),
                "Price": round(price, 2),
                "Allocation": round(allocation, 2),
                "Shares": round(shares, 4),
                "Invested": round(invested, 2),
                "Cash Left": round(cash_left, 2),
            }
        )

    df = pd.DataFrame(results)

    print("\nPortfolio Allocation")
    print(df.to_string(index=False))

    print(f"\nTotal Invested : ${df['Invested'].sum():,.2f}")
    print(f"Cash Remaining : ${df['Cash Left'].sum():,.2f}")

    return df


if __name__ == "__main__":
    portfolio_shares(
        tickers=TICKERS,
        total_capital=TOTAL_CAPITAL,
        weights=WEIGHTS,
        allow_fractional=ALLOW_FRACTIONAL,
    )