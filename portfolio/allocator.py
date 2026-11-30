import yfinance as yf
import pandas as pd


# ==================================================================
# USER CONFIGURATION
# ==================================================================

TOTAL_CAPITAL = 34500

# Currency of TOTAL_CAPITAL: "CAD" or "USD"
CAPITAL_CURRENCY = "CAD"

TICKERS = ["ANT", "COPX", "NVDA", "URA"]

# Set to None for equal weighting
WEIGHTS = None  # [30, 20, 30, 20]

ALLOW_FRACTIONAL = False

# Yahoo Finance CAD -> USD exchange rate
FX_TICKER = "CADUSD=X"

# ==================================================================


def get_cad_usd_rate():
    """
    Retrieve the latest CAD -> USD exchange rate from Yahoo Finance.

    Example:
        1 CAD = 0.72 USD
    """

    fx = yf.Ticker(FX_TICKER)
    hist = fx.history(period="5d")

    if hist.empty:
        raise ValueError("Could not retrieve CAD/USD exchange rate.")

    return float(hist["Close"].iloc[-1])


def portfolio_shares(
    tickers,
    total_capital,
    capital_currency="USD",
    weights=None,
    allow_fractional=False,
):
    capital_currency = capital_currency.upper()

    if capital_currency not in ["CAD", "USD"]:
        raise ValueError("CAPITAL_CURRENCY must be 'CAD' or 'USD'.")

    # --------------------------------------------------------------
    # CURRENCY CONVERSION
    # --------------------------------------------------------------

    if capital_currency == "CAD":

        cad_usd_rate = get_cad_usd_rate()
        total_capital_usd = total_capital * cad_usd_rate

        print("\nCurrency Conversion")
        print(f"CAD Capital       : C${total_capital:,.2f}")
        print(f"CAD/USD Rate      : {cad_usd_rate:.6f}")
        print(f"USD Capital       : US${total_capital_usd:,.2f}")

    else:

        cad_usd_rate = None
        total_capital_usd = total_capital

        print("\nCurrency")
        print(f"USD Capital       : US${total_capital_usd:,.2f}")
        print("FX Conversion     : Not required")

    # --------------------------------------------------------------
    # PORTFOLIO ALLOCATION
    # --------------------------------------------------------------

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

        allocation = total_capital_usd * weight / 100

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
                "Price USD": round(price, 2),
                "Allocation USD": round(allocation, 2),
                "Shares": round(shares, 4),
                "Invested USD": round(invested, 2),
                "Cash Left USD": round(cash_left, 2),
            }
        )

    df = pd.DataFrame(results)

    total_invested = df["Invested USD"].sum()
    cash_remaining = df["Cash Left USD"].sum()

    print("\nPortfolio Allocation")
    print(df.to_string(index=False))

    print(f"\nTotal Invested    : US${total_invested:,.2f}")
    print(f"Cash Remaining    : US${cash_remaining:,.2f}")

    # --------------------------------------------------------------
    # SHOW REMAINING CASH IN CAD IF INPUT WAS CAD
    # --------------------------------------------------------------

    if capital_currency == "CAD":
        cash_remaining_cad = cash_remaining / cad_usd_rate

        print(f"Cash Remaining CAD: C${cash_remaining_cad:,.2f}")

    return df


if __name__ == "__main__":
    portfolio_shares(
        tickers=TICKERS,
        total_capital=TOTAL_CAPITAL,
        capital_currency=CAPITAL_CURRENCY,
        weights=WEIGHTS,
        allow_fractional=ALLOW_FRACTIONAL,
    )