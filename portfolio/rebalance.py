import yfinance as yf
import pandas as pd


# ==================================================================
# USER CONFIGURATION
# ==================================================================

PORTFOLIO_CURRENCY = "CAD"
CASH_AVAILABLE = 38         # Cash available in portfolio currency
TRADE_MODE = "BOTH"         # BUY, SELL, BOTH       

CURRENT_HOLDINGS = {        # Number of shares
    "ANT": 67,
    "COPX": 91,
    "NVDA": 57,
    "URA": 192,
}

TARGET_WEIGHTS = {          # Target weights in percentages
    "ANT": 25,
    "COPX": 25,
    "NVDA": 25,
    "URA": 25,
}

ALLOW_FRACTIONAL = False


# ==================================================================
# CONFIGURATION NOTES
# ==================================================================

# PORTFOLIO_CURRENCY
# "CAD" = CASH_AVAILABLE is entered in Canadian dollars.
# "USD" = CASH_AVAILABLE is entered in U.S. dollars.
#
# If CAD is selected, the current CAD/USD exchange rate is
# automatically retrieved from Yahoo Finance.


# CASH_AVAILABLE
# Current cash balance in PORTFOLIO_CURRENCY.
#
# Cash can be positive, zero, or negative.
#
# Examples:
#
#   CASH_AVAILABLE = 5000
#       C$5,000 available if PORTFOLIO_CURRENCY = "CAD"
#
#   CASH_AVAILABLE = 0
#       No cash balance.
#
#   CASH_AVAILABLE = -3154.99
#       Negative cash balance of C$3,154.99 if currency is CAD.
#
# Negative cash is included when calculating net account value:
#
#   Net Account Value = Holdings Value + Cash Balance
#
# Therefore, when cash is negative, portfolio security weights
# can add to more than 100%.


# TRADE_MODE
#
# "BUY"
#     Buy only.
#     Existing positions will not be sold.
#     Positive available cash is allocated toward underweight
#     positions.
#
# "SELL"
#     Sell only.
#     Existing positions will not be increased.
#     Overweight positions are reduced toward their targets.
#
# "BOTH"
#     Full portfolio rebalance.
#     The program can both buy underweight positions and sell
#     overweight positions.


# CURRENT_HOLDINGS
# Number of shares currently owned for each security.
#
# Example:
#
# CURRENT_HOLDINGS = {
#     "NVDA": 57,
#     "URA": 192,
# }


# TARGET_WEIGHTS
# Desired percentage allocation for each security.
#
# The percentages must sum to 100.
#
# Example:
#
# TARGET_WEIGHTS = {
#     "NVDA": 25,
#     "ANT": 25,
#     "COPX": 25,
#     "URA": 25,
# }


# ALLOW_FRACTIONAL
#
# False = use whole shares only.
# True  = fractional shares are permitted.


# ==================================================================
# PROGRAM SETTINGS
# ==================================================================

FRACTIONAL_DECIMALS = 4
FX_TICKER = "CADUSD=X"


# ==================================================================
# MARKET DATA
# ==================================================================


def get_latest_price(ticker):
    """
    Retrieve latest available market price from Yahoo Finance.
    """

    stock = yf.Ticker(ticker)
    hist = stock.history(period="5d")

    if hist.empty:
        raise ValueError(
            f"Could not retrieve price for {ticker}"
        )

    return float(hist["Close"].iloc[-1])


def get_cad_usd_rate():
    """
    Retrieve latest CAD -> USD exchange rate.

    Example:
        1 CAD = 0.70 USD
    """

    fx = yf.Ticker(FX_TICKER)
    hist = fx.history(period="5d")

    if hist.empty:
        raise ValueError(
            "Could not retrieve CAD/USD exchange rate."
        )

    return float(hist["Close"].iloc[-1])


# ==================================================================
# REBALANCE
# ==================================================================


def rebalance_portfolio(
    current_holdings,
    target_weights,
    cash_available=0,
    portfolio_currency="USD",
    trade_mode="BOTH",
    allow_fractional=False,
):

    portfolio_currency = portfolio_currency.upper()
    trade_mode = trade_mode.upper()

    # --------------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------------

    if portfolio_currency not in ["CAD", "USD"]:
        raise ValueError(
            "PORTFOLIO_CURRENCY must be 'CAD' or 'USD'."
        )

    if trade_mode not in ["BUY", "SELL", "BOTH"]:
        raise ValueError(
            "TRADE_MODE must be 'BUY', 'SELL', or 'BOTH'."
        )

    if abs(sum(target_weights.values()) - 100) > 0.001:
        raise ValueError(
            "Target weights must sum to 100."
        )

    tickers = sorted(
        set(current_holdings.keys())
        | set(target_weights.keys())
    )

    # --------------------------------------------------------------
    # FX CONVERSION
    # --------------------------------------------------------------

    if portfolio_currency == "CAD":

        cad_usd_rate = get_cad_usd_rate()

        cash_available_usd = (
            cash_available * cad_usd_rate
        )

        print("\n" + "=" * 80)
        print("CURRENCY")
        print("=" * 80)

        print(
            f"CAD/USD Rate       : "
            f"1 CAD = {cad_usd_rate:.6f} USD"
        )

        print(
            f"Cash Balance CAD   : "
            f"C${cash_available:,.2f}"
        )

        print(
            f"Cash Balance USD   : "
            f"US${cash_available_usd:,.2f}"
        )

    else:

        cad_usd_rate = None
        cash_available_usd = cash_available

        print("\n" + "=" * 80)
        print("CURRENCY")
        print("=" * 80)

        print("Portfolio Currency : USD")
        print("FX Conversion      : Not required")

        print(
            f"Cash Balance USD   : "
            f"US${cash_available_usd:,.2f}"
        )

    print(f"Trade Mode         : {trade_mode}")

    # --------------------------------------------------------------
    # MARKET PRICES
    # --------------------------------------------------------------

    print("\nRetrieving current market prices...")

    prices = {}

    for ticker in tickers:
        prices[ticker] = get_latest_price(ticker)

    # --------------------------------------------------------------
    # CURRENT HOLDINGS VALUE
    # --------------------------------------------------------------

    current_values = {}

    for ticker in tickers:

        shares = current_holdings.get(ticker, 0)

        current_values[ticker] = (
            shares * prices[ticker]
        )

    holdings_value_usd = sum(
        current_values.values()
    )

    # --------------------------------------------------------------
    # NET ACCOUNT VALUE
    #
    # Holdings + cash
    #
    # Cash can be NEGATIVE.
    # --------------------------------------------------------------

    net_account_value_usd = (
        holdings_value_usd
        + cash_available_usd
    )

    if net_account_value_usd <= 0:
        raise ValueError(
            "Net account value must be greater than zero."
        )

    # --------------------------------------------------------------
    # TARGET VALUES
    # --------------------------------------------------------------

    target_values = {}
    target_shares_exact = {}

    for ticker in tickers:

        target_weight = target_weights.get(
            ticker,
            0
        )

        target_values[ticker] = (
            net_account_value_usd
            * target_weight
            / 100
        )

        target_shares_exact[ticker] = (
            target_values[ticker]
            / prices[ticker]
        )

    # --------------------------------------------------------------
    # INITIAL TARGET SHARES
    # --------------------------------------------------------------

    final_shares = {}

    for ticker in tickers:

        current_shares = current_holdings.get(
            ticker,
            0
        )

        exact_target = target_shares_exact[ticker]

        if allow_fractional:

            desired_shares = round(
                exact_target,
                FRACTIONAL_DECIMALS
            )

        else:

            desired_shares = round(
                exact_target
            )

        # ----------------------------------------------------------
        # TRADE MODE
        # ----------------------------------------------------------

        if trade_mode == "BOTH":

            final_shares[ticker] = (
                desired_shares
            )

        elif trade_mode == "BUY":

            # Never sell
            final_shares[ticker] = max(
                current_shares,
                desired_shares
            )

        elif trade_mode == "SELL":

            # Never buy
            final_shares[ticker] = min(
                current_shares,
                desired_shares
            )

    # --------------------------------------------------------------
    # BUY MODE CASH CONSTRAINT
    #
    # BUY mode can only use POSITIVE available cash.
    # A negative cash balance means there is no cash available
    # for additional purchases.
    # --------------------------------------------------------------

    if trade_mode == "BUY":

        spendable_cash_usd = max(
            cash_available_usd,
            0
        )

        proposed_cost = 0

        for ticker in tickers:

            shares_to_buy = (
                final_shares[ticker]
                - current_holdings.get(ticker, 0)
            )

            if shares_to_buy > 0:

                proposed_cost += (
                    shares_to_buy
                    * prices[ticker]
                )

        # ----------------------------------------------------------
        # NOT ENOUGH CASH
        # ----------------------------------------------------------

        if proposed_cost > spendable_cash_usd:

            final_shares = {
                ticker:
                    current_holdings.get(ticker, 0)
                for ticker in tickers
            }

            remaining_cash = spendable_cash_usd

            # ------------------------------------------------------
            # FRACTIONAL SHARES
            # ------------------------------------------------------

            if allow_fractional:

                while remaining_cash > 0.01:

                    best_ticker = None
                    largest_shortfall = 0

                    for ticker in tickers:

                        position_value = (
                            final_shares[ticker]
                            * prices[ticker]
                        )

                        shortfall = (
                            target_values[ticker]
                            - position_value
                        )

                        if shortfall > largest_shortfall:

                            best_ticker = ticker
                            largest_shortfall = shortfall

                    if best_ticker is None:
                        break

                    amount_to_invest = min(
                        largest_shortfall,
                        remaining_cash
                    )

                    shares_to_add = (
                        amount_to_invest
                        / prices[best_ticker]
                    )

                    shares_to_add = round(
                        shares_to_add,
                        FRACTIONAL_DECIMALS
                    )

                    if shares_to_add <= 0:
                        break

                    cost = (
                        shares_to_add
                        * prices[best_ticker]
                    )

                    if cost > remaining_cash:
                        break

                    final_shares[
                        best_ticker
                    ] += shares_to_add

                    remaining_cash -= cost

            # ------------------------------------------------------
            # WHOLE SHARES
            # ------------------------------------------------------

            else:

                while True:

                    best_ticker = None
                    largest_shortfall = 0

                    for ticker in tickers:

                        position_value = (
                            final_shares[ticker]
                            * prices[ticker]
                        )

                        shortfall = (
                            target_values[ticker]
                            - position_value
                        )

                        if (
                            shortfall > largest_shortfall
                            and
                            prices[ticker] <= remaining_cash
                        ):

                            best_ticker = ticker
                            largest_shortfall = shortfall

                    if best_ticker is None:
                        break

                    final_shares[
                        best_ticker
                    ] += 1

                    remaining_cash -= (
                        prices[best_ticker]
                    )

    # --------------------------------------------------------------
    # BUILD RESULTS
    # --------------------------------------------------------------

    results = []

    for ticker in tickers:

        current_shares = current_holdings.get(
            ticker,
            0
        )

        price = prices[ticker]

        current_value = current_values[ticker]

        # IMPORTANT:
        # Weight uses NET ACCOUNT VALUE.
        current_weight = (
            current_value
            / net_account_value_usd
            * 100
        )

        target_weight = target_weights.get(
            ticker,
            0
        )

        target_value = target_values[ticker]

        shares_change = (
            final_shares[ticker]
            - current_shares
        )

        signed_trade_value = (
            shares_change
            * price
        )

        # ----------------------------------------------------------
        # ACTION
        # ----------------------------------------------------------

        if shares_change > 0:
            action = "BUY"

        elif shares_change < 0:
            action = "SELL"

        else:
            action = "HOLD"

        # ----------------------------------------------------------
        # FINAL POSITION
        # ----------------------------------------------------------

        final_value = (
            final_shares[ticker]
            * price
        )

        final_weight = (
            final_value
            / net_account_value_usd
            * 100
        )

        results.append(
            {
                "Ticker":
                    ticker,

                "Price USD":
                    round(price, 2),

                "Current Shares":
                    current_shares,

                "Current Value USD":
                    round(current_value, 2),

                "Current Weight %":
                    round(current_weight, 2),

                "Target Weight %":
                    round(target_weight, 2),

                "Target Value USD":
                    round(target_value, 2),

                "Action":
                    action,

                "Shares Change":
                    round(
                        shares_change,
                        FRACTIONAL_DECIMALS
                    ),

                "Trade Value USD":
                    round(
                        abs(signed_trade_value),
                        2
                    ),

                "Final Shares":
                    round(
                        final_shares[ticker],
                        FRACTIONAL_DECIMALS
                    ),

                "Final Value USD":
                    round(final_value, 2),

                "Final Weight %":
                    round(final_weight, 2),
            }
        )

    # --------------------------------------------------------------
    # DATAFRAME
    # --------------------------------------------------------------

    df = pd.DataFrame(results)

    # --------------------------------------------------------------
    # TRADING TOTALS
    # --------------------------------------------------------------

    total_buys = sum(
        row["Trade Value USD"]
        for row in results
        if row["Action"] == "BUY"
    )

    total_sells = sum(
        row["Trade Value USD"]
        for row in results
        if row["Action"] == "SELL"
    )

    final_cash_usd = (
        cash_available_usd
        + total_sells
        - total_buys
    )

    # --------------------------------------------------------------
    # CURRENT PORTFOLIO
    # --------------------------------------------------------------

    print("\n")
    print("=" * 105)
    print("CURRENT PORTFOLIO")
    print("=" * 105)

    print(
        df[
            [
                "Ticker",
                "Price USD",
                "Current Shares",
                "Current Value USD",
                "Current Weight %",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------
    # ACCOUNT TOTALS
    # --------------------------------------------------------------

    print(
        f"\nGross Holdings USD : "
        f"US${holdings_value_usd:,.2f}"
    )

    print(
        f"Cash Balance USD   : "
        f"US${cash_available_usd:,.2f}"
    )

    print(
        f"Net Account USD    : "
        f"US${net_account_value_usd:,.2f}"
    )

    print(
        f"Gross Exposure     : "
        f"{holdings_value_usd / net_account_value_usd * 100:.2f}%"
    )

    # --------------------------------------------------------------
    # CAD VALUES
    # --------------------------------------------------------------

    if portfolio_currency == "CAD":

        holdings_value_cad = (
            holdings_value_usd
            / cad_usd_rate
        )

        net_account_value_cad = (
            net_account_value_usd
            / cad_usd_rate
        )

        print(
            f"\nGross Holdings CAD : "
            f"C${holdings_value_cad:,.2f}"
        )

        print(
            f"Cash Balance CAD   : "
            f"C${cash_available:,.2f}"
        )

        print(
            f"Net Account CAD    : "
            f"C${net_account_value_cad:,.2f}"
        )

    # --------------------------------------------------------------
    # TRADES
    # --------------------------------------------------------------

    print("\n")
    print("=" * 105)
    print(
        f"REBALANCING TRADES - {trade_mode} MODE"
    )
    print("=" * 105)

    print(
        df[
            [
                "Ticker",
                "Current Weight %",
                "Target Weight %",
                "Action",
                "Shares Change",
                "Trade Value USD",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------
    # FINAL PORTFOLIO
    # --------------------------------------------------------------

    print("\n")
    print("=" * 105)
    print("PORTFOLIO AFTER REBALANCING")
    print("=" * 105)

    print(
        df[
            [
                "Ticker",
                "Final Shares",
                "Final Value USD",
                "Target Weight %",
                "Final Weight %",
            ]
        ].to_string(index=False)
    )

    print(
        f"\nTotal Buys USD     : "
        f"US${total_buys:,.2f}"
    )

    print(
        f"Total Sells USD    : "
        f"US${total_sells:,.2f}"
    )

    print(
        f"Final Cash USD     : "
        f"US${final_cash_usd:,.2f}"
    )

    # --------------------------------------------------------------
    # FINAL CASH CAD
    # --------------------------------------------------------------

    if portfolio_currency == "CAD":

        final_cash_cad = (
            final_cash_usd
            / cad_usd_rate
        )

        print(
            f"Final Cash CAD     : "
            f"C${final_cash_cad:,.2f}"
        )

    # --------------------------------------------------------------
    # CHECK FINAL ACCOUNT VALUE
    # --------------------------------------------------------------

    final_holdings_usd = sum(
        row["Final Value USD"]
        for row in results
    )

    final_account_usd = (
        final_holdings_usd
        + final_cash_usd
    )

    print(
        f"\nFinal Account USD  : "
        f"US${final_account_usd:,.2f}"
    )

    return df


# ==================================================================
# RUN PROGRAM
# ==================================================================

if __name__ == "__main__":

    rebalance_portfolio(
        current_holdings=CURRENT_HOLDINGS,
        target_weights=TARGET_WEIGHTS,
        cash_available=CASH_AVAILABLE,
        portfolio_currency=PORTFOLIO_CURRENCY,
        trade_mode=TRADE_MODE,
        allow_fractional=ALLOW_FRACTIONAL,
    )