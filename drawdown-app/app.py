from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


APP_DIRECTORY = Path(__file__).resolve().parent
BUNDLED_DATASETS = {
    "S&P 500 monthly": APP_DIRECTORY / "data" / "sp500-monthly.csv",
    "Bitcoin weekly": APP_DIRECTORY / "data" / "btc-weekly.csv",
}
DRAWDOWN_COLUMNS = [
    "Status",
    "Peak",
    "Trough",
    "Recovery",
    "Drawdown (%)",
    "Decline (days)",
    "Recovery (days)",
    "Duration (days)",
]


if not st.session_state.get("_market_analysis_suite"):
    st.set_page_config(
        page_title="Drawdown Analysis",
        page_icon="📉",
        layout="wide",
    )


def persist_suite_preferences() -> None:
    if not st.session_state.get("_market_analysis_suite"):
        return

    preferences = dict(
        st.session_state.get("_suite_saved_preferences", {})
    )
    ticker_key = "drawdown_ticker"
    if ticker_key in st.session_state:
        shared_ticker = st.session_state[ticker_key].strip().upper()
        st.session_state[ticker_key] = shared_ticker
        if shared_ticker:
            st.session_state["_suite_shared_ticker"] = shared_ticker
    search_key = "drawdown_search_ticker"
    search_label_key = "drawdown_search_ticker_label"
    if search_key in st.session_state:
        search_value = st.session_state[search_key]
        selected_label = st.session_state.get(search_label_key, "")
        if selected_label and search_value == selected_label:
            search_value = ""
            st.session_state[search_key] = search_value
            st.session_state[search_label_key] = ""
        st.session_state["_suite_ticker_search"] = search_value
    if search_label_key in st.session_state:
        st.session_state["_suite_ticker_search_label"] = st.session_state[
            search_label_key
        ]
    for key in st.session_state:
        if key.startswith("drawdown_"):
            preferences[key] = st.session_state[key]
    st.session_state["_suite_saved_preferences"] = preferences


@st.cache_data(ttl=3600, show_spinner=False)
def search_tickers(query: str) -> list[dict[str, str]]:
    quotes = yf.Search(
        query,
        max_results=8,
        news_count=0,
        lists_count=0,
        include_cb=False,
    ).quotes
    matches = []
    for quote in quotes:
        symbol = quote.get("symbol")
        if not symbol:
            continue
        matches.append(
            {
                "symbol": str(symbol),
                "name": str(
                    quote.get("longname") or quote.get("shortname") or symbol
                ),
                "exchange": str(
                    quote.get("exchDisp") or quote.get("exchange") or ""
                ),
            }
        )
    return matches


def select_ticker_result(symbol: str) -> None:
    st.session_state["drawdown_ticker"] = symbol.upper()
    st.session_state["drawdown_search_ticker"] = ""
    st.session_state["drawdown_search_ticker_label"] = ""
    st.session_state["_suite_ticker_search"] = ""
    st.session_state["_suite_ticker_search_label"] = ""
    persist_suite_preferences()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_history(
    ticker_symbol: str, interval: str, data_window: str, adjust: bool
) -> pd.DataFrame:
    history = pd.DataFrame(
        yf.Ticker(ticker_symbol).history(
            period=data_window, interval=interval, auto_adjust=adjust
        )
    )
    if history.empty:
        return history
    dates = pd.DatetimeIndex(history.index)
    if dates.tz is not None:
        # Keep the exchange's local dates
        dates = dates.tz_localize(None)
    history.index = dates.rename("Date")
    return history[["Close"]].reset_index()


def load_csv(source: str | Path | BinaryIO) -> pd.DataFrame:
    try:
        return pd.read_csv(source)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read the selected CSV file: {exc}") from exc


def calculate_drawdowns(
    source: pd.DataFrame,
    date_column: str,
    price_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_columns = {date_column, price_column}.difference(source.columns)
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    prices = source[[date_column, price_column]].copy()
    prices[date_column] = pd.to_datetime(prices[date_column], errors="coerce")
    prices[price_column] = pd.to_numeric(prices[price_column], errors="coerce")
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[date_column, price_column]
    )
    prices = prices.loc[prices[price_column] > 0]
    prices = prices.sort_values(date_column).drop_duplicates(
        subset=[date_column], keep="last"
    )
    prices = prices.set_index(date_column)
    prices.index.name = "Date"

    if len(prices) < 2:
        raise ValueError("At least two valid, positive price observations are required.")

    prices["Peak"] = prices[price_column].cummax()
    prices["Drawdown"] = (prices[price_column] - prices["Peak"]) / prices[
        "Peak"
    ] * 100

    date_index = pd.DatetimeIndex(prices.index)
    values = prices["Drawdown"].to_numpy()
    drawdown_periods = []
    start: int | None = None

    def add_episode(first: int, recovery: int | None) -> None:
        # The peak is the observation just before the price fell below it.
        peak_date = date_index[first - 1]
        stop = len(values) if recovery is None else recovery
        trough = first + int(np.argmin(values[first:stop]))
        trough_date = date_index[trough]
        recovered = recovery is not None
        end_date = date_index[recovery] if recovered else date_index[-1]
        drawdown_periods.append(
            {
                "Status": "Recovered" if recovered else "Ongoing",
                "Peak": peak_date,
                "Trough": trough_date,
                "Recovery": end_date if recovered else pd.NaT,
                "Drawdown (%)": values[trough],
                "Decline (days)": (trough_date - peak_date).days,
                "Recovery (days)": (
                    (end_date - trough_date).days if recovered else np.nan
                ),
                # For an ongoing episode, this is the duration so far.
                "Duration (days)": (end_date - peak_date).days,
            }
        )

    for position, drawdown_value in enumerate(values):
        if start is None and drawdown_value < 0:
            start = position
        elif start is not None and drawdown_value >= 0:
            add_episode(start, position)
            start = None
    if start is not None:
        add_episode(start, None)

    episodes = pd.DataFrame(drawdown_periods, columns=DRAWDOWN_COLUMNS)
    return prices, episodes


def depth_thresholds(deepest_decline: float) -> list[int]:
    """Return 5%, then every 10-point step, up to the deepest decline (%)."""
    return [
        level for level in (5, *range(10, 100, 10)) if level <= deepest_decline
    ]


def summarize_thresholds(
    prices: pd.DataFrame, episodes: pd.DataFrame
) -> pd.DataFrame:
    """Show how often each drawdown depth was reached."""
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    records = []
    deepest_decline = -float(prices["Drawdown"].min())
    for threshold in depth_thresholds(deepest_decline):
        reached = episodes.loc[episodes["Drawdown (%)"] <= -threshold]
        recovered = reached.loc[reached["Status"] == "Recovered"]
        records.append(
            {
                "Decline ≥": f"{threshold}%",
                "Episodes": len(reached),
                "Years/episode": (
                    years / len(reached) if len(reached) else np.nan
                ),
                "Time this deep (%)": (
                    (prices["Drawdown"] <= -threshold).mean() * 100
                ),
                "Recovered": len(recovered),
                "Ongoing": len(reached) - len(recovered),
                "Decline days": recovered["Decline (days)"].median(),
                "Recovery days": recovered["Recovery (days)"].median(),
                "Total days": recovered["Duration (days)"].median(),
            }
        )
    return pd.DataFrame(records)


st.title("Drawdown Analysis")
st.write(
    "Analyze historical peak-to-trough declines for a bundled dataset, a "
    "Yahoo Finance ticker, or a CSV price series. "
    "An episode runs from a peak until price returns to that level."
)

with st.sidebar:
    st.header("Data")
    data_source = st.radio(
        "Source",
        ["Ticker", "Bundled dataset", "Upload CSV"],
        horizontal=True,
        key="drawdown_source",
        on_change=persist_suite_preferences,
    )
    uploaded_file = None
    csv_source = None
    ticker_symbol = ""
    if data_source == "Bundled dataset":
        dataset_name = st.selectbox(
            "Dataset",
            list(BUNDLED_DATASETS),
            key="drawdown_dataset",
            on_change=persist_suite_preferences,
        )
        csv_source = BUNDLED_DATASETS[dataset_name]
    elif data_source == "Ticker":
        ticker_query = st.text_input(
            "Search for ticker",
            placeholder="Type a ticker or company name",
            key="drawdown_search_ticker",
            live="500ms",
            on_change=persist_suite_preferences,
        ).strip()
        selected_label = st.session_state.get(
            "drawdown_search_ticker_label", ""
        )
        if ticker_query != selected_label and len(ticker_query) >= 2:
            try:
                with st.spinner("Searching Yahoo Finance..."):
                    ticker_matches = search_tickers(ticker_query)
            except Exception as exc:
                st.warning(
                    f"Yahoo Finance ticker search failed: {exc} "
                    "You can still enter a ticker manually."
                )
            else:
                if not ticker_matches:
                    st.caption("No Yahoo Finance matches found.")
                for match in ticker_matches:
                    symbol = match["symbol"]
                    st.button(
                        f'{symbol} | {match["name"]} | '
                        f'{match["exchange"] or "Unknown exchange"}',
                        key=f"_drawdown_ticker_result_{symbol}",
                        on_click=select_ticker_result,
                        args=(symbol,),
                        width="stretch",
                    )
        elif ticker_query != selected_label and ticker_query:
            st.caption("Enter at least two characters to search.")

        st.session_state.setdefault("drawdown_ticker", "BTC-USD")
        ticker_symbol = st.text_input(
            "Ticker",
            help="Examples: AAPL, MSFT, SPY, BTC-USD, or ^GSPC.",
            key="drawdown_ticker",
            on_change=persist_suite_preferences,
        ).strip().upper()
        interval = st.selectbox(
            "Interval",
            ["1d", "1wk", "1mo", "3mo"],
            key="drawdown_interval",
            on_change=persist_suite_preferences,
        )
        st.session_state.setdefault("drawdown_data_window", "max")
        data_window = st.selectbox(
            "Data window",
            ["1y", "2y", "5y", "10y", "ytd", "max"],
            key="drawdown_data_window",
            on_change=persist_suite_preferences,
        )
        st.session_state.setdefault("drawdown_adjust_prices", True)
        adjust_prices = st.checkbox(
            "Adjust for dividends",
            key="drawdown_adjust_prices",
            on_change=persist_suite_preferences,
            help="Use Yahoo Finance's adjusted closing prices.",
        )
    else:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        csv_source = uploaded_file

with st.sidebar:
    st.header("Analysis")
    # Reassign on every run so the box stays in sync if a rerun interrupts
    # the first page load.
    st.session_state["drawdown_minimum_depth"] = st.session_state.get(
        "drawdown_minimum_depth", 5.0
    )
    minimum_depth = st.number_input(
        "Minimum drawdown (%)",
        min_value=0.0,
        max_value=99.0,
        step=1.0,
        key="drawdown_minimum_depth",
        on_change=persist_suite_preferences,
        help=(
            "Hide smaller dips from the episode count, table, and summary "
            "statistics. Set to 0 to include every dip. An ongoing drawdown "
            "is always listed."
        ),
    )

if data_source == "Ticker":
    if not ticker_symbol:
        st.warning("Enter a ticker symbol to load market data.")
        st.stop()
    try:
        with st.spinner(f"Loading {ticker_symbol} data..."):
            raw_data = fetch_history(
                ticker_symbol, interval, data_window, adjust_prices
            )
    except Exception as exc:
        st.error(f"Could not retrieve data for {ticker_symbol}: {exc}")
        st.stop()
    if raw_data.empty:
        st.warning(
            "No data was returned. Check the ticker, data window, and interval."
        )
        st.stop()
else:
    if csv_source is None:
        st.info("Upload a CSV file to begin.")
        st.stop()
    try:
        raw_data = load_csv(csv_source)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

if raw_data.empty or len(raw_data.columns) < 2:
    st.error("The CSV must contain a date column and at least one price column.")
    st.stop()

if data_source == "Ticker":
    date_column, price_column = "Date", "Close"
else:
    with st.sidebar:
        column_names = list(raw_data.columns)
        date_default = (
            column_names.index("Date") if "Date" in column_names else 0
        )
        date_column = st.selectbox(
            "Date column",
            column_names,
            index=date_default,
        )
        price_candidates = [
            column for column in column_names if column != date_column
        ]
        preferred_price = next(
            (
                column
                for column in ("SP500", "Close", "Adj Close")
                if column in price_candidates
            ),
            price_candidates[0],
        )
        price_column = st.selectbox(
            "Price column",
            price_candidates,
            index=price_candidates.index(preferred_price),
        )

try:
    prices, episodes = calculate_drawdowns(
        raw_data,
        date_column,
        price_column,
    )
except ValueError as exc:
    st.error(str(exc))
    st.stop()

depth = -episodes["Drawdown (%)"].astype(float)
is_ongoing = episodes["Status"] == "Ongoing"
large_enough = depth >= minimum_depth
drawdowns = episodes.loc[large_enough & ~is_ongoing]
active = episodes.loc[is_ongoing]

top_drawdowns = (
    episodes.loc[large_enough].sort_values("Drawdown (%)").head(10)
)
if not active.empty and active.index[0] not in top_drawdowns.index:
    top_drawdowns = pd.concat([top_drawdowns, active])

current_drawdown = float(prices["Drawdown"].iloc[-1])
last_price = float(prices[price_column].iloc[-1])
peak_price = float(prices["Peak"].iloc[-1])

metric_columns = st.columns(3)
metric_columns[0].metric("Valid observations", f"{len(prices):,}")
metric_columns[1].metric("Recovered drawdowns", f"{len(drawdowns):,}")
metric_columns[2].metric(
    "Worst recovered drawdown",
    f"{drawdowns['Drawdown (%)'].min():.2f}%"
    if not drawdowns.empty
    else "Not available",
)
metric_columns = st.columns(3)
metric_columns[0].metric("Current drawdown", f"{current_drawdown:.2f}%")
metric_columns[1].metric(
    "Gain needed to regain peak",
    f"{(peak_price / last_price - 1) * 100:.2f}%",
)
metric_columns[2].metric(
    "Worst drawdown, including ongoing",
    f"{min(float(prices['Drawdown'].min()), 0.0):.2f}%",
)
st.caption(f"Data through {prices.index.max():%Y-%m-%d}.")
if data_source == "Bundled dataset" and dataset_name == "S&P 500 monthly":
    st.caption(
        "These S&P 500 values appear to be monthly averages, which can "
        "understate drops that happen within a month."
    )

if not active.empty:
    episode = active.iloc[0]
    past = episodes.loc[~is_ongoing]
    as_deep = int((past["Drawdown (%)"] <= episode["Drawdown (%)"]).sum())
    st.info(
        f"Ongoing drawdown since the {episode['Peak']:%Y-%m-%d} peak: "
        f"{int(episode['Duration (days)']):,} days so far, with a maximum "
        f"decline of {episode['Drawdown (%)']:.2f}%. {as_deep:,} of "
        f"{len(past):,} recovered episodes (all sizes) fell at least this far. "
        "It is listed in the table but excluded from recovered-only statistics."
    )

st.subheader("Largest drawdowns")
selected_episode = None
if top_drawdowns.empty:
    st.info("No drawdown episodes meet the minimum size.")
else:
    st.caption(
        "The 10 largest episodes, plus any ongoing one. Select a row to "
        "highlight it on the charts. For an ongoing episode, duration is "
        "measured to the latest observation."
    )
    display_top = top_drawdowns.copy()
    for column in ("Peak", "Trough", "Recovery"):
        display_top[column] = pd.to_datetime(display_top[column]).dt.date
    table_state = st.dataframe(
        display_top,
        hide_index=True,
        width="stretch",
        # A new key clears the selection when the rows change.
        key="_drawdown_table_"
        + str(
            hash(
                (
                    data_source,
                    ticker_symbol,
                    price_column,
                    tuple(display_top["Peak"]),
                )
            )
        ),
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "Drawdown (%)": st.column_config.NumberColumn(format="%.2f"),
            "Decline (days)": st.column_config.NumberColumn(format="%d"),
            "Recovery (days)": st.column_config.NumberColumn(format="%d"),
            "Duration (days)": st.column_config.NumberColumn(format="%d"),
        },
    )
    rows = table_state.selection.rows
    if rows and rows[0] < len(top_drawdowns):
        selected_episode = top_drawdowns.iloc[rows[0]]


def highlight_episodes(figure: go.Figure) -> None:
    if selected_episode is None:
        shaded = [row for _, row in top_drawdowns.iterrows()]
    else:
        shaded = [selected_episode]
    for row in shaded:
        end = row["Recovery"] if pd.notna(row["Recovery"]) else prices.index[-1]
        figure.add_vrect(
            x0=row["Peak"],
            x1=end,
            fillcolor="gray",
            opacity=0.25,
            line_width=0,
        )
    if selected_episode is not None:
        figure.add_vline(
            x=selected_episode["Trough"], line_dash="dot", line_color="black"
        )


st.subheader(
    f"{ticker_symbol} closing price history ({interval})"
    if data_source == "Ticker"
    else f"{price_column} price history"
)
price_figure = go.Figure(
    go.Scatter(x=prices.index, y=prices[price_column], name=price_column)
)
price_figure.add_trace(
    go.Scatter(
        x=prices.index,
        y=prices["Peak"],
        name="Previous peak",
        line={"dash": "dot", "width": 1},
    )
)
price_figure.update_layout(
    yaxis={"title": f"{price_column} (log scale)", "type": "log"},
    hovermode="x unified",
    height=420,
    margin={"t": 30},
    legend={"orientation": "h", "y": 1.1},
)
highlight_episodes(price_figure)
st.plotly_chart(price_figure, width="stretch")

st.subheader("Drawdown over time")
drawdown_figure = go.Figure(
    go.Scatter(
        x=prices.index,
        y=prices["Drawdown"],
        name="Drawdown",
        line={"color": "red"},
        fill="tozeroy",
        hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}%<extra></extra>",
    )
)
drawdown_figure.update_layout(
    yaxis_title="Drawdown (%)", height=360, margin={"t": 30}
)
highlight_episodes(drawdown_figure)
st.plotly_chart(drawdown_figure, width="stretch")

st.subheader("How often large drawdowns happened")
st.caption(
    "Covers all episodes, including any ongoing one, regardless of the minimum "
    "size setting. Day counts use recovered episodes only. These figures "
    "describe the loaded history and do not predict future declines. "
    "Decline days (peak to trough), Recovery days (trough to recovery), and "
    "Total days (peak to recovery) are medians. Hover over a column name for details."
)
threshold_summary = summarize_thresholds(prices, episodes)
if threshold_summary.empty:
    st.info("No decline of 5% or more was found in this data.")
else:
    st.dataframe(
        threshold_summary,
        hide_index=True,
        width="stretch",
        # Show every level without scrolling inside the table.
        height="content",
        column_config={
            "Decline ≥": st.column_config.TextColumn(
                help="Episodes that fell at least this far from their peak."
            ),
            "Episodes": st.column_config.NumberColumn(
                help="Recovered plus ongoing episodes."
            ),
            "Years/episode": st.column_config.NumberColumn(
                format="%.1f",
                help=(
                    "Total years of data divided by the number of episodes. "
                    "This is not the average gap or a forecast."
                ),
            ),
            "Time this deep (%)": st.column_config.NumberColumn(
                format="%.1f",
                help=(
                    "Share of price observations at least this far below the "
                    "previous peak."
                ),
            ),
            "Recovered": st.column_config.NumberColumn(
                help=(
                    "Episodes that returned to their peak. The median day "
                    "columns are based on these."
                )
            ),
            "Ongoing": st.column_config.NumberColumn(
                help="Episodes still below their peak."
            ),
            "Decline days": st.column_config.NumberColumn(
                format="%.0f",
                help=(
                    "Median calendar days from peak to trough, for "
                    "recovered episodes."
                ),
            ),
            "Recovery days": st.column_config.NumberColumn(
                format="%.0f",
                help=(
                    "Median calendar days from trough to recovery, for "
                    "recovered episodes."
                ),
            ),
            "Total days": st.column_config.NumberColumn(
                format="%.0f",
                help=(
                    "Median calendar days from peak to recovery, for "
                    "recovered episodes."
                ),
            ),
        },
    )

if not drawdowns.empty:
    st.subheader("Recovered drawdown summary statistics")
    statistics_columns = [
        "Drawdown (%)",
        "Decline (days)",
        "Recovery (days)",
        "Duration (days)",
    ]
    statistics = (
        drawdowns[statistics_columns]
        .astype(float)
        .describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        .T
    )
    st.dataframe(
        statistics,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(
                format="%d" if column == "count" else "%.1f"
            )
            for column in statistics.columns
        },
    )

st.download_button(
    "Download all drawdown episodes (CSV)",
    data=episodes.to_csv(index=False).encode("utf-8"),
    file_name="drawdown_episodes.csv",
    mime="text/csv",
)

with st.expander("Validated price observations"):
    st.dataframe(
        prices,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(format="%.1f")
            for column in prices.columns
        },
    )
