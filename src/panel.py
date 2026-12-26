"""The stock-day panel shared by all experiments."""

import logging

import numpy as np
import pandas as pd

from data.data_loader import (
    CACHE_DIR,
    load_market_bars,
    load_shares,
    load_stock_bars,
    load_universe,
)
from src import config
from src.returns import by_ticker, compute_returns, market_return, winsorize
from src.size import add_log_cap, assign_size_groups

LOGGER = logging.getLogger(__name__)
REQUIRED = ["ON", "ID", "lagID", "lagON", "logcap", "laglogcap", "SPret"]


def period_bounds(period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last calendar day of a period label from ``config.PERIODS``."""
    for label, start, end in config.PERIODS:
        if label == period:
            return pd.Timestamp(start), pd.Timestamp(end)
    raise ValueError(f"unknown period {period!r}")


def build_panel(
    bars: pd.DataFrame,
    exchanges: pd.Series,
    shares: pd.Series,
    market_bars: pd.DataFrame,
    winsor_tail: float = config.WINSOR_TAIL,
) -> pd.DataFrame:
    """Return panel of one period, with complete rows only.

    ``bars`` holds one period of ticker, date, open, close, close_split and
    volume; ``exchanges`` and ``shares`` map ticker to exchange and shares
    outstanding. The dates of ``market_bars`` are the trading calendar.

    Order of operations (paper, Data section): returns and lags, removal of
    missing values, winsorization at ``winsor_tail`` in each tail, exchange and
    size groups. Columns: ticker, date, exchange, ON, ID, lagID, lagON (percent),
    logcap, laglogcap, cap_reported, SPret (percent), size_group (1 to 5).
    """
    trading_days = pd.DatetimeIndex(np.sort(market_bars["date"].unique()))
    listed_on = by_ticker(bars["ticker"], exchanges)
    if pd.isna(listed_on).any():
        raise ValueError("a ticker has no exchange")
    market = market_return(market_bars)
    parts = []
    # One exchange at a time: capitalizations are completed within an exchange,
    # and peak memory stays well below that of the whole cross-section.
    for exchange in config.EXCHANGES:
        rows = listed_on == exchange
        if not rows.any():
            continue
        part = add_log_cap(compute_returns(bars[rows], trading_days), shares)
        part["SPret"] = part["date"].map(market)
        part["exchange"] = pd.Categorical([exchange], config.EXCHANGES).repeat(len(part))
        complete = np.isfinite(part[REQUIRED].to_numpy()).all(axis=1)
        parts.append(part.loc[complete, ["ticker", "date", "exchange", *REQUIRED, "cap_reported"]])
    frame = pd.concat(parts, ignore_index=True)
    del parts
    if frame.empty:
        raise ValueError("no complete observation in the panel")
    frame = winsorize(frame, winsor_tail, 1.0 - winsor_tail)
    frame["size_group"] = assign_size_groups(frame)
    return frame


def _inputs() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Bars of the full window, exchange and share maps, and market bars."""
    universe = load_universe(config.UNIVERSE_DATE)
    shares = load_shares(universe, config.UNIVERSE_DATE).set_index("ticker")["shares"]
    bars, details = load_stock_bars(universe, config.BARS_START, config.BARS_END)
    LOGGER.info(
        "bars: %d rows, %d of %d tickers, %d failed, %s to %s, sources %s",
        len(bars), bars["ticker"].nunique(), len(universe), details["error"].notna().sum(),
        bars["date"].min().date(), bars["date"].max().date(),
        details["data_source"].value_counts(dropna=False).to_dict(),
    )
    market = load_market_bars(config.MARKET_TICKER, config.BARS_START, config.BARS_END)
    return bars, universe.set_index("ticker")["exchange"], shares, market


def load_panel(period: str, winsor_tail: float = config.WINSOR_TAIL) -> pd.DataFrame:
    """Panel of one period from ``config.PERIODS``, cached outside the repository."""
    start, end = period_bounds(period)
    path = CACHE_DIR / f"panel_{period}_{winsor_tail}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    bars, exchanges, shares, market = _inputs()
    bars = bars[bars["date"].between(start, end)]
    market = market[market["date"].between(start, end)]
    panel = build_panel(bars, exchanges, shares, market, winsor_tail)
    LOGGER.info(
        "panel %s: %d stock-days, %d tickers, %s to %s", period, len(panel),
        panel["ticker"].nunique(), panel["date"].min().date(), panel["date"].max().date(),
    )
    panel.to_pickle(path)
    return panel


def panel_summary(panel: pd.DataFrame, period: str) -> pd.DataFrame:
    """Stock count, stock-days and data-quality shares by exchange."""
    rows = []
    for exchange in ("All Stocks", *config.EXCHANGES):
        part = panel if exchange == "All Stocks" else panel[panel["exchange"] == exchange]
        rows.append({
            "period": period,
            "exchange": exchange,
            "stocks": part["ticker"].nunique(),
            "stock_days": len(part),
            "share_reported_cap": part["cap_reported"].mean(),
            "share_zero_overnight": (part["ON"] == 0).mean(),
            "share_zero_intraday": (part["ID"] == 0).mean(),
            "std_overnight": part["ON"].std(),
            "std_intraday": part["ID"].std(),
        })
    return pd.DataFrame(rows)


def universe_summary() -> pd.DataFrame:
    """Listed and delisted stocks per exchange and how many have a share count."""
    universe = load_universe(config.UNIVERSE_DATE)
    frame = universe.merge(load_shares(universe, config.UNIVERSE_DATE), on="ticker")
    rows = []
    for exchange in ("All Stocks", *config.EXCHANGES):
        part = frame if exchange == "All Stocks" else frame[frame["exchange"] == exchange]
        listed, source = part["active"].astype(bool), part["shares_source"]
        rows.append({
            "exchange": exchange,
            "stocks": len(part),
            "listed_at_snapshot": int(listed.sum()),
            "delisted_before": int((~listed).sum()),
            "earliest_delisting_year": int(part.loc[~listed, "identity_date"].str[:4].min()),
            "shares_from_listing": int((source == "listing snapshot").sum()),
            "shares_from_filing": int((source == "first filing").sum()),
            "shares_missing": int(source.isna().sum()),
        })
    return pd.DataFrame(rows)
