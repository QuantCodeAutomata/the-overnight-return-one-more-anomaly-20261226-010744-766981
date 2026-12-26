"""Overnight and intraday returns with one-day lags (paper, Data section)."""

import numpy as np
import pandas as pd

from src import config

RETURN_COLUMNS = ("ON", "ID", "lagID", "lagON")


def by_ticker(tickers: pd.Series, values: pd.Series) -> np.ndarray:
    """Value of each row's ticker in ``values``, which is indexed by ticker."""
    categories = tickers.astype("category").cat
    return values.reindex(categories.categories).to_numpy()[categories.codes]


def previous_day_mask(tickers: np.ndarray, day_numbers: np.ndarray) -> np.ndarray:
    """True where the row above is the same stock on the previous trading day."""
    mask = np.zeros(len(tickers), dtype=bool)
    mask[1:] = (tickers[1:] == tickers[:-1]) & (np.diff(day_numbers) == 1)
    return mask


def lag_one_day(values: np.ndarray, has_previous: np.ndarray) -> np.ndarray:
    """Previous trading day's value of the same stock, NaN across gaps and stocks."""
    lagged = np.full(len(values), np.nan)
    lagged[1:] = values[:-1]
    lagged[~has_previous] = np.nan
    return lagged


def compute_returns(bars: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Add ON, ID, lagID, lagON (percent) and ``has_previous`` to sorted bars.

    ``bars`` needs ticker, date, open and close, sorted by ticker and date, with
    prices adjusted for dividends and splits.

    ON_t = (Open_t - Close_{t-1}) / Close_{t-1}
    ID_t = (Close_t - Open_t) / Open_t
    """
    if bars.empty:
        raise ValueError("bars is empty")
    day_numbers = trading_days.get_indexer(bars["date"])
    frame = bars[day_numbers >= 0].reset_index(drop=True)
    day_numbers = day_numbers[day_numbers >= 0]
    tickers = frame["ticker"].astype("category").cat.codes.to_numpy()
    order_ok = (np.diff(tickers) > 0) | ((np.diff(tickers) == 0) & (np.diff(day_numbers) > 0))
    if not order_ok.all():
        raise ValueError("bars must be sorted by ticker and date without duplicates")

    open_ = frame["open"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)
    open_ = np.where(open_ > 0, open_, np.nan)
    close = np.where(close > 0, close, np.nan)
    has_previous = previous_day_mask(tickers, day_numbers)

    overnight = config.RETURN_SCALE * (open_ / lag_one_day(close, has_previous) - 1.0)
    intraday = config.RETURN_SCALE * (close / open_ - 1.0)
    frame["ON"] = overnight
    frame["ID"] = intraday
    frame["lagID"] = lag_one_day(intraday, has_previous)
    frame["lagON"] = lag_one_day(overnight, has_previous)
    frame["has_previous"] = has_previous
    return frame


def market_return(market_bars: pd.DataFrame) -> pd.Series:
    """Same-day close-to-close market return in percent, indexed by date."""
    close = market_bars.set_index("date")["close"].sort_index()
    return (config.RETURN_SCALE * close.pct_change(fill_method=None)).rename("SPret")


def winsorize(frame: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    """Clip each return column at its pooled quantiles over the period."""
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError("need 0 <= lower < upper <= 1")
    result = frame.copy(deep=False)
    for column in RETURN_COLUMNS:
        low, high = np.nanquantile(result[column], [lower, upper])
        result[column] = result[column].clip(low, high)
    return result
