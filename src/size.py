"""Market capitalization known at the previous close, and size groups."""

import numpy as np
import pandas as pd

from src import config
from src.returns import by_ticker, lag_one_day


def _fit_log_cap(log_cap: np.ndarray, regressors: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of log cap on a constant, log price and log dollar volume."""
    design = np.column_stack([np.ones(len(regressors)), regressors])
    return np.linalg.lstsq(design, log_cap, rcond=None)[0]


def estimate_log_cap(
    log_cap: np.ndarray, log_price: np.ndarray, log_volume: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Complete the log capitalizations of one exchange.

    Observations without a share count, or whose capitalization is further than
    ``config.MAX_CAP_RESIDUAL`` from the fit, get the value fitted on log price
    and log trailing dollar volume. The coefficients are calibrated on all rows
    passed in, that is on the whole period, as the winsorization limits are; the
    regressors themselves are never later than the observation. Returns the
    completed values and a mask of observations that keep their reported
    capitalization.
    """
    regressors = np.column_stack([log_price, log_volume])
    usable = np.isfinite(regressors).all(axis=1)
    reported = np.isfinite(log_cap)
    calibration = usable & reported
    if calibration.sum() < 10:
        return np.where(reported, log_cap, np.nan), reported
    # The second pass refits without the implausible share counts of the first.
    for _ in range(2):
        beta = _fit_log_cap(log_cap[calibration], regressors[calibration])
        fitted = np.full(len(log_cap), np.nan)
        fitted[usable] = beta[0] + regressors[usable] @ beta[1:]
        with np.errstate(invalid="ignore"):
            implausible = np.abs(log_cap - fitted) > config.MAX_CAP_RESIDUAL
        calibration = usable & reported & ~implausible
    keep = reported & ~implausible
    return np.where(keep, log_cap, fitted), keep


def add_log_cap(frame: pd.DataFrame, shares: pd.Series) -> pd.DataFrame:
    """Add ``logcap``, ``laglogcap`` and ``cap_reported`` to one exchange's returns.

    ``logcap`` on day t is the natural log of the capitalization at the close of
    t-1 in thousands of dollars, so it does not contain the day-t return;
    ``laglogcap`` is its value on the previous trading day. ``shares`` maps
    ticker to shares outstanding on the split basis of ``close_split``.
    """
    result = frame.copy(deep=False)
    has_previous = result["has_previous"].to_numpy()
    price = result["close_split"].to_numpy(dtype=float)
    dollar_volume = pd.Series(price * result["volume"].to_numpy(dtype=float))
    trailing = (
        dollar_volume.groupby(result["ticker"].astype("category").cat.codes.to_numpy())
        .rolling(config.DOLLAR_VOLUME_WINDOW, min_periods=1).mean()
        .to_numpy()
    )
    count = by_ticker(result["ticker"], shares).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_cap = np.log(price * count / config.CAP_UNIT)
        log_price = np.log(price)
        log_volume = np.log(trailing)
    for values in (log_cap, log_price, log_volume):
        values[~np.isfinite(values)] = np.nan

    completed, kept = estimate_log_cap(log_cap, log_price, log_volume)
    result["logcap"] = lag_one_day(completed, has_previous)
    result["laglogcap"] = lag_one_day(result["logcap"].to_numpy(), has_previous)
    result["cap_reported"] = lag_one_day(kept.astype(float), has_previous) == 1.0
    return result


def assign_size_groups(frame: pd.DataFrame) -> np.ndarray:
    """Daily quintile of ``logcap`` within exchange, 1 (small) to 5 (big)."""
    rank = frame.groupby(["date", "exchange"], observed=True)["logcap"].rank(
        method="first", pct=True
    )
    groups = np.ceil(rank * config.N_SIZE_GROUPS - 1e-9).clip(1, config.N_SIZE_GROUPS)
    return groups.fillna(0).to_numpy(dtype=np.int8)
