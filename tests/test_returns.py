"""Return definitions, lags and winsorization."""

import numpy as np
import pandas as pd
import pytest

from src.returns import compute_returns, market_return, winsorize

DAYS = pd.bdate_range("2001-01-01", periods=5)


def make_bars(ticker: str, days: pd.DatetimeIndex, open_: list, close: list) -> pd.DataFrame:
    return pd.DataFrame({"ticker": ticker, "date": days, "open": open_, "close": close})


def test_overnight_and_intraday_definitions() -> None:
    frame = compute_returns(make_bars("A", DAYS[:3], [10, 11, 12], [10, 10, 15]), DAYS)
    assert frame["ON"].iloc[1:].tolist() == pytest.approx([10.0, 20.0])
    assert frame["ID"].tolist() == pytest.approx([0.0, 100 * (10 / 11 - 1), 25.0])
    assert np.isnan(frame["ON"].iloc[0])


def test_returns_compound_to_close_to_close() -> None:
    frame = compute_returns(make_bars("A", DAYS, [9, 11, 12, 8, 7], [10, 10, 15, 9, 6]), DAYS)
    compounded = (1 + frame["ON"] / 100) * (1 + frame["ID"] / 100) - 1
    assert compounded.iloc[1:].to_numpy() == pytest.approx(
        frame["close"].pct_change().iloc[1:].to_numpy()
    )


def test_lags_do_not_cross_stocks_or_gaps() -> None:
    gap = DAYS[[0, 1, 3, 4]]
    bars = pd.concat([
        make_bars("A", DAYS, [1, 2, 3, 4, 5], [2, 3, 4, 5, 6]),
        make_bars("B", gap, [1, 2, 3, 4], [2, 3, 4, 5]),
    ])
    frame = compute_returns(bars, DAYS)
    b = frame[frame["ticker"] == "B"]
    assert b["lagID"].isna().tolist() == [True, False, True, False]
    assert b["ON"].isna().tolist() == [True, False, True, False]
    a = frame[frame["ticker"] == "A"]
    assert a["lagID"].iloc[1:].to_numpy() == pytest.approx(a["ID"].iloc[:-1].to_numpy())
    assert a["lagON"].iloc[2:].to_numpy() == pytest.approx(a["ON"].iloc[1:-1].to_numpy())


def test_nonpositive_prices_become_missing() -> None:
    frame = compute_returns(make_bars("A", DAYS[:3], [0, 1, 1], [1, 0, 1]), DAYS)
    assert frame["ID"].isna().tolist() == [True, True, False]
    assert np.isnan(frame["ON"].iloc[2])


def test_unsorted_or_empty_bars_are_rejected() -> None:
    bars = make_bars("A", DAYS[:3], [1, 1, 1], [1, 1, 1])
    with pytest.raises(ValueError):
        compute_returns(bars.iloc[::-1], DAYS)
    with pytest.raises(ValueError):
        compute_returns(bars.iloc[:0], DAYS)


def test_market_return_is_same_day_close_to_close() -> None:
    result = market_return(pd.DataFrame({"date": DAYS[:3], "close": [100.0, 110.0, 99.0]}))
    assert result.iloc[1:].tolist() == pytest.approx([10.0, -10.0])


def test_winsorize_clips_tails_and_keeps_rows() -> None:
    values = np.arange(1001, dtype=float)
    frame = pd.DataFrame({c: values for c in ("ON", "ID", "lagID", "lagON")})
    result = winsorize(frame, 0.01, 0.99)
    assert len(result) == 1001
    assert (result["ON"].min(), result["ON"].max()) == (10.0, 990.0)
    pd.testing.assert_frame_equal(winsorize(frame, 0.0, 1.0), frame)
    with pytest.raises(ValueError):
        winsorize(frame, 0.9, 0.1)
