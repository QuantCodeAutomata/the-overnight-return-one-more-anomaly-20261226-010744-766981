"""Experiment workflows: helpers on simulated bars, the full chain on market data."""

import numpy as np
import pandas as pd
import pytest

from exp import exp1, exp3, exp4
from src import config
from src.panel import build_panel
from src.statistics import correlation_table, regression_table


def test_monotonicity_counts_shrinking_steps() -> None:
    table = pd.DataFrame([
        {"exchange": e, "size": s, "ID": -v, "lagID": v, "lagON": 0.1}
        for e in config.EXCHANGES
        for s, v in zip(config.SIZE_GROUPS, (0.5, 0.4, 0.3, 0.2, 0.1))
    ])
    result = exp1.monotonicity(table).set_index(["exchange", "metric"])
    assert result.loc[("NYSE", "ID"), "steps_shrinking"] == 4
    assert result.loc[("NYSE", "ID"), "small_minus_big_abs"] == pytest.approx(0.4)
    assert result.loc[("AMEX", "lagON"), "steps_shrinking"] == 0


def test_market_return_raises_r_squared_on_identical_rows(panel: pd.DataFrame) -> None:
    change = exp3.change_table(
        regression_table(panel, exp3.BASE), regression_table(panel, exp3.FULL)
    )
    assert (change["d_r2"] > 0).all()


def test_interactions_pair_returns_with_earlier_caps(panel: pd.DataFrame) -> None:
    data = panel.copy()
    exp4.add_interactions(data)
    assert np.allclose(data["ONxC"], data["ON"] * data["logcap"])
    assert np.allclose(data["lagIDxC"], data["lagID"] * data["laglogcap"])
    table = regression_table(data, exp4.INTERACTED, by_size=False)
    slopes = exp4.implied_slopes(data, table)
    assert len(slopes) == 4 * len(config.SLOPE_PERCENTILES)
    # The simulated slope does not depend on size.
    assert slopes["overnight_slope"].between(-0.6, -0.1).all()


@pytest.mark.market_data
def test_experiments_on_market_slice(market_slice: dict) -> None:
    universe, bars = market_slice["universe"], market_slice["bars"]
    assert market_slice["details"]["error"].isna().all()
    assert bars["date"].between("2004-01-01", config.BARS_END).all()
    assert (bars[["open", "close", "close_split"]] > 0).all().all()
    shares = pd.Series(np.nan, index=universe["ticker"])
    shares[:] = 1e8
    data = build_panel(
        bars, universe.set_index("ticker")["exchange"], shares, market_slice["market"]
    )
    assert data.groupby("ticker", observed=True)["date"].count().min() > 400
    assert correlation_table(data).iloc[0]["ID"] < 0.1
    full = regression_table(data, exp3.FULL)
    assert full["SPret"].iloc[0] > 0
    assert (exp3.change_table(regression_table(data, exp3.BASE), full)["d_r2"] > 0).all()
