"""Market capitalization timing, completion and size groups."""

import numpy as np
import pandas as pd

from src import config
from src.panel import build_panel
from src.size import assign_size_groups, estimate_log_cap


def test_logcap_uses_previous_close(market: dict, panel: pd.DataFrame) -> None:
    row = panel[panel["ticker"] == "S001"].iloc[10]
    bars = market["bars"][market["bars"]["ticker"] == "S001"].set_index("date")
    days = bars.index
    position = days.get_loc(row["date"])
    shares = market["shares"]["S001"]
    for column, lag in (("logcap", 1), ("laglogcap", 2)):
        cap = bars["close_split"].iloc[position - lag] * shares / config.CAP_UNIT
        assert np.isclose(row[column], np.log(cap))


def test_future_prices_do_not_change_past_rows(market: dict, panel: pd.DataFrame) -> None:
    assert panel["cap_reported"].all()
    cutoff = market["market"]["date"].iloc[150]
    bars = market["bars"].copy()
    late = bars["date"] > cutoff
    bars.loc[late, ["open", "close", "close_split"]] *= 3
    changed = build_panel(
        bars, market["exchanges"], market["shares"], market["market"], winsor_tail=0.0
    )
    early = panel["date"] <= cutoff
    pd.testing.assert_frame_equal(panel[early], changed[changed["date"] <= cutoff])


def test_missing_caps_are_fitted_and_implausible_ones_replaced() -> None:
    rng = np.random.default_rng(1)
    price, volume = rng.normal(2, 1, 4000), rng.normal(12, 2, 4000)
    truth = 1.0 + 0.5 * price + 0.8 * volume
    observed = truth + rng.normal(0, 0.1, 4000)
    observed[:500] = np.nan
    observed[500:520] = truth[500:520] - np.log(1000)
    completed, kept = estimate_log_cap(observed, price, volume)
    assert not kept[:520].any() and kept[520:].all()
    assert np.abs(completed[:520] - truth[:520]).max() < 0.05


def test_size_groups_are_ordered_balanced_quintiles(panel: pd.DataFrame) -> None:
    assert set(panel["size_group"]) == {1, 2, 3, 4, 5}
    day = panel[(panel["date"] == panel["date"].iloc[50]) & (panel["exchange"] == "NYSE")]
    assert day["size_group"].value_counts().tolist() == [4] * 5
    limits = day.groupby("size_group")["logcap"].agg(["min", "max"])
    assert (limits["max"].to_numpy()[:-1] < limits["min"].to_numpy()[1:]).all()


def test_size_groups_with_one_stock() -> None:
    frame = pd.DataFrame({"date": [1], "exchange": ["NYSE"], "logcap": [3.0]})
    assert assign_size_groups(frame).tolist() == [5]
