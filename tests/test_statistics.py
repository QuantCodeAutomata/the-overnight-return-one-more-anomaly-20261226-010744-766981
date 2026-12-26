"""Pooled correlations and regressions."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src import statistics
from src.statistics import correlation_table, pooled_ols, regression_table
from tests.conftest import TRUE_BETA, TRUE_SLOPES

NAMES = ["SPret", "ON", "lagID", "lagON"]


def test_pooled_ols_matches_statsmodels(
    panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(statistics, "CHUNK_ROWS", 777)
    x, y = panel[NAMES].to_numpy(), panel["ID"].to_numpy()
    codes = pd.factorize(panel["date"])[0]
    own = pooled_ols(y, x, NAMES, clusters=panel["date"].to_numpy())
    plain = sm.OLS(y, sm.add_constant(x)).fit()
    robust = sm.OLS(y, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": codes})
    labels = ["const", *NAMES]
    assert [own[a] for a in labels] == pytest.approx(plain.params.tolist())
    assert [own[f"t_{a}"] for a in labels] == pytest.approx(plain.tvalues.tolist())
    assert [own[f"tc_{a}"] for a in labels] == pytest.approx(robust.tvalues.tolist())
    assert own["r2"] == pytest.approx(plain.rsquared)


def test_collinear_interactions_are_solved_accurately() -> None:
    rng = np.random.default_rng(3)
    ret, cap = rng.normal(0, 3, 20000), rng.normal(12, 0.5, 20000)
    x = np.column_stack([ret, ret * cap])
    fit = pooled_ols(1.0 - 0.8 * ret + 0.04 * ret * cap, x, ["ON", "ONxC"])
    assert [fit["const"], fit["ON"], fit["ONxC"]] == pytest.approx([1.0, -0.8, 0.04])
    assert fit["r2"] == pytest.approx(1.0)


def test_known_coefficients_are_recovered(panel: pd.DataFrame) -> None:
    fit = regression_table(panel, NAMES).iloc[0]
    assert fit["SPret"] == pytest.approx(TRUE_BETA, abs=0.05)
    for name, slope in TRUE_SLOPES.items():
        assert fit[name] == pytest.approx(slope, abs=0.05)


def test_tables_cover_the_paper_samples(panel: pd.DataFrame) -> None:
    table = correlation_table(panel)
    assert len(table) == 19
    assert (table[["ID", "lagID", "lagON"]].abs() <= 1).all().all()
    by_exchange = table[(table["size"] == "All") & (table["exchange"] != "All Stocks")]
    assert by_exchange["n"].sum() == table["n"].iloc[0] == len(panel)
    assert table["ID"].iloc[0] < 0
    assert len(regression_table(panel, NAMES, by_size=False)) == 4


def test_degenerate_regressions_are_rejected() -> None:
    with pytest.raises(ValueError):
        pooled_ols(np.ones(2), np.ones((2, 1)), ["x"])
    with pytest.raises(ValueError):
        pooled_ols(np.arange(9.0), np.ones((9, 1)), ["x"])
