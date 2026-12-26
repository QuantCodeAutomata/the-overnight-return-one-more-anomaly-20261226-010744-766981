"""Reported values, verdicts and result files."""

import pandas as pd
import pytest

from src.paper_results import reported
from src.report import compare, save_table, verdict


def test_reported_exhibits_have_the_paper_layout() -> None:
    for period in ("2000-2005", "1994-1999"):
        assert [len(reported(i, period)) for i in range(1, 6)] == [19, 19, 19, 4, 4]
    assert reported(1, "2000-2005").loc[("NASDAQ", "Small Cap"), "ID"] == -0.2884
    assert reported(5, "1994-1999").loc[("NYSE", "All"), "ONxC"] == 0.0439


@pytest.mark.parametrize("value, paper, expected", [
    (-0.21, -0.2207, "reproduced"), (-0.15, -0.2207, "partially reproduced"),
    (0.22, -0.2207, "not reproduced"), (-0.4, -0.2207, "not reproduced"),
    (-0.00004, 0.0, "reproduced"), (float("nan"), 0.1, "not reproduced"),
])
def test_verdict_thresholds(value: float, paper: float, expected: str) -> None:
    assert verdict(value, paper) == expected


def test_compare_aligns_rows_by_sample() -> None:
    table = reported(1, "2000-2005").reset_index().iloc[::-1]
    assert (compare(table, 1, "2000-2005")["verdict"] == "reproduced").all()


def test_tables_indexed_by_date_are_refused() -> None:
    with pytest.raises(ValueError):
        save_table(pd.DataFrame({"date": [1]}), "x")
