"""Intraday return on overnight and lagged returns (Exhibits 2A, 2B)."""

import logging

import pandas as pd

from src import config
from src.panel import load_panel
from src.report import compare, plot_comparison, save_table
from src.statistics import regression_table

REGRESSORS = ["ON", "lagID", "lagON"]


def main() -> None:
    """Run the experiment for both periods and save its tables and figure.

    t-statistics clustered by date go to a separate table because the paper
    does not report them.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tables, comparisons = [], []
    for period, _, _ in config.PERIODS:
        table = regression_table(load_panel(period), REGRESSORS, cluster_by_date=True)
        comparisons.append(compare(table, 2, period))
        tables.append(table.assign(period=period))
    table = pd.concat(tables, ignore_index=True)
    clustered = [c for c in table.columns if c.startswith("tc_")]
    comparison = pd.concat(comparisons, ignore_index=True)
    save_table(table.drop(columns=clustered), "exp2_regressions")
    save_table(table[["period", "exchange", "size", "n", *clustered]], "exp2_clustered_t")
    save_table(comparison, "exp2_comparison")
    plot_comparison(
        comparison, [*REGRESSORS, "r2"], "Intraday return on past returns", "exp2_regressions"
    )


if __name__ == "__main__":
    main()
