"""Intraday return regression augmented with the S&P return (Exhibits 3A, 3B)."""

import logging

import pandas as pd

from src import config
from src.panel import load_panel
from src.report import compare, plot_comparison, save_table
from src.statistics import regression_table

BASE = ["ON", "lagID", "lagON"]
FULL = ["SPret", *BASE]


def change_table(base: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Change in coefficients and R-squared when the S&P return is added."""
    if not (base["n"] == full["n"]).all():
        raise ValueError("both regressions must use identical rows")
    columns = ["const", *BASE, "r2"]
    change = full[["exchange", "size", "n"]].copy()
    for column in columns:
        change[f"d_{column}"] = full[column] - base[column]
    return change


def main() -> None:
    """Run the experiment for both periods and save its tables and figure."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tables, comparisons, changes = [], [], []
    for period, _, _ in config.PERIODS:
        panel = load_panel(period)
        full = regression_table(panel, FULL)
        base = regression_table(panel, BASE)
        comparisons.append(compare(full, 3, period))
        changes.append(change_table(base, full).assign(period=period))
        tables.append(full.assign(period=period))
    comparison = pd.concat(comparisons, ignore_index=True)
    save_table(pd.concat(tables), "exp3_regressions")
    save_table(pd.concat(changes), "exp3_change_from_base")
    save_table(comparison, "exp3_comparison")
    plot_comparison(
        comparison, [*FULL, "r2"], "Intraday return on the S&P return and past returns",
        "exp3_regressions",
    )


if __name__ == "__main__":
    main()
