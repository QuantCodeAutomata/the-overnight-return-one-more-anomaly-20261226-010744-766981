"""Correlations of the overnight return with intraday and lagged returns (Exhibits 1A, 1B)."""

import logging

import numpy as np
import pandas as pd

from src import config
from src.panel import load_panel, panel_summary
from src.report import compare, plot_comparison, save_table
from src.statistics import correlation_table

METRICS = ["ID", "lagID", "lagON"]


def monotonicity(table: pd.DataFrame) -> pd.DataFrame:
    """How each correlation moves over the five size groups of every exchange.

    ``steps_shrinking`` counts the four steps from smaller to larger firms on
    which the absolute correlation falls; the paper describes the magnitudes as
    nearly monotonic in size.
    """
    rows = []
    for exchange in config.EXCHANGES:
        part = table[(table["exchange"] == exchange) & (table["size"] != "All")]
        for metric in METRICS:
            steps = np.diff(part[metric].abs().to_numpy())
            rows.append({
                "exchange": exchange,
                "metric": metric,
                "steps_shrinking": int((steps < 0).sum()),
                "small_minus_big_abs": -steps.sum(),
            })
    return pd.DataFrame(rows)


def winsor_sensitivity(period: str) -> pd.DataFrame:
    """Correlations under alternative winsorization tails."""
    tables = []
    for tail in config.WINSOR_SENSITIVITY:
        table = correlation_table(load_panel(period, tail))
        table.insert(0, "winsor_tail", tail)
        tables.append(table[table["size"] == "All"])
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """Run the experiment for both periods and save its tables and figure."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tables, comparisons, trends, summaries, sensitivity = [], [], [], [], []
    for period, _, _ in config.PERIODS:
        panel = load_panel(period)
        table = correlation_table(panel)
        summaries.append(panel_summary(panel, period))
        del panel
        comparisons.append(compare(table, 1, period))
        trends.append(monotonicity(table).assign(period=period))
        tables.append(table.assign(period=period))
        sensitivity.append(winsor_sensitivity(period).assign(period=period))
    comparison = pd.concat(comparisons, ignore_index=True)
    save_table(pd.concat(summaries), "sample_summary")
    save_table(pd.concat(tables), "exp1_correlations")
    save_table(pd.concat(trends), "exp1_monotonicity")
    save_table(pd.concat(sensitivity), "exp1_winsor_sensitivity")
    save_table(comparison, "exp1_comparison")
    plot_comparison(
        comparison, METRICS, "Correlation of the overnight return with other returns",
        "exp1_correlations",
    )


if __name__ == "__main__":
    main()
