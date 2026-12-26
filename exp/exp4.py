"""Log-capitalization interactions, without and with the S&P return (Exhibits 4, 5)."""

import logging

import numpy as np
import pandas as pd

from src import config
from src.panel import load_panel
from src.report import compare, plot_comparison, save_table
from src.statistics import iter_samples, regression_table

INTERACTED = ["ON", "ONxC", "lagID", "lagIDxC", "lagON", "lagONxC"]
MODELS = {4: INTERACTED, 5: ["SPret", *INTERACTED]}


def add_interactions(panel: pd.DataFrame) -> None:
    """Add in place the products of each return with the log cap known before it."""
    panel["ONxC"] = panel["ON"] * panel["logcap"]
    panel["lagIDxC"] = panel["lagID"] * panel["laglogcap"]
    panel["lagONxC"] = panel["lagON"] * panel["laglogcap"]


def implied_slopes(panel: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Overnight slope b1 + b2 * logCap at size percentiles of each sample."""
    rows = []
    for (exchange, _, mask), (_, fit) in zip(iter_samples(panel, by_size=False), table.iterrows()):
        levels = np.percentile(panel["logcap"].to_numpy()[mask], config.SLOPE_PERCENTILES)
        for percentile, level in zip(config.SLOPE_PERCENTILES, levels):
            rows.append({
                "exchange": exchange,
                "cap_percentile": percentile,
                "logcap": level,
                "overnight_slope": fit["ON"] + fit["ONxC"] * level,
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Run both models for both periods and save their tables and figures.

    Panel B of the exhibits is headed 1994 - 1995 while the text describes
    1994-1999, so the shorter period is also compared with Panel B.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    tables, comparisons, printed, slopes = [], [], [], []
    for period, _, _ in config.PERIODS:
        panel = load_panel(period)
        add_interactions(panel)
        for number, names in MODELS.items():
            table = regression_table(panel, names, by_size=False)
            tables.append(table.assign(period=period, exhibit=number))
            comparisons.append(compare(table, number, period))
            slopes.append(implied_slopes(panel, table).assign(period=period, exhibit=number))
        if period == "1994-1999":
            early = panel[panel["date"] <= pd.Timestamp(config.PRINTED_PANEL_B_END)]
            for number, names in MODELS.items():
                table = regression_table(early, names, by_size=False)
                printed.append(compare(table, number, period).assign(sample="1994-1995"))
        del panel
    comparison = pd.concat(comparisons, ignore_index=True)
    save_table(pd.concat(tables), "exp4_regressions")
    save_table(pd.concat(slopes), "exp4_implied_slopes")
    save_table(pd.concat(printed), "exp4_panel_b_1994_1995")
    save_table(comparison, "exp4_comparison")
    for number, names in MODELS.items():
        plot_comparison(
            comparison[comparison["exhibit"] == number], [*names, "r2"],
            f"Interactions with log market capitalization (Exhibit {number})",
            f"exp4_exhibit{number}",
        )


if __name__ == "__main__":
    main()
