"""Comparison with the paper's exhibits, result files and figures."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.paper_results import reported  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
LOGGER = logging.getLogger(__name__)


def verdict(value: float, paper: float) -> str:
    """Verdict for one number.

    Differences within the rounding of the paper's four decimals count as
    reproduced whatever their relative size.
    """
    if not np.isfinite(value):
        return "not reproduced"
    difference = abs(value - paper)
    if difference <= config.PAPER_ROUNDING:
        return "reproduced"
    if value * paper <= 0 or difference > config.MATERIAL_TOLERANCE * abs(paper):
        return "not reproduced"
    if difference <= config.REPRODUCED_TOLERANCE * abs(paper):
        return "reproduced"
    return "partially reproduced"


def compare(table: pd.DataFrame, exhibit_number: int, period: str) -> pd.DataFrame:
    """Long table of replicated against reported values with a verdict per number."""
    paper = reported(exhibit_number, period)
    own = table.set_index(["exchange", "size"])[list(paper.columns)].reindex(paper.index)
    long = pd.DataFrame({"paper": paper.stack(), "replication": own.stack(future_stack=True)})
    long.index.names = ["exchange", "size", "metric"]
    long = long.reset_index()
    long.insert(0, "period", period)
    long.insert(0, "exhibit", exhibit_number)
    long["verdict"] = [verdict(v, p) for v, p in zip(long["replication"], long["paper"])]
    return long


def save_table(table: pd.DataFrame, name: str) -> None:
    """Write an aggregate table to results/; tables indexed by date are refused."""
    if "date" in table.columns or isinstance(table.index, pd.DatetimeIndex):
        raise ValueError("only aggregate tables belong in results/")
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False, float_format="%.6g")
    LOGGER.info("%s\n%s", name, table.to_string(max_rows=60))


def plot_comparison(comparison: pd.DataFrame, metrics: list[str], title: str, name: str) -> None:
    """Bars of paper and replication values, one row per metric and column per period."""
    periods = list(dict.fromkeys(comparison["period"]))
    figure, axes = plt.subplots(
        len(metrics), len(periods), figsize=(7 * len(periods), 2.8 * len(metrics)), squeeze=False
    )
    for i, metric in enumerate(metrics):
        for j, period in enumerate(periods):
            part = comparison[(comparison["metric"] == metric) & (comparison["period"] == period)]
            x, axis = np.arange(len(part)), axes[i, j]
            axis.bar(x - 0.2, part["paper"], 0.4, label="Paper")
            axis.bar(x + 0.2, part["replication"], 0.4, label="Replication")
            axis.axhline(0, color="black", linewidth=0.6)
            axis.set_title(f"{metric}, {period}")
            axis.set_ylabel("Value")
            labels = [e if s == "All" else f"{e} {s}" for e, s in zip(part["exchange"], part["size"])]
            axis.set_xticks(x, labels if i == len(metrics) - 1 else [], rotation=90, fontsize=8)
            if i == len(metrics) - 1:
                axis.set_xlabel("Sample")
    axes[0, 0].legend()
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"{name}.png", dpi=130)
    plt.close(figure)
