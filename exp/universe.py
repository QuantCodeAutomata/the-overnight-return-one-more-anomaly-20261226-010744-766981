"""Coverage of the stock universe: listings and share counts by exchange."""

import logging

from src.panel import universe_summary
from src.report import save_table


def main() -> None:
    """Save the number of stocks and available share counts per exchange."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    save_table(universe_summary(), "universe_summary")


if __name__ == "__main__":
    main()
