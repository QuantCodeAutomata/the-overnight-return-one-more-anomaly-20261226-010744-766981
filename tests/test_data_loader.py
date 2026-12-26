"""Parsing of provider answers and listing rules."""

import pandas as pd
import pytest

from data.data_loader import exchange_of, is_company_stock, tidy_bars

STAMPS = ["2005-01-03T05:00:00+00:00", "2005-07-05T04:00:00+00:00"]


def test_tidy_bars_reads_prefixed_and_alias_columns() -> None:
    wide = pd.DataFrame({"timestamp": STAMPS})
    for prefix in ("AAA", "bbb"):
        for field in ("open", "high", "low", "close", "volume"):
            wide[f"{prefix}_{field}"] = [1.0, None if prefix == "bbb" else 2.0]
    details = [
        {"ticker": "AAA", "alias": "aaa"}, {"ticker": "BBB", "alias": "bbb"},
        {"ticker": "CCC", "error": {"message": "no data"}},
    ]
    bars = tidy_bars(wide, details)
    assert bars["ticker"].tolist() == ["AAA", "AAA", "BBB"]
    assert bars["date"].tolist()[:2] == [pd.Timestamp("2005-01-03"), pd.Timestamp("2005-07-05")]


@pytest.mark.parametrize("ticker, venue, expected", [
    ("IBM", "XNYS", "NYSE"), ("IMO", "XASE", "AMEX"), ("MSFT", None, "NASDAQ"),
    ("SPX", None, None), ("XYZ", "ARCX", None),
])
def test_exchange_mapping(ticker: str, venue: str | None, expected: str | None) -> None:
    assert exchange_of(ticker, venue) == expected


@pytest.mark.parametrize("ticker, name, kind, exchange, expected", [
    ("IBM", "INTL BUSINESS MACHINES", "CS", "NYSE", True),
    ("SPY", "SPDR TRUST SERIES 1", None, "AMEX", False),
    ("ABCpA", "ABC PFD A", None, "NYSE", False),
    ("MSFT", "MICROSOFT CORP", None, "NASDAQ", True),
    ("ABCDW", "ABCD INC", None, "NASDAQ", False),
    ("IMO", "IMPERIAL OIL LTD", None, "AMEX", True),
])
def test_company_stock_filter(
    ticker: str, name: str, kind: str | None, exchange: str, expected: bool
) -> None:
    assert is_company_stock(ticker, name, kind, exchange) is expected
