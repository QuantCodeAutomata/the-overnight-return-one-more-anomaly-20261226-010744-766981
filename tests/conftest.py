"""Fixtures: a simulated market with known coefficients and a cached market-data slice."""

import os

import numpy as np
import pandas as pd
import pytest

from data import data_loader
from src import config
from src.panel import build_panel

TRUE_SLOPES = {"ON": -0.35, "lagID": 0.05, "lagON": -0.08}
TRUE_BETA = 0.6


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of the tests that call the market-data APIs."""
    config.addinivalue_line("markers", "market_data: uses the live market-data APIs")


def simulate_market(n_stocks: int = 60, n_days: int = 260, seed: int = 7) -> dict:
    """Bars whose intraday returns follow the regression of Exhibit 3 exactly up to noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2001-01-01", periods=n_days)
    market = rng.normal(0, 1, n_days)
    overnight = rng.normal(0, 1, (n_days, n_stocks))
    intraday = np.zeros((n_days, n_stocks))
    noise = rng.normal(0, 1, (n_days, n_stocks))
    for t in range(n_days):
        previous_id = intraday[t - 1] if t else 0.0
        previous_on = overnight[t - 1] if t else 0.0
        intraday[t] = (
            TRUE_BETA * market[t] + TRUE_SLOPES["ON"] * overnight[t]
            + TRUE_SLOPES["lagID"] * previous_id + TRUE_SLOPES["lagON"] * previous_on + noise[t]
        )
    growth = (1 + overnight / 100) * (1 + intraday / 100)
    close = 20 * np.cumprod(growth, axis=0)
    open_ = close / (1 + intraday / 100)
    tickers = [f"S{i:03d}" for i in range(n_stocks)]
    bars = pd.DataFrame({
        "ticker": np.repeat(tickers, n_days),
        "date": np.tile(days, n_stocks),
        "open": open_.T.ravel(),
        "close": close.T.ravel(),
        "close_split": close.T.ravel(),
        "volume": 1e5,
    })
    level = 100 * np.cumprod(1 + market / 100)
    return {
        "bars": bars,
        "market": pd.DataFrame({"date": days, "open": level, "close": level}),
        "exchanges": pd.Series([config.EXCHANGES[i % 3] for i in range(n_stocks)], index=tickers),
        # Narrow enough for every simulated share count to pass the plausibility check.
        "shares": pd.Series(rng.lognormal(16, 0.5, n_stocks), index=tickers),
    }


@pytest.fixture(scope="session")
def market() -> dict:
    """Simulated bars, market bars, exchanges and share counts."""
    return simulate_market()


@pytest.fixture(scope="session")
def panel(market: dict) -> pd.DataFrame:
    """Panel of the simulated market without winsorization."""
    return build_panel(
        market["bars"], market["exchanges"], market["shares"], market["market"], winsor_tail=0.0
    )


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> dict:
    """Real bars of nine stocks, three per exchange, for 2004-2005."""
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY and MASSIVE_API_KEY are not set")
    path = request.config.cache.mkdir("market_slice") / "slice.pkl"
    if not path.exists():
        exchanges = {
            "IBM": "NYSE", "GE": "NYSE", "GLT": "NYSE", "IMO": "AMEX", "BTI": "AMEX",
            "CVR": "AMEX", "MSFT": "NASDAQ", "CSCO": "NASDAQ", "PLXS": "NASDAQ",
        }
        universe = pd.DataFrame({
            "ticker": list(exchanges), "exchange": list(exchanges.values()),
            "active": True, "identity_date": config.UNIVERSE_DATE,
        })
        bars, details = data_loader.load_stock_bars(universe, "2004-01-01", config.BARS_END)
        spy = data_loader.load_market_bars(config.MARKET_TICKER, "2004-01-01", config.BARS_END)
        pd.to_pickle({"bars": bars, "details": details, "market": spy, "universe": universe}, path)
    return pd.read_pickle(path)
