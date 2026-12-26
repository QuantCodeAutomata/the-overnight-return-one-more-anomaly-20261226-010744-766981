"""Market data for the experiments.

Daily bars come from the QuantX Dataloader REST API; the listing snapshot,
share counts and split events come from the Massive REST API. Downloads are
cached outside the repository.
"""

import hashlib
import io
import json
import logging
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

LOGGER = logging.getLogger(__name__)

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
LOAD_CHUNK = 300  # listed tickers held in memory at full width at a time
PRICE_DECIMALS = 6  # adjusted prices of heavily split stocks are small
RETRY_STATUSES = {429, 500, 502, 503, 504}
CACHE_DIR = Path(tempfile.gettempdir()) / "overnight_return_cache"

EQUITY_TYPES = {"CS", "ADRC"}
# Listings without a type code are screened by symbol and name.
NASDAQ_NON_EQUITY_SUFFIX = set("PONMWRUZVEDCIHGT")
NON_EQUITY_NAME = re.compile(
    r"\bPFD\b|PREFERRED|\bWTS?\b|WARRANT|\bRIGHTS?\b|\bRTS\b|\bUNITS?\b(?!ED)"
    r"|\bNOTES?\b|\bNTS\b|\bNT\b|\bLKD\b|LINKED|\bSPARQS\b|\bELKS\b|\bMITTS\b"
    r"|\bSTRIDES\b|\bTARGETS\b|\bTIERS\b|STRUCTURED PROD|PRINC(IPAL)? PROT"
    r"|\bETF\b|ISHARES|POWERSHARES|INDEX (FUND|FD)|\bSPDRS?\b|HOLDRS|\bBONDS?\b"
    r"|\bDEB(ENTURES?)?\b|CAP(ITAL)? (TR|TRUST|TST)\b|TR(UST)? PFD|\bW\.?I\.?$",
    re.IGNORECASE,
)


class DataloaderError(RuntimeError):
    """A failed request or a load in which no ticker succeeded."""


def _key(name: str) -> str:
    """Read an API key from the environment or an uncommitted .env file."""
    load_dotenv()
    value = os.environ.get(name)
    if not value:
        raise DataloaderError(f"{name} must be set")
    return value


# --------------------------------------------------------------------------
# QuantX Dataloader: daily bars
# --------------------------------------------------------------------------
def _request(method: str, route: str, body: dict | None = None) -> dict:
    """Call one Dataloader route and return the parsed answer."""
    headers = {"Authorization": f"Bearer {_key('DATALOADER_API_KEY')}"}
    if route == "/fetch-ohlcvs":
        headers["X-Massive-Api-Key"] = _key("MASSIVE_API_KEY")
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in {429, 503, 504} or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def tidy_bars(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide answer columns to rows of date, ticker, open, high, low, close, volume."""
    # Daily bars are stamped at midnight New York time, stored in UTC.
    stamps = pd.to_datetime(wide["timestamp"], utc=True).dt.tz_convert("America/New_York")
    dates = stamps.dt.normalize().dt.tz_localize(None)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            names = (f"{ticker}_{field}", f"{alias}_{field}", field)
            name = next((n for n in names if n in wide.columns), None)
            if name is None:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
            columns[name] = field
        bars = wide[list(columns)].rename(columns=columns).astype("float64")
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "date", dates)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    return pd.concat(frames, ignore_index=True).sort_values(
        ["ticker", "date"], ignore_index=True
    )


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict]]:
    """Load one batch, from the cache when it is already there."""
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:20]
    path = CACHE_DIR / "bars" / f"{digest}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    try:
        answer = _request("POST", "/fetch-ohlcvs", request)
    except DataloaderError as error:
        # The service fails a request only when none of its tickers loads.
        if "HTTP 502" not in str(error) and "HTTP 404" not in str(error):
            raise
        details = [{"ticker": t, "error": {"message": str(error)}} for t in request["tickers"]]
        return pd.DataFrame(), details
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    bars = tidy_bars(_bars_of(answer, request, batch), details) if loaded else pd.DataFrame()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((bars, details), path)
    return bars, details


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily split-adjusted bars over the full inclusive window.

    Returns rows of date, ticker, open, high, low, close, volume sorted by
    ticker and date, and one row of load details per requested ticker
    (``ticker``, ``data_source``, ``security_id``, ``warnings``, ``error``).
    Raises when no ticker loads.
    """
    if not tickers:
        raise ValueError("tickers must not be empty")
    base: dict[str, Any] = {
        "timeframe": "1d",
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "price_decimals": PRICE_DECIMALS,
    }
    if identity_date:
        base["identity_date"] = identity_date
    unique = list(dict.fromkeys(tickers))
    batches = [unique[i:i + BATCH_SIZE] for i in range(0, len(unique), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**base, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [bars for bars, _ in results if not bars.empty]
    details = pd.DataFrame([
        {
            "ticker": d["ticker"],
            "data_source": d.get("data_source"),
            "security_id": d.get("security_id"),
            "warnings": json.dumps(d["warnings"]) if d.get("warnings") else None,
            "error": (d.get("error") or {}).get("message"),
        }
        for _, batch in results for d in batch
    ])
    if not frames:
        raise DataloaderError(f"No ticker loaded: {details['error'].iloc[0]}")
    return pd.concat(frames, ignore_index=True), details


# --------------------------------------------------------------------------
# Massive REST: listing snapshot, share counts, splits
# --------------------------------------------------------------------------
def _massive(url: str, params: dict | None = None) -> dict:
    """One Massive REST call with bounded retries; returns {} for HTTP 404."""
    headers = {"Authorization": f"Bearer {_key('MASSIVE_API_KEY')}"}
    target = url if url.startswith("http") else MASSIVE_ROOT + url
    for attempt in range(5):
        response = requests.get(target, params=params, headers=headers, timeout=120)
        if response.status_code not in RETRY_STATUSES or attempt == 4:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2**attempt))
    if response.status_code == 404:
        return {}
    response.raise_for_status()
    return response.json()


def _massive_pages(path: str, params: dict) -> list[dict]:
    """All result rows of a paginated Massive endpoint."""
    page = _massive(path, params)
    rows, seen = list(page.get("results", [])), set()
    while page.get("next_url"):
        if page["next_url"] in seen:
            raise DataloaderError(f"{path}: repeated page")
        seen.add(page["next_url"])
        page = _massive(page["next_url"])
        rows.extend(page.get("results", []))
    if not rows:
        raise DataloaderError(f"{path}: empty result")
    return rows


def _cached_frame(name: str, build: Any) -> pd.DataFrame:
    """Return the cached table ``name`` or build and cache it."""
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    frame = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(path)
    return frame


def exchange_of(ticker: str, primary_exchange: str | None) -> str | None:
    """Map a listing to NYSE, AMEX or NASDAQ, or None for other venues.

    The provider leaves ``primary_exchange`` empty for Nasdaq listings before
    late 2010; only Nasdaq symbols had four or more letters at that time.
    """
    known = {"XNYS": "NYSE", "XASE": "AMEX", "XNAS": "NASDAQ"}
    if primary_exchange:
        return known.get(primary_exchange)
    return "NASDAQ" if len(ticker.split(".")[0]) >= 4 else None


def is_company_stock(ticker: str, name: str, security_type: str | None, exchange: str) -> bool:
    """Whether a listing is a company's stock rather than a preferred, note, unit or ETF."""
    if re.search(r"[a-z]", ticker):  # preferred and when-issued listings
        return False
    if security_type:
        return security_type in EQUITY_TYPES
    if NON_EQUITY_NAME.search(name or ""):
        return False
    if exchange == "NASDAQ":
        root, _, suffix = ticker.partition(".")
        if suffix:
            return suffix not in NASDAQ_NON_EQUITY_SUFFIX
        return len(root) == 4 or root[4] not in NASDAQ_NON_EQUITY_SUFFIX
    return re.fullmatch(r"[A-Z]{1,3}(\.[A-K])?", ticker) is not None


def load_universe(as_of: str) -> pd.DataFrame:
    """Company stocks listed at ``as_of`` or delisted before it, by exchange.

    Columns: ticker, name, exchange, cik, active, identity_date. The identity
    date of a delisted name is its last trading date.
    """
    def build() -> pd.DataFrame:
        rows = []
        for active in ("true", "false"):
            rows += _massive_pages("/v3/reference/tickers", {
                "date": as_of, "market": "stocks", "active": active, "limit": 1000,
            })
        frame = pd.DataFrame(rows).replace({np.nan: None})
        frame["exchange"] = [
            exchange_of(t, x) for t, x in zip(frame["ticker"], frame["primary_exchange"])
        ]
        frame = frame[frame["exchange"].notna()]
        keep = [
            is_company_stock(t, n, s, x)
            for t, n, s, x in zip(frame["ticker"], frame["name"], frame["type"], frame["exchange"])
        ]
        frame = frame[keep].copy()
        frame["identity_date"] = frame["delisted_utc"].str[:10].where(~frame["active"].astype(bool), as_of)
        frame = frame[frame["identity_date"].notna() & (frame["identity_date"] <= as_of)]
        columns = ["ticker", "name", "exchange", "cik", "active", "identity_date"]
        return frame[columns].drop_duplicates("ticker").sort_values("ticker", ignore_index=True)

    return _cached_frame(f"universe_{as_of}", build)


def _snapshot_shares(tickers: pd.Series, dates: pd.Series) -> pd.Series:
    """Recorded share-class count of each ticker as of its date (NaN if absent)."""
    def one(item: tuple[str, str]) -> float:
        row = _massive(f"/v3/reference/tickers/{item[0]}", {"date": item[1]}).get("results", {})
        return row.get("share_class_shares_outstanding") or np.nan

    with ThreadPoolExecutor(8) as pool:
        return pd.Series(list(pool.map(one, zip(tickers, dates))), index=tickers.index, dtype=float)


def _filing_shares(as_of: str) -> pd.Series:
    """Earliest reported basic share count by CIK, on the split basis of ``as_of``.

    Reported counts are restated to the current split basis, so the splits
    executed after ``as_of`` are divided out.
    """
    statements = pd.DataFrame(_massive_pages("/stocks/financials/v1/income-statements", {
        "timeframe": "quarterly", "period_end.gte": "2009-01-01",
        "period_end.lte": "2011-12-31", "limit": 50000,
    }))
    statements = statements.dropna(subset=["basic_shares_outstanding", "cik"])
    statements = statements[statements["basic_shares_outstanding"] > 0]
    first = statements.sort_values(["period_end", "filing_date"]).drop_duplicates("cik").copy()
    splits = pd.DataFrame(_massive_pages("/stocks/v1/splits", {
        "execution_date.gt": as_of, "limit": 5000,
    }))
    factor = (splits["split_to"] / splits["split_from"]).groupby(splits["ticker"]).prod()
    first["ticker"] = [t[0] if isinstance(t, list) and t else None for t in first["tickers"]]
    later = first["ticker"].map(factor).fillna(1.0)
    return (first["basic_shares_outstanding"] / later).set_axis(first["cik"])


def load_shares(universe: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Shares outstanding of each universe ticker on the split basis of ``as_of``.

    Columns: ticker, shares, shares_source ("listing snapshot", "first filing"
    or None). The listing snapshot is preferred because it is dated in the sample.
    """
    def build() -> pd.DataFrame:
        frame = universe[["ticker", "cik"]].copy()
        snapshot = _snapshot_shares(universe["ticker"], universe["identity_date"])
        filing = universe["cik"].map(_filing_shares(as_of))
        frame["shares"] = snapshot.fillna(filing)
        frame["shares_source"] = np.where(
            snapshot.notna(), "listing snapshot", np.where(filing.notna(), "first filing", None)
        )
        return frame.drop(columns="cik")

    digest = hashlib.sha256(",".join(universe["ticker"]).encode()).hexdigest()[:12]
    return _cached_frame(f"shares_{as_of}_{digest}", build)


# --------------------------------------------------------------------------
# Shared entry points of the experiments
# --------------------------------------------------------------------------
def load_stock_bars(
    universe: pd.DataFrame, start_date: str, end_date: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bars of the whole universe over one window.

    Returns rows of ticker, date, open, close (split- and dividend-adjusted),
    close_split (split-adjusted only) and volume, and the load details per
    ticker. Delisted names are requested with an identity date within their
    trading life, and a security listed under two symbols is kept once.
    """
    ordered = universe.sort_values(
        ["active", "identity_date", "ticker"], ascending=[False, True, True]
    )
    # Shared ticker codes and single precision keep the full window in memory.
    dtypes = {"ticker": pd.CategoricalDtype(sorted(ordered["ticker"]))}
    dtypes.update({c: "float32" for c in ("open", "close", "close_split", "volume")})
    frames, details = [], []
    for active, group in ordered.groupby("active", sort=False):
        # Listed names share the snapshot date; delisted ones are grouped by last date.
        step = LOAD_CHUNK if active else BATCH_SIZE
        for i in range(0, len(group), step):
            part = group.iloc[i:i + step]
            tickers, identity = part["ticker"].tolist(), part["identity_date"].min()
            try:
                bars, info = load_ohlcv(tickers, start_date, end_date, identity_date=identity)
            except DataloaderError as error:
                if "No ticker loaded" not in str(error):
                    raise
                details.append(pd.DataFrame({"ticker": tickers, "error": str(error)}))
                continue
            split_only, _ = load_ohlcv(
                tickers, start_date, end_date, adjust_dividends=False, identity_date=identity
            )
            split_only = split_only[["ticker", "date", "close"]].rename(
                columns={"close": "close_split"}
            )
            bars = bars[["ticker", "date", "open", "close", "volume"]]
            merged = bars.merge(split_only, on=["ticker", "date"], validate="1:1")
            frames.append(merged.astype(dtypes))
            details.append(info)
    if not frames:
        raise DataloaderError("No ticker of the universe loaded")
    info = pd.concat(details, ignore_index=True)
    info["duplicate"] = info["security_id"].notna() & info.duplicated("security_id")
    bars = pd.concat(frames, ignore_index=True)
    bars = bars[~bars["ticker"].isin(info.loc[info["duplicate"], "ticker"])]
    return bars.sort_values(["ticker", "date"], ignore_index=True), info


def load_market_bars(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Daily bars of the market instrument, not adjusted for dividends.

    The S&P index level excludes dividends, so its tracker is loaded the same way.
    """
    bars, _ = load_ohlcv([ticker], start_date, end_date, adjust_dividends=False)
    return bars[["date", "open", "close"]]
