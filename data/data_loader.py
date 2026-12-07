"""Brent crude oil futures bars (close, high, low) through the QuantX Dataloader REST API."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
CACHE_DIR = Path("/tmp/tailrisk_cache")  # outside the repository; never committed
FIELDS = ("open", "high", "low", "close", "volume")


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a malformed answer."""


def _fetch(ticker: str, start_date: str, end_date: str) -> dict:
    load_dotenv()
    key = os.environ.get("DATALOADER_API_KEY")
    if not key:
        raise DataloaderError("DATALOADER_API_KEY must be set")
    body = {"tickers": [ticker], "timeframe": "1d", "start_date": start_date, "end_date": end_date,
            "source": "yahoo", "adjust_dividends": False}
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
    resp = requests.post(f"{API_ROOT}/fetch-ohlcvs", json=body, timeout=300,
                         headers={"Authorization": f"Bearer {key}"})
    if resp.status_code != 200:
        raise DataloaderError(f"fetch-ohlcvs: HTTP {resp.status_code}: {resp.text[:200]}")
    result = resp.json()["result"]
    if result.get("data_stored") or not result.get("ohlcv_df", {}).get("rows"):
        raise DataloaderError("fetch-ohlcvs returned no inline bars")
    return result


def load_brent(start_date: str = "2016-01-01", end_date: str = "2023-12-31",
               ticker: str = "BZ=F") -> tuple[pd.DataFrame, dict]:
    """Daily Brent futures bars indexed by date, with columns open, high, low, close, volume.

    Prices are not dividend-adjusted (futures). Returns the table and the ticker_details metadata.
    """
    key = hashlib.sha256(f"{ticker}{start_date}{end_date}".encode()).hexdigest()[:12]
    path, meta_path = CACHE_DIR / f"{key}.csv", CACHE_DIR / f"{key}.json"
    if path.exists() and meta_path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True), json.loads(meta_path.read_text())
    result = _fetch(ticker, start_date, end_date)
    df = pd.DataFrame(result["ohlcv_df"]["rows"])
    date_col = "Date" if "Date" in df.columns else "timestamp"
    df.index = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None).dt.normalize()
    df.index.name = "date"
    missing = [f for f in FIELDS if f not in df.columns]
    if missing:
        raise DataloaderError(f"missing fields {missing}")
    df = df[list(FIELDS)].astype(float).sort_index()
    meta = {"ticker_details": result.get("ticker_details"), "row_count": int(len(df))}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    meta_path.write_text(json.dumps(meta, default=str))
    return df, meta


def returns_and_range(bars: pd.DataFrame) -> pd.DataFrame:
    """r_t = 100*log(C_t/C_{t-1}) and R_t = 100*(log H_t - log L_t) (Section 5.1)."""
    if (bars[["high", "low", "close"]] <= 0).any().any():
        raise DataloaderError("non-positive prices cannot enter log returns")
    out = pd.DataFrame(index=bars.index)
    out["r"] = 100.0 * np.log(bars["close"]).diff()
    out["R"] = 100.0 * (np.log(bars["high"]) - np.log(bars["low"]))
    return out.dropna()


def load_brent_series(start_date: str = "2015-12-31", end_date: str = "2023-12-31") -> pd.DataFrame:
    """Percentage log returns r_t and log high-low range R_t of Brent futures (columns r, R, indexed by date)."""
    bars, _ = load_brent(start_date, end_date)
    return returns_and_range(bars)
