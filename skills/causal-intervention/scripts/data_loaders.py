"""
Data loaders for causal-impact analysis: local files + a small set of CURATED
public sources, so a user need not always bring their own CSV.

IMPORTANT — sandbox network caveat (ref: decision 003 / poc-scope.md):
The code-execution container has LIMITED outbound network. Whether these HTTP
loaders work IN-CONTAINER is an open empirical question (see harness/egress_probe.py).
Two supported paths:
  (A) direct in-container fetch (this module) — works only if egress is allowed;
  (B) the agent uses the web_fetch tool to retrieve the data, writes it to a file
      in the container, then calls load_csv() on that file.
The Skill instructs the agent to try (A) and fall back to (B).

Curated sources are intentionally few and stable. Open-web arbitrary scraping is
OUT OF SCOPE for the PoC.

Runtime dependency: pandas (pre-installed).
"""
from __future__ import annotations

import io
from typing import Optional

import pandas as pd


def load_csv(path_or_buffer, date_col: str = "date") -> pd.DataFrame:
    """Load a local CSV (or an in-memory buffer the agent already fetched)."""
    df = pd.read_csv(path_or_buffer)
    return df


# --- Curated public adapters ------------------------------------------------

def load_fred(series_id: str, api_key: Optional[str] = None) -> pd.DataFrame:
    """Federal Reserve Economic Data (FRED) — a single economic series.

    Returns columns ['date', <series_id>]. Requires network egress OR the agent
    to have fetched the CSV via web_fetch and passed it to load_csv().
    FRED offers a keyless CSV endpoint per series (fredgraph.csv?id=...).
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    raw = _http_get(url)
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ["date", series_id]
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df


def load_owid(dataset_url: str) -> pd.DataFrame:
    """Our World in Data — pass a grapher CSV URL (…/grapher/<slug>.csv)."""
    raw = _http_get(dataset_url)
    return pd.read_csv(io.StringIO(raw))


def load_yahoo(ticker: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Daily adjusted close prices from Yahoo Finance (via yfinance; free, no key).
    Returns ['date', <TICKER>].

    Symbols: US stocks are the bare ticker (e.g. 'NVDA', 'KO'); indices use a '^'
    prefix (e.g. '^GSPC' = S&P 500, '^IXIC' = Nasdaq Composite). Pass start/end
    (ISO dates) to bound the pull to a window around your event — recommended, since
    a stock event only needs a year or two of history, not the full series.

    (yfinance handles Yahoo's cookie/crumb/retry; the simpler keyless CSV endpoints
    like Stooq are now behind bot challenges, so this is the reliable free path.)
    """
    import yfinance as yf  # lazy: only the connector backend has this / has network

    kw = dict(interval="1d", progress=False, auto_adjust=True)
    df = (yf.download(ticker, start=start, end=end, **kw) if (start or end)
          else yf.download(ticker, period="2y", **kw))
    if df is None or len(df) == 0:
        raise RuntimeError(
            f"no data returned for '{ticker}'. Check the symbol (US stock e.g. 'NVDA'; "
            f"index e.g. '^GSPC'), or paste the CSV instead."
        )
    close = df["Close"]
    if hasattr(close, "columns"):  # yfinance MultiIndex -> single-column frame
        close = close.iloc[:, 0]
    out = close.reset_index()
    out.columns = ["date", ticker.strip().upper()]
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out


CURATED_SOURCES = {
    "fred": {
        "loader": "load_fred",
        "desc": "US economic time series (unemployment, CPI, retail sales, etc.)",
        "example": "load_fred('UNRATE')",
    },
    "owid": {
        "loader": "load_owid",
        "desc": "Our World in Data grapher datasets (health, energy, economy)",
        "example": "load_owid('https://ourworldindata.org/grapher/<slug>.csv')",
    },
    "yahoo": {
        "loader": "load_yahoo",
        "desc": "Daily stock & index close prices via Yahoo/yfinance (free, no key) — "
                "e.g. NVDA, AAPL, ^GSPC",
        "example": "load_yahoo('NVDA', start='2024-06-01', end='2025-04-01')",
    },
}


def _http_get(url: str, timeout: int = 30) -> str:
    """Best-effort in-container HTTP GET. Raises a clear error if egress is blocked
    so the agent can fall back to the web_fetch path."""
    import urllib.error
    import urllib.request

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "causal-agent/poc"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.read().decode("utf-8")
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(
            f"in-container fetch of {url} failed ({e}). The sandbox likely has "
            f"no outbound network for this host. Fall back: use the web_fetch "
            f"tool to retrieve the data, save it to a file, then load_csv() it."
        ) from e
