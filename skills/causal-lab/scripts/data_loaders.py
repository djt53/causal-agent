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


# --- Generic fetcher (any public CSV/TSV/JSON URL) --------------------------

def fetch_url(
    url: str,
    fmt: str = "auto",
    json_path: Optional[str] = None,
    max_bytes: int = 50_000_000,
) -> tuple[pd.DataFrame, dict]:
    """Fetch an arbitrary public data URL and parse it into a DataFrame.

    Generalizes the curated adapters: the connector backend has full network, so
    it can retrieve any CSV/TSV/JSON endpoint the user's Claude discovers (ref:
    decision 008). Discovery stays on the user's side (web search finds the URL);
    fetching + parsing happens here.

    Args:
        url: the data URL (CSV, TSV, or JSON / JSON data-API).
        fmt: 'auto' (detect from content-type, extension, then content), or an
            explicit 'csv' / 'tsv' / 'json'.
        json_path: for JSON, a dot-separated path to the records array/object
            (e.g. 'observations' for FRED's API, 'data.rows' for nested shapes).
        max_bytes: hard cap on the download size.

    Returns:
        (df, meta) where meta = {'format', 'content_type', 'source_url'}.
    Raises:
        RuntimeError on a fetch failure; ValueError if the body can't be parsed.
    """
    text, content_type = _http_get_meta(url, max_bytes=max_bytes)
    resolved = _resolve_fmt(fmt, url, content_type, text)
    if resolved == "json":
        df = _json_to_frame(text, json_path)
    else:
        sep = "\t" if resolved == "tsv" else ","
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep)
        except Exception as e:  # noqa: BLE001
            raise ValueError(
                f"could not parse the body as {resolved.upper()} ({e}). If it is "
                f"actually JSON, pass fmt='json' (and json_path to the records)."
            ) from e
    if df.shape[1] == 0 or df.shape[0] == 0:
        raise ValueError(
            f"parsed an empty table from {url} (format={resolved}). Check the URL, "
            f"the format, or pass json_path to the records array."
        )
    return df, {"format": resolved, "content_type": content_type, "source_url": url}


def _resolve_fmt(fmt: str, url: str, content_type: str, text: str) -> str:
    fmt = (fmt or "auto").lower()
    if fmt in ("csv", "tsv", "json"):
        return fmt
    ct = (content_type or "").lower()
    low = url.lower().split("?", 1)[0]
    if "json" in ct or low.endswith(".json"):
        return "json"
    if "tab-separated" in ct or low.endswith((".tsv", ".tab")):
        return "tsv"
    if "csv" in ct or low.endswith(".csv"):
        return "csv"
    # Sniff the body: leading { or [ => JSON; else guess delimiter from the header.
    head = text.lstrip()[:1]
    if head in ("{", "["):
        return "json"
    first_line = text.lstrip().split("\n", 1)[0]
    if "\t" in first_line and first_line.count("\t") >= first_line.count(","):
        return "tsv"
    return "csv"


def _json_to_frame(text: str, json_path: Optional[str]) -> pd.DataFrame:
    import json as _json

    try:
        obj = _json.loads(text)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"body is not valid JSON ({e}).") from e

    if json_path:
        for key in json_path.split("."):
            if isinstance(obj, dict):
                if key not in obj:
                    raise ValueError(
                        f"json_path '{json_path}' not found: key '{key}' missing. "
                        f"Top-level keys: {list(obj)[:10]}."
                    )
                obj = obj[key]
            elif isinstance(obj, list):
                obj = obj[int(key)]
            else:
                raise ValueError(f"json_path '{json_path}' goes past a scalar at '{key}'.")

    if isinstance(obj, list):
        return pd.json_normalize(obj)
    if isinstance(obj, dict):
        # Prefer a single records-style list value (e.g. {"observations": [...]}).
        list_vals = {k: v for k, v in obj.items() if isinstance(v, list) and v}
        if len(list_vals) == 1:
            only = next(iter(list_vals.values()))
            if all(isinstance(x, dict) for x in only):
                return pd.json_normalize(only)
        # Else treat it as columnar {col: [...]} or a single record.
        try:
            return pd.json_normalize(obj)
        except Exception as e:  # noqa: BLE001
            raise ValueError(
                f"could not turn the JSON object into a table ({e}). Pass json_path "
                f"to the records array (top-level keys: {list(obj)[:10]})."
            ) from e
    raise ValueError("JSON did not contain an array or object of records.")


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
    text, _ = _http_get_meta(url, timeout=timeout)
    return text


def _http_get_meta(url: str, timeout: int = 30, max_bytes: int = 50_000_000) -> tuple[str, str]:
    """HTTP GET returning (decoded_text, content_type). Caps the body at max_bytes
    and raises a clear error on failure (the connector backend has full network, so
    a failure here is a bad URL / host, not an egress limit)."""
    import urllib.error
    import urllib.request

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "causal-agent/poc"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            content_type = resp.headers.get_content_type()
            raw = resp.read(max_bytes + 1)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RuntimeError(
            f"fetch of {url} failed ({e}). Check the URL is reachable and public; "
            f"for a keyed API, supply the key in the URL or ask the user."
        ) from e
    if len(raw) > max_bytes:
        raise RuntimeError(
            f"{url} is larger than the {max_bytes:,}-byte cap; narrow the query "
            f"(a date range or fewer columns) or point at a smaller export."
        )
    charset = "utf-8"
    return raw.decode(charset, errors="replace"), content_type
