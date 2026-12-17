"""Market data fetcher and SQLite OHLCV cache for NSE stocks."""

from __future__ import annotations

import io
import logging
import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from config import DB_PATH, TradingConfig

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")
DOWNLOAD_BATCH_SIZE = 40
# A symbol with fewer cached bars than this is treated as never downloaded.
MIN_CACHED_BARS = 30
# niftyindices.com rejects requests without a browser user agent.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

NIFTY_500_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

# Fallback liquid + high-swing NSE universe if niftyindices.com is unreachable
FALLBACK_NSE_SYMBOLS = [
    "OLAELEC.NS", "SUZLON.NS", "PAYTM.NS", "IREDA.NS", "RVNL.NS", "IRFC.NS",
    "BSE.NS", "CDSL.NS", "HAL.NS", "KPITTECH.NS", "TATAMOTORS.NS", "YESBANK.NS",
    "HUDCO.NS", "COCHINSHIP.NS", "MAZDOCK.NS", "BEL.NS", "BDL.NS", "TRENT.NS",
    "ZOMATO.NS", "ETERNAL.NS", "DIXON.NS", "KAYNES.NS", "TATAELXSI.NS", "PERSISTENT.NS",
    "COFORGE.NS", "MPHASIS.NS", "ADANIPOWER.NS", "ADANIGREEN.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "TATAPOWER.NS", "TATASTEEL.NS", "JSWSTEEL.NS", "SAIL.NS",
    "VEDL.NS", "HINDALCO.NS", "NMDC.NS", "COALINDIA.NS", "ONGC.NS", "GAIL.NS",
    "BHEL.NS", "NHPC.NS", "SJVN.NS", "PFC.NS", "RECLTD.NS", "CANBK.NS",
    "BANKBARODA.NS", "PNB.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS", "FEDERALBNK.NS",
    "INDUSINDBK.NS", "BANDHANBNK.NS", "RBLBANK.NS", "ANGELONE.NS", "MCX.NS",
    "IEX.NS", "POLICYBZR.NS", "NYKAA.NS", "DELHIVERY.NS", "INDIGO.NS",
    "LODHA.NS", "PRESTIGE.NS", "GODREJPROP.NS", "OBEROIRLTY.NS", "DLF.NS",
    "POLYCAB.NS", "KEI.NS", "HAVELLS.NS", "VOLTAS.NS", "BLUESTARCO.NS",
    "CHAMBLFERT.NS", "DEEPAKNTR.NS", "NAVINFLUOR.NS", "AARTIIND.NS", "LAURUSLABS.NS",
    "GRANULES.NS", "AUROPHARMA.NS", "BIOCON.NS", "GLENMARK.NS", "LUPIN.NS",
    "RELIANCE.NS", "INFY.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
    "AXISBANK.NS", "BAJFINANCE.NS", "BHARTIARTL.NS", "LT.NS",
]


def ensure_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Initialize SQLite database tables if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ohlcv (
            ticker TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            PRIMARY KEY (ticker, date)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sync_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS universe_symbols (
            ticker TEXT PRIMARY KEY,
            company_name TEXT,
            industry TEXT,
            source TEXT
        )
        """
    )
    conn.commit()
    return conn


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _meta_value(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta_value(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO sync_meta (key, value) VALUES (?, ?)", (key, value))


def download_nifty500_symbols() -> pd.DataFrame:
    """Fetch the Nifty 500 constituent list; empty when the site is unreachable or changed."""
    try:
        resp = requests.get(NIFTY_500_CSV_URL, headers=BROWSER_HEADERS, timeout=15)
        resp.raise_for_status()
        listing = pd.read_csv(io.StringIO(resp.text))
    except (requests.RequestException, pd.errors.ParserError) as exc:
        logger.warning("Nifty 500 list download failed, using cached list: %s", exc)
        return pd.DataFrame()
    if "Symbol" not in listing.columns:
        logger.warning("Nifty 500 list has no Symbol column; columns were %s", list(listing.columns))
        return pd.DataFrame()

    symbols = listing["Symbol"].astype(str).str.strip()
    keep = (symbols != "") & (symbols.str.lower() != "nan")

    def text_column(name: str, default: pd.Series | str) -> pd.Series | str:
        return listing[name].astype(str)[keep] if name in listing.columns else default

    return pd.DataFrame(
        {
            "ticker": symbols[keep] + ".NS",
            "company_name": text_column("Company Name", symbols[keep]),
            "industry": text_column("Industry", "Unknown"),
            "source": "nifty500",
        }
    ).drop_duplicates(subset=["ticker"]).reset_index(drop=True)


def fetch_nifty500_symbols(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Nifty 500 constituents, downloaded at most once a day.

    The app asks for this list on every Streamlit rerun (every widget click), so the
    answer for today is served from SQLite instead of a network request each time.
    """
    conn = ensure_db(db_path)
    try:
        cached = pd.read_sql("SELECT * FROM universe_symbols", conn)
        if not cached.empty and _meta_value(conn, "nifty500_list_checked") == _today():
            return cached

        fresh = download_nifty500_symbols()
        if not fresh.empty:
            conn.execute("DELETE FROM universe_symbols WHERE source = 'nifty500'")
            fresh.to_sql("universe_symbols", conn, if_exists="append", index=False)
        if not fresh.empty or not cached.empty:
            # A failed download is also stamped: the index changes twice a year, so a
            # day-old list is better than a failing request on every page interaction.
            _set_meta_value(conn, "nifty500_list_checked", _today())
            conn.commit()
            return fresh if not fresh.empty else cached
    finally:
        conn.close()

    return pd.DataFrame(
        [
            {
                "ticker": t,
                "company_name": t.replace(".NS", ""),
                "industry": "Mixed",
                "source": "fallback",
            }
            for t in FALLBACK_NSE_SYMBOLS
        ]
    )


def normalize_ticker(symbol: str) -> str:
    """Upper-case a user-typed symbol and default it to the NSE suffix."""
    cleaned = symbol.strip().upper()
    if not cleaned or cleaned.endswith((".NS", ".BO")) or cleaned.startswith("^"):
        return cleaned
    return f"{cleaned}.NS"


def get_target_tickers(
    cfg: TradingConfig,
    custom_tickers: list[str] | None = None,
    max_nifty_symbols: int | None = None,
    db_path: Path = DB_PATH,
) -> tuple[list[str], pd.DataFrame]:
    """Return deduplicated list of NSE tickers (custom watchlist + Nifty 500) and metadata."""
    meta_df = fetch_nifty500_symbols(db_path=db_path)
    if max_nifty_symbols is not None and max_nifty_symbols > 0:
        meta_df = meta_df.head(max_nifty_symbols).copy()

    custom = custom_tickers if custom_tickers is not None else cfg.custom_watchlist
    normalized_custom = [t for t in map(normalize_ticker, custom) if t]

    existing = set(meta_df["ticker"].tolist())
    extra_rows = [
        {
            "ticker": t,
            "company_name": t.replace(".NS", ""),
            "industry": "Custom Watchlist",
            "source": "custom",
        }
        for t in normalized_custom
        if t not in existing
    ]
    if extra_rows:
        meta_df = pd.concat([pd.DataFrame(extra_rows), meta_df], ignore_index=True)

    # Mark watchlist priority
    custom_set = set(normalized_custom)
    meta_df["is_watchlist"] = meta_df["ticker"].isin(custom_set)
    tickers = meta_df["ticker"].tolist()
    return tickers, meta_df


def ticker_columns(downloaded: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """One ticker's columns from a yfinance download, whichever way it nested them."""
    if not isinstance(downloaded.columns, pd.MultiIndex):
        return downloaded
    if ticker in downloaded.columns.get_level_values(0):
        return downloaded[ticker]
    if ticker in downloaded.columns.get_level_values(1):
        return downloaded.xs(ticker, axis=1, level=1)
    return None


def normalize_ohlcv(downloaded: pd.DataFrame | None, ticker: str) -> pd.DataFrame | None:
    """Clean one ticker of a yfinance download into [ticker, date, open, high, low, close, volume] rows."""
    if downloaded is None or downloaded.empty:
        return None
    sub = ticker_columns(downloaded, ticker)
    if sub is None:
        return None

    sub = sub.rename(columns={c: str(c).lower().strip() for c in sub.columns})
    if not set(OHLCV_COLUMNS) <= set(sub.columns):
        return None

    sub = sub[list(OHLCV_COLUMNS)].dropna(subset=list(PRICE_COLUMNS))
    sub = sub[(sub["close"] > 0) & (sub["high"] >= sub["low"])]
    if sub.empty:
        return None

    dates = pd.DatetimeIndex(sub.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    return pd.DataFrame(
        {
            "ticker": ticker,
            "date": dates.strftime("%Y-%m-%d"),
            **{col: sub[col].to_numpy() for col in PRICE_COLUMNS},
            "volume": sub["volume"].fillna(0.0).to_numpy(),
        }
    )


def download_daily_bars(tickers: list[str], start_date: str) -> pd.DataFrame | None:
    """One yfinance request for a batch; None when the request itself fails."""
    try:
        return yf.download(
            tickers=tickers if len(tickers) > 1 else tickers[0],
            start=start_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception:  # yfinance raises many unrelated error types; one bad batch must not stop the sync
        logger.exception("price download failed for a batch of %d tickers", len(tickers))
        return None


def stale_symbols(conn: sqlite3.Connection, symbols: list[str]) -> list[str]:
    """Symbols whose cached history is missing, too short, or older than yesterday."""
    fresh_cutoff = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    fresh = {
        row[0]
        for row in conn.execute(
            "SELECT ticker FROM ohlcv GROUP BY ticker HAVING MAX(date) >= ? AND COUNT(*) >= ?",
            (fresh_cutoff, MIN_CACHED_BARS),
        )
    }
    return [s for s in symbols if s not in fresh]


def sync_market_data(
    tickers: list[str],
    cfg: TradingConfig,
    force_refresh: bool = False,
    db_path: Path = DB_PATH,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, int]:
    """Download OHLCV history via yfinance and cache into SQLite."""
    conn = ensure_db(db_path)
    start_date = (datetime.now() - timedelta(days=365 * cfg.history_years + 30)).strftime("%Y-%m-%d")
    all_symbols = list(dict.fromkeys([cfg.nifty_ticker, cfg.vix_ticker, *tickers]))

    try:
        to_fetch = all_symbols if force_refresh else stale_symbols(conn, all_symbols)
        if not to_fetch:
            return {"fetched": 0, "skipped_cached": len(all_symbols)}

        batches = [
            to_fetch[i : i + DOWNLOAD_BATCH_SIZE] for i in range(0, len(to_fetch), DOWNLOAD_BATCH_SIZE)
        ]
        fetched_count = 0
        for b_num, batch in enumerate(batches, start=1):
            if progress_cb:
                progress_cb(
                    b_num / len(batches),
                    f"Downloading batch {b_num}/{len(batches)} ({len(batch)} stocks)...",
                )
            raw = download_daily_bars(batch, start_date)
            frames = [f for f in (normalize_ohlcv(raw, sym) for sym in batch) if f is not None]
            if not frames:
                continue

            fetched_count += len(frames)
            combined = pd.concat(frames, ignore_index=True)
            batch_tickers = [str(f["ticker"].iloc[0]) for f in frames]
            placeholders = ",".join("?" * len(batch_tickers))
            # Delete and insert commit together, so a crash cannot leave a ticker with no history.
            conn.execute(f"DELETE FROM ohlcv WHERE ticker IN ({placeholders})", batch_tickers)
            combined.to_sql("ohlcv", conn, if_exists="append", index=False)
            conn.commit()

        _set_meta_value(conn, "last_full_sync", _today())
        conn.commit()
        return {"fetched": fetched_count, "skipped_cached": len(all_symbols) - len(to_fetch)}
    finally:
        conn.close()


def load_cached_ohlcv(
    tickers: list[str] | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, pd.DataFrame]:
    """Load cached OHLCV DataFrames indexed by datetime."""
    query = "SELECT ticker, date, open, high, low, close, volume FROM ohlcv"
    params: list[str] = []
    if tickers:
        query += f" WHERE ticker IN ({','.join('?' * len(tickers))})"
        params = list(tickers)
    conn = ensure_db(db_path)
    try:
        rows = pd.read_sql(f"{query} ORDER BY ticker, date", conn, params=params)
    finally:
        conn.close()

    if rows.empty:
        return {}

    # The query already returns each ticker's rows in date order, so no per-ticker sort is needed.
    rows["date"] = pd.to_datetime(rows["date"], format="%Y-%m-%d")
    rows = rows.set_index("date")
    return {
        str(ticker): bars.drop(columns="ticker") for ticker, bars in rows.groupby("ticker", sort=False)
    }


def get_last_sync_date(db_path: Path = DB_PATH) -> str | None:
    """Return last full sync date string if available."""
    if not db_path.exists():
        return None
    conn = ensure_db(db_path)
    try:
        return _meta_value(conn, "last_full_sync")
    finally:
        conn.close()
