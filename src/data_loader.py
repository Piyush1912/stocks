"""Market data fetcher and SQLite OHLCV cache for NSE stocks."""

from __future__ import annotations

import io
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
import yfinance as yf

from config import DB_PATH, DEFAULT_CUSTOM_WATCHLIST, STORAGE_DIR, TradingConfig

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


def fetch_nifty500_symbols(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Download Nifty 500 constituent list (with cached/fallback support)."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        )
    }
    rows: list[dict[str, str]] = []
    try:
        resp = requests.get(NIFTY_500_CSV_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if "Symbol" in df.columns:
            for _, row in df.iterrows():
                sym = str(row["Symbol"]).strip()
                if not sym or sym.lower() == "nan":
                    continue
                rows.append(
                    {
                        "ticker": f"{sym}.NS",
                        "company_name": str(row.get("Company Name", sym)),
                        "industry": str(row.get("Industry", "Unknown")),
                        "source": "nifty500",
                    }
                )
    except Exception:
        pass

    conn = ensure_db(db_path)
    try:
        if rows:
            df_out = pd.DataFrame(rows).drop_duplicates(subset=["ticker"])
            conn.execute("DELETE FROM universe_symbols WHERE source = 'nifty500'")
            df_out.to_sql("universe_symbols", conn, if_exists="append", index=False)
            conn.commit()
            return df_out

        cached = pd.read_sql("SELECT * FROM universe_symbols", conn)
        if not cached.empty:
            return cached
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
    normalized_custom = []
    for t in custom:
        t_clean = t.strip().upper()
        if not t_clean:
            continue
        if not (t_clean.endswith(".NS") or t_clean.endswith(".BO") or t_clean.startswith("^")):
            t_clean = f"{t_clean}.NS"
        normalized_custom.append(t_clean)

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


def _extract_single_ohlcv(df_batch: pd.DataFrame, ticker: str, single_mode: bool) -> pd.DataFrame | None:
    """Normalize yfinance output into clean [date, open, high, low, close, volume] DataFrame."""
    if df_batch is None or df_batch.empty:
        return None

    try:
        if single_mode and not isinstance(df_batch.columns, pd.MultiIndex):
            sub = df_batch.copy()
        elif isinstance(df_batch.columns, pd.MultiIndex):
            lvl0 = df_batch.columns.get_level_values(0)
            lvl1 = df_batch.columns.get_level_values(1)
            if ticker in lvl0:
                sub = df_batch[ticker].copy()
            elif ticker in lvl1:
                sub = df_batch.xs(ticker, axis=1, level=1).copy()
            else:
                return None
        else:
            return None
    except Exception:
        return None

    sub = sub.rename(columns={c: str(c).lower().strip() for c in sub.columns})
    required = ["open", "high", "low", "close", "volume"]
    if not all(col in sub.columns for col in required):
        return None

    sub = sub[required].dropna(subset=["open", "high", "low", "close"]).copy()
    if sub.empty:
        return None

    sub["volume"] = sub["volume"].fillna(0.0)
    sub = sub[(sub["close"] > 0) & (sub["high"] >= sub["low"])]
    if sub.index.tz is not None:
        sub.index = sub.index.tz_localize(None)
    sub.index.name = "date"
    out = sub.reset_index()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["ticker"] = ticker
    return out[["ticker", "date", "open", "high", "low", "close", "volume"]]


def sync_market_data(
    tickers: list[str],
    cfg: TradingConfig,
    force_refresh: bool = False,
    db_path: Path = DB_PATH,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, int]:
    """Download OHLCV history via yfinance and cache into SQLite."""
    conn = ensure_db(db_path)
    today_str = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=365 * cfg.history_years + 30)).strftime("%Y-%m-%d")

    all_symbols = list(dict.fromkeys([cfg.nifty_ticker, cfg.vix_ticker] + tickers))

    try:
        if not force_refresh:
            cur = conn.execute("SELECT value FROM sync_meta WHERE key = 'last_full_sync'")
            row = cur.fetchone()
            # Check which symbols already have recent data within 1 day
            existing_df = pd.read_sql(
                "SELECT ticker, MAX(date) as max_date, COUNT(*) as cnt FROM ohlcv GROUP BY ticker",
                conn,
            )
            fresh_cutoff = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
            fresh_tickers = set(
                existing_df[(existing_df["max_date"] >= fresh_cutoff) & (existing_df["cnt"] >= 30)]["ticker"]
            )
            if row and row[0] == today_str:
                to_fetch = [s for s in all_symbols if s not in fresh_tickers]
            else:
                to_fetch = [s for s in all_symbols if s not in fresh_tickers]
        else:
            to_fetch = all_symbols

        if not to_fetch:
            return {"fetched": 0, "skipped_cached": len(all_symbols)}

        batch_size = 40
        total_batches = max(1, (len(to_fetch) + batch_size - 1) // batch_size)
        fetched_count = 0

        for idx in range(0, len(to_fetch), batch_size):
            batch = to_fetch[idx : idx + batch_size]
            b_num = idx // batch_size + 1
            if progress_cb:
                progress_cb(b_num / total_batches, f"Downloading batch {b_num}/{total_batches} ({len(batch)} stocks)...")

            try:
                raw = yf.download(
                    tickers=batch if len(batch) > 1 else batch[0],
                    start=start_date,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
            except Exception:
                continue

            frames = []
            single_mode = len(batch) == 1
            for sym in batch:
                parsed = _extract_single_ohlcv(raw, sym, single_mode=single_mode)
                if parsed is not None and not parsed.empty:
                    frames.append(parsed)
                    fetched_count += 1

            if frames:
                combined = pd.concat(frames, ignore_index=True)
                placeholders = ",".join("?" for _ in set(combined["ticker"]))
                batch_tickers = list(set(combined["ticker"]))
                conn.execute(f"DELETE FROM ohlcv WHERE ticker IN ({placeholders})", batch_tickers)
                combined.to_sql("ohlcv", conn, if_exists="append", index=False)
                conn.commit()

        conn.execute(
            "INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('last_full_sync', ?)",
            (today_str,),
        )
        conn.commit()
        return {"fetched": fetched_count, "skipped_cached": len(all_symbols) - len(to_fetch)}
    finally:
        conn.close()


def load_cached_ohlcv(
    tickers: list[str] | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, pd.DataFrame]:
    """Load cached OHLCV DataFrames indexed by datetime."""
    conn = ensure_db(db_path)
    try:
        if tickers:
            placeholders = ",".join("?" for _ in tickers)
            df = pd.read_sql(
                f"SELECT * FROM ohlcv WHERE ticker IN ({placeholders}) ORDER BY ticker, date",
                conn,
                params=tickers,
            )
        else:
            df = pd.read_sql("SELECT * FROM ohlcv ORDER BY ticker, date", conn)
    finally:
        conn.close()

    if df.empty:
        return {}

    df["date"] = pd.to_datetime(df["date"])
    result: dict[str, pd.DataFrame] = {}
    for sym, grp in df.groupby("ticker", sort=False):
        sub = grp.drop(columns=["ticker"]).set_index("date").sort_index()
        result[str(sym)] = sub
    return result


def get_last_sync_date(db_path: Path = DB_PATH) -> str | None:
    """Return last full sync date string if available."""
    if not db_path.exists():
        return None
    conn = ensure_db(db_path)
    try:
        cur = conn.execute("SELECT value FROM sync_meta WHERE key = 'last_full_sync'")
        row = cur.fetchone()
        return row[0] if row else None
    finally:
        conn.close()
