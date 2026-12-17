"""High-swing universe filter with liquidity and affordability guardrails."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TradingConfig


def true_range(df: pd.DataFrame) -> pd.Series:
    """Daily true range; computed once so several ATR periods can share it."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    # fmax ignores NaN, so the first bar (no previous close) falls back to high - low.
    return np.fmax(high - low, np.fmax((high - prev_close).abs(), (low - prev_close).abs()))


def wilder_average(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing, the average behind ATR and RSI."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range (ATR)."""
    return wilder_average(true_range(df), period)


def filter_high_swing_universe(
    ohlcv_map: dict[str, pd.DataFrame],
    meta_df: pd.DataFrame,
    cfg: TradingConfig,
    include_watchlist_always: bool = True,
) -> pd.DataFrame:
    """Filter NSE stocks to fast-moving, liquid, affordable swing candidates."""
    nifty_df = ohlcv_map.get(cfg.nifty_ticker)
    nifty_ret = nifty_df["close"].pct_change() if nifty_df is not None and not nifty_df.empty else None

    meta_lookup = meta_df.set_index("ticker").to_dict(orient="index") if not meta_df.empty else {}
    slot_budget = (
        cfg.capital_inr * 0.25
        if cfg.variable_max_positions
        else cfg.capital_inr / max(1, cfg.max_open_positions)
    )
    max_affordable = min(
        cfg.max_stock_price,
        max(cfg.min_stock_price, slot_budget),
    )

    records = []
    for ticker, df in ohlcv_map.items():
        if ticker.startswith("^") or len(df) < 60:
            continue

        last_close = float(df["close"].iloc[-1])
        recent = df.tail(20)
        adr_pct_20 = float(((recent["high"] - recent["low"]) / recent["close"] * 100.0).mean())
        atr_series = compute_atr(df, period=14)
        last_atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0.0
        atr_pct_14 = (last_atr / last_close * 100.0) if last_close > 0 else 0.0
        avg_turnover = float((recent["close"] * recent["volume"]).mean())
        circuit_days_20 = int(((recent["high"] - recent["low"]).abs() < 1e-6).sum())

        beta_60 = 1.0
        if nifty_ret is not None:
            joined = pd.concat(
                [df["close"].pct_change().rename("s"), nifty_ret.rename("m")],
                axis=1,
            ).dropna().tail(60)
            if len(joined) >= 30 and joined["m"].var() > 1e-10:
                beta_60 = float(joined["s"].cov(joined["m"]) / joined["m"].var())

        meta = meta_lookup.get(ticker, {})
        is_watchlist = bool(meta.get("is_watchlist", ticker in cfg.custom_watchlist))

        affordable = cfg.min_stock_price <= last_close <= max_affordable
        liquid = avg_turnover >= cfg.min_daily_turnover_inr and circuit_days_20 < 3
        swingy = (adr_pct_20 >= cfg.min_adr_pct) or (atr_pct_14 >= cfg.min_atr_pct)

        passes = affordable and liquid and (swingy or (include_watchlist_always and is_watchlist))
        if not passes:
            continue

        records.append(
            {
                "ticker": ticker,
                "company_name": meta.get("company_name", ticker.replace(".NS", "")),
                "industry": meta.get("industry", "Unknown"),
                "is_watchlist": is_watchlist,
                "last_close": round(last_close, 2),
                "adr_pct_20": round(adr_pct_20, 2),
                "atr_pct_14": round(atr_pct_14, 2),
                "beta_60": round(beta_60, 2),
                "avg_turnover_cr": round(avg_turnover / 1e7, 2),
                "last_date": df.index[-1].strftime("%Y-%m-%d"),
            }
        )

    if not records:
        return pd.DataFrame()

    out = pd.DataFrame(records).sort_values(
        by=["is_watchlist", "adr_pct_20", "avg_turnover_cr"],
        ascending=[False, False, False],
    )
    return out.reset_index(drop=True)
