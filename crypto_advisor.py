"""Standalone Crypto Trend Breakout Advisor (Binance Spot, separate from NSE stock app).

Rules tailored for 24/7 high-volatility crypto & low-churn tax efficiency:
- Universe: Top-8 high-liquidity majors (BTC, ETH, BNB, SOL, XRP, ADA, DOGE, LINK).
- Regime Gate: Enter new positions only when BTC-USD is above its 50-day EMA.
- Entry: 25-day Donchian high breakout + coin above 50-EMA, ranked by 30d risk-adjusted momentum.
- Exit: -18% hard crypto stop-loss, 22% trailing stop (armed after +20% gain), or 20-day low breakdown.
- Fractional sizing: Supports exact Binance fractional coin purchases (min Rs 500 / slot) with
  0.075% (BNB discount) or 0.10% standard spot fee and optional India 31.2% VDA tax calculation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parent
CRYPTO_DB_PATH = ROOT_DIR / "storage" / "crypto_advisor.db"

TOP8_CRYPTO_UNIVERSE = [
    "BTC-USD",
    "ETH-USD",
    "BNB-USD",
    "SOL-USD",
    "XRP-USD",
    "ADA-USD",
    "DOGE-USD",
    "LINK-USD",
]


@dataclass(frozen=True)
class CryptoConfig:
    capital_inr: float = 20000.0
    max_positions: int = 2
    min_trade_inr: float = 500.0
    entry_breakout_days: int = 25
    exit_breakdown_days: int = 20
    btc_ema_days: int = 50
    hard_stop_loss_pct: float = 0.18
    trail_arm_pct: float = 0.20
    trail_drop_pct: float = 0.22
    binance_fee_rate: float = 0.00075  # 0.075% with BNB fee discount (0.0010 standard)
    slippage_each_side: float = 0.001  # 0.10% realistic spread/slippage
    india_vda_tax_rate: float = 0.0  # Set 0.312 for 30% + 4% cess on winning trades (no loss offset)
    reinvest_profits: bool = True


def _ensure_crypto_db(db_path: Path = CRYPTO_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS crypto_ohlcv (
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
    conn.commit()
    return conn


def sync_crypto_data(
    tickers: list[str] = TOP8_CRYPTO_UNIVERSE,
    start_date: str = "2020-01-01",
    db_path: Path = CRYPTO_DB_PATH,
) -> dict[str, int]:
    """Download daily crypto OHLCV via yfinance and store in storage/crypto_advisor.db."""
    conn = _ensure_crypto_db(db_path)
    try:
        raw = yf.download(
            tickers=tickers if len(tickers) > 1 else tickers[0],
            start=start_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        frames: list[pd.DataFrame] = []
        single_mode = len(tickers) == 1
        for sym in tickers:
            try:
                if single_mode and not isinstance(raw.columns, pd.MultiIndex):
                    sub = raw.copy()
                elif isinstance(raw.columns, pd.MultiIndex):
                    lvl0 = raw.columns.get_level_values(0)
                    lvl1 = raw.columns.get_level_values(1)
                    if sym in lvl0:
                        sub = raw[sym].copy()
                    elif sym in lvl1:
                        sub = raw.xs(sym, axis=1, level=1).copy()
                    else:
                        continue
                else:
                    continue
                sub = sub.rename(columns={c: str(c).lower().strip() for c in sub.columns})
                req = ["open", "high", "low", "close", "volume"]
                if not all(c in sub.columns for c in req):
                    continue
                sub = sub[req].dropna(subset=["open", "high", "low", "close"]).copy()
                sub["volume"] = sub["volume"].fillna(0.0)
                sub = sub[(sub["close"] > 0) & (sub["high"] >= sub["low"])]
                if sub.empty:
                    continue
                if sub.index.tz is not None:
                    sub.index = sub.index.tz_localize(None)
                sub.index.name = "date"
                df_out = sub.reset_index()
                df_out["date"] = pd.to_datetime(df_out["date"]).dt.strftime("%Y-%m-%d")
                df_out["ticker"] = sym
                frames.append(df_out[["ticker", "date", "open", "high", "low", "close", "volume"]])
            except Exception:
                continue

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            conn.execute("DELETE FROM crypto_ohlcv")
            combined.to_sql("crypto_ohlcv", conn, if_exists="append", index=False)
            conn.commit()
            return {"coins": int(combined["ticker"].nunique()), "rows": int(len(combined))}
        return {"coins": 0, "rows": 0}
    finally:
        conn.close()


def load_crypto_data(
    tickers: list[str] | None = None,
    db_path: Path = CRYPTO_DB_PATH,
) -> dict[str, pd.DataFrame]:
    """Load cached daily crypto OHLCV map from SQLite."""
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    try:
        query = "SELECT ticker, date, open, high, low, close, volume FROM crypto_ohlcv"
        params: tuple = ()
        if tickers:
            marks = ",".join("?" for _ in tickers)
            query += f" WHERE ticker IN ({marks})"
            params = tuple(tickers)
        query += " ORDER BY ticker, date"
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()

    out: dict[str, pd.DataFrame] = {}
    for tkr, grp in df.groupby("ticker"):
        g = grp.drop(columns=["ticker"]).copy()
        g["date"] = pd.to_datetime(g["date"])
        g = g.set_index("date").sort_index()
        out[str(tkr)] = g
    return out


def compute_crypto_indicators(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: CryptoConfig,
) -> dict[str, pd.DataFrame]:
    """Compute causal Donchian breakout, EMA trend, and 30d momentum/volatility score."""
    indicators: dict[str, pd.DataFrame] = {}
    for tkr, df in ohlcv_map.items():
        if len(df) < max(cfg.btc_ema_days + 5, cfg.entry_breakout_days + 10):
            continue
        c = df["close"].astype(float)
        o = df["open"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        ema50 = c.ewm(span=cfg.btc_ema_days, adjust=False).mean()
        c3 = c.rolling(3).mean()
        mom30 = (c3.shift(1) / c3.shift(30) - 1.0) * 100.0
        vol30 = (c.pct_change().rolling(30).std() * np.sqrt(365) * 100.0).clip(lower=15.0)
        indicators[tkr] = pd.DataFrame(
            {
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "hi_breakout": h.rolling(cfg.entry_breakout_days).max().shift(1),
                "lo_breakdown": l.rolling(cfg.exit_breakdown_days).min().shift(1),
                "ema50": ema50,
                "mom30": mom30,
                "score": mom30 / vol30,
            }
        )
    return indicators


def run_crypto_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: CryptoConfig = CryptoConfig(),
    start_date: str = "2021-12-15",
    end_date: str = "2026-12-14",
) -> dict:
    """Simulate daily-checked crypto Donchian Trend Breakout on Binance Spot."""
    ind = compute_crypto_indicators(ohlcv_map, cfg)
    btc = ind.get("BTC-USD")
    if btc is None:
        return {"metrics": {"total_trades": 0}, "trades": pd.DataFrame(), "equity_curve": pd.DataFrame()}

    dates = btc.loc[start_date:end_date].index
    if len(dates) < 2:
        return {"metrics": {"total_trades": 0}, "trades": pd.DataFrame(), "equity_curve": pd.DataFrame()}

    cash = float(cfg.capital_inr)
    holdings: dict[str, dict] = {}
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []
    total_fees = 0.0
    total_tax = 0.0

    def _close_position(tkr: str, raw_sell_px: float, exit_dt: pd.Timestamp, reason: str) -> None:
        nonlocal cash, total_fees, total_tax
        pos = holdings[tkr]
        sell_px = raw_sell_px * (1.0 - cfg.slippage_each_side)
        proceeds = pos["qty"] * sell_px
        sell_fee = proceeds * cfg.binance_fee_rate
        gross_pnl = proceeds - pos["gross_cost"]
        net_ex_tax = gross_pnl - pos["buy_fee"] - sell_fee
        tax = max(0.0, gross_pnl) * cfg.india_vda_tax_rate
        cash += proceeds - sell_fee - tax
        total_fees += pos["buy_fee"] + sell_fee
        total_tax += tax
        closed_trades.append(
            {
                "ticker": tkr,
                "entry_date": pos["entry_date"],
                "exit_date": exit_dt.strftime("%Y-%m-%d"),
                "hold_days": int((exit_dt - pd.Timestamp(pos["entry_date"])).days),
                "entry_price": round(pos["entry_price"], 4),
                "exit_price": round(sell_px, 4),
                "gross_pnl": round(gross_pnl, 2),
                "fees": round(pos["buy_fee"] + sell_fee, 2),
                "india_tax": round(tax, 2),
                "net_pnl": round(net_ex_tax - tax, 2),
                "net_return_pct": round((net_ex_tax - tax) / pos["gross_cost"] * 100.0, 2),
                "exit_reason": reason,
            }
        )
        del holdings[tkr]

    for i, dt in enumerate(dates):
        # 1. Monitor exits: intraday hard SL / trailing stop, then previous-day breakdown
        for tkr in list(holdings.keys()):
            df_t = ind[tkr]
            if dt not in df_t.index:
                continue
            bar = df_t.loc[dt]
            pos = holdings[tkr]
            bo, bl, bc = float(bar["open"]), float(bar["low"]), float(bar["close"])

            eff_stop = pos["entry_price"] * (1.0 - cfg.hard_stop_loss_pct)
            trail_armed = pos["peak_close"] >= pos["entry_price"] * (1.0 + cfg.trail_arm_pct)
            if trail_armed:
                eff_stop = max(eff_stop, pos["peak_close"] * (1.0 - cfg.trail_drop_pct))

            if bl <= eff_stop:
                reason = "Trailing Profit Lock" if eff_stop > pos["entry_price"] else f"Hard SL (-{cfg.hard_stop_loss_pct*100:.0f}%)"
                _close_position(tkr, min(bo, eff_stop), dt, reason)
                continue

            pos["peak_close"] = max(pos["peak_close"], bc)
            if i >= 1:
                pdt = dates[i - 1]
                if pdt in df_t.index:
                    pr = df_t.loc[pdt]
                    if pd.notna(pr["lo_breakdown"]) and float(pr["close"]) < float(pr["lo_breakdown"]):
                        _close_position(tkr, bo, dt, f"{cfg.exit_breakdown_days}d Low Breakdown")

        # 2. Enter Donchian breakouts when BTC > 50-EMA
        if i >= 1 and len(holdings) < cfg.max_positions:
            pdt = dates[i - 1]
            btc_ok = float(btc.loc[pdt, "close"]) > float(btc.loc[pdt, "ema50"])
            if btc_ok:
                cands: list[tuple[float, str]] = []
                for tkr, df_t in ind.items():
                    if tkr in holdings or pdt not in df_t.index or dt not in df_t.index:
                        continue
                    pr = df_t.loc[pdt]
                    if (
                        pd.notna(pr["hi_breakout"])
                        and float(pr["close"]) > float(pr["hi_breakout"])
                        and float(pr["close"]) > float(pr["ema50"])
                    ):
                        sc = float(pr["score"]) if pd.notna(pr["score"]) else 0.0
                        cands.append((sc, tkr))

                cands.sort(reverse=True)
                if cfg.reinvest_profits:
                    cur_eq = cash + sum(
                        pos["qty"] * float(ind[t].loc[pdt, "close"])
                        for t, pos in holdings.items()
                        if pdt in ind[t].index
                    )
                    usable_cash = cash
                else:
                    invested = sum(pos["gross_cost"] for pos in holdings.values())
                    cur_eq = cfg.capital_inr
                    usable_cash = min(cash, max(0.0, cfg.capital_inr - invested))

                slot_budget = cur_eq / max(1, cfg.max_positions)
                for _, tkr in cands[: cfg.max_positions - len(holdings)]:
                    ro = float(ind[tkr].loc[dt, "open"])
                    budget = min(usable_cash / (1.0 + cfg.binance_fee_rate), slot_budget)
                    if budget < cfg.min_trade_inr or ro <= 0:
                        continue
                    buy_px = ro * (1.0 + cfg.slippage_each_side)
                    qty = budget / buy_px
                    gross_cost = qty * buy_px
                    buy_fee = gross_cost * cfg.binance_fee_rate
                    if gross_cost + buy_fee > cash:
                        continue
                    cash -= gross_cost + buy_fee
                    usable_cash -= gross_cost + buy_fee
                    holdings[tkr] = {
                        "qty": qty,
                        "entry_price": buy_px,
                        "gross_cost": gross_cost,
                        "buy_fee": buy_fee,
                        "peak_close": buy_px,
                        "entry_date": dt.strftime("%Y-%m-%d"),
                    }

        mtm = cash + sum(
            pos["qty"] * float(ind[t].loc[dt, "close"])
            for t, pos in holdings.items()
            if dt in ind[t].index
        )
        equity_rows.append(
            {
                "date": dt,
                "portfolio_value": round(mtm, 2),
                "btc_close": float(btc.loc[dt, "close"]),
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    eq_df["btc_benchmark_value"] = np.round(
        cfg.capital_inr * (eq_df["btc_close"] / float(eq_df["btc_close"].iloc[0])), 2
    )
    roll = eq_df["portfolio_value"].cummax()
    max_dd = float(((eq_df["portfolio_value"] - roll) / roll * 100.0).min())
    end_cap = float(eq_df["portfolio_value"].iloc[-1])
    total_ret = (end_cap / cfg.capital_inr - 1.0) * 100.0
    btc_ret = (float(eq_df["btc_benchmark_value"].iloc[-1]) / cfg.capital_inr - 1.0) * 100.0

    trades_df = pd.DataFrame(closed_trades)
    win_rate = float((trades_df["net_pnl"] > 0).mean() * 100.0) if not trades_df.empty else 0.0
    avg_hold = float(trades_df["hold_days"].mean()) if not trades_df.empty else 0.0

    return {
        "equity_curve": eq_df,
        "trades": trades_df,
        "metrics": {
            "start_capital": round(cfg.capital_inr, 2),
            "end_capital": round(end_cap, 2),
            "total_return_pct": round(total_ret, 2),
            "btc_return_pct": round(btc_ret, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "total_trades": int(len(trades_df)),
            "win_rate_pct": round(win_rate, 1),
            "avg_hold_days": round(avg_hold, 1),
            "total_fees_inr": round(total_fees, 2),
            "total_india_tax_inr": round(total_tax, 2),
            "still_open_at_end": int(len(holdings)),
        },
    }


def scan_today_crypto_signals(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: CryptoConfig = CryptoConfig(),
) -> tuple[pd.DataFrame, dict]:
    """Scan latest day for live Binance Trend Breakout buys or watchlist setups."""
    ind = compute_crypto_indicators(ohlcv_map, cfg)
    btc = ind.get("BTC-USD")
    if btc is None or btc.empty:
        return pd.DataFrame(), {"btc_uptrend": False, "status": "Missing BTC-USD data"}

    last_btc = btc.iloc[-1]
    btc_ok = float(last_btc["close"]) > float(last_btc["ema50"])
    regime = {
        "as_of_date": btc.index[-1].strftime("%Y-%m-%d"),
        "btc_close_usd": round(float(last_btc["close"]), 2),
        "btc_ema50_usd": round(float(last_btc["ema50"]), 2),
        "btc_uptrend": btc_ok,
        "status": (
            "BTC Uptrend (Above 50-EMA) — Safe for Crypto Breakouts"
            if btc_ok
            else "BTC Downtrend (Below 50-EMA) — Stay in USDT Cash"
        ),
    }

    rows: list[dict] = []
    slot_inr = cfg.capital_inr / max(1, cfg.max_positions)
    for tkr, df_t in ind.items():
        r = df_t.iloc[-1]
        px = float(r["close"])
        hi_b = float(r["hi_breakout"]) if pd.notna(r["hi_breakout"]) else px * 1.5
        lo_b = float(r["lo_breakdown"]) if pd.notna(r["lo_breakdown"]) else px * 0.8
        ema50 = float(r["ema50"])
        is_breakout = btc_ok and (px > hi_b) and (px > ema50)
        dist_pct = (px / hi_b - 1.0) * 100.0 if hi_b > 0 else 0.0
        rows.append(
            {
                "coin": tkr,
                "signal": "BUY" if is_breakout else ("WATCH" if px > ema50 else "SKIP"),
                "price_usd": round(px, 4),
                "breakout_25d_usd": round(hi_b, 4),
                "dist_to_breakout_pct": round(dist_pct, 2),
                "hard_stop_usd": round(px * (1.0 - cfg.hard_stop_loss_pct), 4),
                "breakdown_20d_usd": round(lo_b, 4),
                "suggested_inr": round(slot_inr, 0),
                "score": round(float(r["score"]) if pd.notna(r["score"]) else -99.0, 3),
            }
        )

    rank_order = {"BUY": 0, "WATCH": 1, "SKIP": 2}
    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df, regime
    out_df["_ord"] = out_df["signal"].map(rank_order).fillna(3)
    out_df = (
        out_df.sort_values(by=["_ord", "score"], ascending=[True, False])
        .drop(columns=["_ord"])
        .reset_index(drop=True)
    )
    return out_df, regime


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Crypto Trend Breakout Advisor (Binance Spot)")
    parser.add_argument("--sync", action="store_true", help="Download/refresh 7y Binance coin data")
    parser.add_argument("--capital", type=float, default=20000.0, help="Starting capital in INR")
    parser.add_argument("--india-tax", action="store_true", help="Include 31.2%% India VDA tax (no loss offset)")
    args = parser.parse_args()

    if args.sync or not CRYPTO_DB_PATH.exists():
        stats = sync_crypto_data()
        print(f"Synced crypto data: {stats['coins']} coins, {stats['rows']:,} daily bars.")

    ohlcv = load_crypto_data()
    cfg_pre = CryptoConfig(capital_inr=args.capital, india_vda_tax_rate=0.0)
    cfg_tax = CryptoConfig(capital_inr=args.capital, india_vda_tax_rate=0.312)

    res_pre = run_crypto_backtest(ohlcv, cfg_pre)
    res_tax = run_crypto_backtest(ohlcv, cfg_tax)
    print("\n=== 5-Year Backtest (2021-12-15 to 2026-12-14) ===")
    print("Pre-Tax (Binance 0.075% fee):", res_pre["metrics"])
    print("After India 31.2% Tax      :", res_tax["metrics"])

    picks_df, regime = scan_today_crypto_signals(ohlcv, cfg_tax if args.india_tax else cfg_pre)
    print("\n=== Today's Crypto Regime & Scan ===")
    print(regime["status"], f"(BTC ${regime['btc_close_usd']:,.2f} vs EMA50 ${regime['btc_ema50_usd']:,.2f})")
    if not picks_df.empty:
        print(picks_df.to_string(index=False))


if __name__ == "__main__":
    main()
