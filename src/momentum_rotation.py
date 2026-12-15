"""Nifty 500 Breadth-Protected Volatility-Adjusted Momentum Rotation strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TradingConfig
from src.backtest import BacktestResult, _find_breakeven_raw_sell_price
from src.costs import calculate_round_trip_costs


def compute_market_breadth(ohlcv_map: dict[str, pd.DataFrame]) -> pd.Series:
    """Compute daily percentage of stocks trading above their 50-day EMA (0-100)."""
    above_flags: dict[str, pd.Series] = {}
    for tkr, df in ohlcv_map.items():
        if tkr.startswith("^") or len(df) < 60:
            continue
        ema50 = df["close"].ewm(span=50, adjust=False).mean()
        above_flags[tkr] = (df["close"] > ema50).astype(float)
    if not above_flags:
        return pd.Series(dtype=float)
    return pd.DataFrame(above_flags).mean(axis=1) * 100.0


def _compute_momentum_tables(
    ohlcv_map: dict[str, pd.DataFrame],
    tickers: list[str],
    cfg: TradingConfig,
    lookback: int = 90,
    skip_recent: int = 5,
    min_turnover_inr: float = 500_000_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute daily momentum score, ADR, close, open, and low matrices."""
    close_d, open_d, low_d, score_d, adr_d = {}, {}, {}, {}, {}
    min_turn = max(cfg.min_daily_turnover_inr, min_turnover_inr)

    for tkr in tickers:
        if tkr.startswith("^") or tkr not in ohlcv_map:
            continue
        df = ohlcv_map[tkr]
        if len(df) < max(150, lookback + skip_recent + 10):
            continue
        c = df["close"]
        o = df["open"]
        l = df["low"]

        # Smoothed multi-horizon momentum (60d + 90d + 120d avg over 3d price) removes single-day timing luck
        c3 = c.rolling(3).mean()
        r60 = (c3.shift(skip_recent) / c3.shift(60) - 1.0) * 100.0
        r90 = (c3.shift(skip_recent) / c3.shift(lookback) - 1.0) * 100.0
        r120 = (c3.shift(skip_recent) / c3.shift(120) - 1.0) * 100.0
        ret_lb = (r60 + r90 + r120) / 3.0
        vol_60 = c.pct_change().rolling(60).std() * np.sqrt(252) * 100.0
        adr_20 = ((df["high"] - l) / c * 100.0).rolling(20).mean()
        turn_20 = (c * df["volume"]).rolling(20).mean()
        sma_100 = c.rolling(100).mean()
        hi_252 = df["high"].rolling(252, min_periods=120).max()

        qualified = (
            (c >= hi_252 * 0.78)
            & (c > sma_100)
            & (adr_20 >= cfg.min_adr_pct)
            & (turn_20 >= min_turn)
            & (c >= cfg.min_stock_price)
            & (c <= cfg.max_stock_price)
        )
        score = (ret_lb / vol_60.replace(0.0, np.nan)).where(qualified)

        close_d[tkr] = c
        open_d[tkr] = o
        low_d[tkr] = l
        score_d[tkr] = score
        adr_d[tkr] = adr_20

    return (
        pd.DataFrame(score_d),
        pd.DataFrame(close_d),
        pd.DataFrame(open_d),
        pd.DataFrame(low_d),
        pd.DataFrame(adr_d),
    )


def run_momentum_rotation_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    tickers: list[str],
    cfg: TradingConfig,
    start_date: str = "2025-03-27",
    end_date: str | None = "2026-11-04",
    rebal_days: int = 5,
    keep_buffer: int | None = None,
    breadth_threshold: float = 35.0,
    stop_loss_pct: float = 0.12,
    min_turnover_inr: float = 500_000_000.0,
) -> BacktestResult:
    """Backtest Breadth-Protected Momentum Rotation with exact broker fees & next-open execution."""
    nifty = ohlcv_map.get(cfg.nifty_ticker)
    if nifty is None or nifty.empty:
        return BacktestResult(pd.DataFrame(), pd.DataFrame(), {"total_trades": 0})

    mask = nifty.index >= pd.Timestamp(start_date)
    if end_date:
        mask = mask & (nifty.index <= pd.Timestamp(end_date))
    all_dates = nifty.index[mask]
    if len(all_dates) < 25:
        return BacktestResult(pd.DataFrame(), pd.DataFrame(), {"total_trades": 0})

    score_df, close_df, open_df, low_df, _ = _compute_momentum_tables(
        ohlcv_map, tickers, cfg, min_turnover_inr=min_turnover_inr
    )
    breadth = compute_market_breadth(ohlcv_map)

    cash = float(cfg.capital_inr)
    holdings: dict[str, dict] = {}
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []
    slip = cfg.slippage_pct_each_side
    top_n = max(1, cfg.max_open_positions)

    for idx in range(1, len(all_dates)):
        sig_dt = all_dates[idx - 1]
        cur_dt = all_dates[idx]

        # 1. Check stop-loss (or Never-Loss breakeven recovery) daily
        for tkr in list(holdings.keys()):
            if cur_dt not in low_df.index or tkr not in low_df.columns or pd.isna(low_df.loc[cur_dt, tkr]):
                holdings[tkr]["days"] += 1
                continue
            pos = holdings[tkr]
            pos["days"] += 1
            bar_low = float(low_df.loc[cur_dt, tkr])
            bar_open = float(open_df.loc[cur_dt, tkr]) if pd.notna(open_df.loc[cur_dt, tkr]) else pos["ep"]
            bar_high = float(ohlcv_map[tkr].loc[cur_dt, "high"]) if cur_dt in ohlcv_map[tkr].index else bar_open

            if cfg.never_loss_mode:
                if pos["sl_breached"]:
                    if bar_high >= pos["be_price"]:
                        fill = max(bar_open, pos["be_price"]) * (1.0 - slip)
                        costs = calculate_round_trip_costs(pos["ep"], fill, pos["qty"], cfg.fees)
                        cash += costs.sell_value - costs.total_charges
                        closed_trades.append(
                            {
                                "ticker": tkr,
                                "entry_date": pos["dt"],
                                "exit_date": cur_dt.strftime("%Y-%m-%d"),
                                "qty": pos["qty"],
                                "entry_price": round(pos["ep"], 2),
                                "exit_price": round(fill, 2),
                                "hold_days": pos["days"],
                                "exit_reason": "Never-Loss Breakeven Exit",
                                "gross_pnl": costs.gross_pnl,
                                "groww_charges": costs.total_charges,
                                "net_pnl": costs.net_pnl,
                                "net_return_pct": costs.net_return_pct,
                            }
                        )
                        del holdings[tkr]
                elif bar_low <= pos["sl"]:
                    pos["sl_breached"] = True
            else:
                if bar_low <= pos["sl"]:
                    fill = min(bar_open, pos["sl"]) * (1.0 - slip)
                    costs = calculate_round_trip_costs(pos["ep"], fill, pos["qty"], cfg.fees)
                    cash += costs.sell_value - costs.total_charges
                    closed_trades.append(
                        {
                            "ticker": tkr,
                            "entry_date": pos["dt"],
                            "exit_date": cur_dt.strftime("%Y-%m-%d"),
                            "qty": pos["qty"],
                            "entry_price": round(pos["ep"], 2),
                            "exit_price": round(fill, 2),
                            "hold_days": pos["days"],
                            "exit_reason": "Stop-Loss (-12%)",
                            "gross_pnl": costs.gross_pnl,
                            "groww_charges": costs.total_charges,
                            "net_pnl": costs.net_pnl,
                            "net_return_pct": costs.net_return_pct,
                        }
                    )
                    del holdings[tkr]

        # 2. Weekly Rank-Buffered Momentum Rotation Rebalance (eliminates single-day timing luck)
        if (idx - 1) % rebal_days == 0 and sig_dt in score_df.index:
            b_val = float(breadth.get(sig_dt, 50.0)) if not breadth.empty else 50.0
            buf_n = keep_buffer if keep_buffer is not None else max(6, top_n * 2)
            if b_val < breadth_threshold:
                keep_pool: list[str] = []
                ranked_cands: list[str] = []
            else:
                row_sc = score_df.loc[sig_dt].dropna()
                row_sc = row_sc[row_sc > 0].sort_values(ascending=False)
                keep_pool = row_sc.head(buf_n).index.tolist()
                ranked_cands = row_sc.index.tolist()

            # Rotate out of stocks that fell outside Top-6 buffer (unless Never-Loss holds underwater stock)
            for tkr in list(holdings.keys()):
                if tkr not in keep_pool and cur_dt in open_df.index and tkr in open_df.columns and pd.notna(open_df.loc[cur_dt, tkr]):
                    pos = holdings[tkr]
                    sell_px = float(open_df.loc[cur_dt, tkr]) * (1.0 - slip)
                    costs = calculate_round_trip_costs(pos["ep"], sell_px, pos["qty"], cfg.fees)
                    if cfg.never_loss_mode and costs.net_pnl < 0:
                        pos["sl_breached"] = True
                        continue
                    cash += costs.sell_value - costs.total_charges
                    closed_trades.append(
                        {
                            "ticker": tkr,
                            "entry_date": pos["dt"],
                            "exit_date": cur_dt.strftime("%Y-%m-%d"),
                            "qty": pos["qty"],
                            "entry_price": round(pos["ep"], 2),
                            "exit_price": round(sell_px, 2),
                            "hold_days": pos["days"],
                            "exit_reason": f"Rank Drop (Outside Top {buf_n})",
                            "gross_pnl": costs.gross_pnl,
                            "groww_charges": costs.total_charges,
                            "net_pnl": costs.net_pnl,
                            "net_return_pct": costs.net_return_pct,
                        }
                    )
                    del holdings[tkr]

            # Fill any open slots with highest-ranked leaders
            slots_free = top_n - len(holdings)
            needed = [t for t in ranked_cands if t not in holdings][:max(0, slots_free)]
            if cfg.reinvest_profits:
                usable_cash = cash
            else:
                invested_cost = sum(p["qty"] * p["ep"] for p in holdings.values())
                usable_cash = min(cash, max(0.0, cfg.capital_inr - invested_cost))

            if needed and usable_cash >= 2000.0:
                slot_cash = usable_cash / len(needed)
                for tkr in needed:
                    if cur_dt in open_df.index and tkr in open_df.columns and pd.notna(open_df.loc[cur_dt, tkr]):
                        buy_px = float(open_df.loc[cur_dt, tkr]) * (1.0 + slip)
                        if buy_px <= 0:
                            continue
                        qty = int(min(cash, slot_cash) // buy_px)
                        if qty >= 1 and (qty * buy_px) >= 2000.0:
                            cash -= qty * buy_px
                            holdings[tkr] = {
                                "qty": qty,
                                "ep": buy_px,
                                "dt": cur_dt.strftime("%Y-%m-%d"),
                                "sl": buy_px * (1.0 - stop_loss_pct),
                                "be_price": _find_breakeven_raw_sell_price(buy_px, qty, cfg.fees, slip),
                                "sl_breached": False,
                                "days": 0,
                            }

        # 3. Mark-to-market daily portfolio value
        mtm = 0.0
        for tkr, pos in holdings.items():
            px = (
                float(close_df.loc[cur_dt, tkr])
                if (cur_dt in close_df.index and tkr in close_df.columns and pd.notna(close_df.loc[cur_dt, tkr]))
                else pos["ep"]
            )
            mtm += pos["qty"] * px
        equity_rows.append(
            {
                "date": cur_dt,
                "portfolio_value": round(cash + mtm, 2),
                "cash": round(cash, 2),
                "open_positions": len(holdings),
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(closed_trades)

    if not eq_df.empty:
        n_close = nifty["close"].reindex(eq_df["date"]).ffill().bfill()
        if not n_close.isna().all() and float(n_close.iloc[0]) > 0:
            eq_df["benchmark_value"] = np.round(
                cfg.capital_inr * (n_close.to_numpy(dtype=float) / float(n_close.iloc[0])),
                2,
            )
        else:
            eq_df["benchmark_value"] = float(cfg.capital_inr)

        start_cap = float(cfg.capital_inr)
        end_cap = float(eq_df["portfolio_value"].iloc[-1])
        total_ret_pct = (end_cap - start_cap) / start_cap * 100.0
        bench_ret_pct = (float(eq_df["benchmark_value"].iloc[-1]) - start_cap) / start_cap * 100.0
        roll_max = eq_df["portfolio_value"].cummax()
        max_dd_pct = float(((eq_df["portfolio_value"] - roll_max) / roll_max * 100.0).min())

        if trades_df.empty:
            win_rate = avg_net = avg_days = total_fees = 0.0
        else:
            win_rate = float((trades_df["net_pnl"] > 0).mean() * 100.0)
            avg_net = float(trades_df["net_return_pct"].mean())
            avg_days = float(trades_df["hold_days"].mean())
            total_fees = float(trades_df["groww_charges"].sum())

        metrics: dict[str, float | int] = {
            "start_capital": round(start_cap, 2),
            "end_capital": round(end_cap, 2),
            "total_return_pct": round(total_ret_pct, 2),
            "benchmark_return_pct": round(bench_ret_pct, 2),
            "win_rate_pct": round(win_rate, 1),
            "total_trades": int(len(trades_df)),
            "avg_net_return_pct": round(avg_net, 2),
            "avg_hold_days": round(avg_days, 1),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "total_groww_fees_paid": round(total_fees, 2),
            "still_open_at_end": int(len(holdings)),
        }
    else:
        metrics = {"total_trades": 0}

    return BacktestResult(equity_curve=eq_df, trades=trades_df, metrics=metrics)


def scan_momentum_picks(
    ohlcv_map: dict[str, pd.DataFrame],
    meta_df: pd.DataFrame,
    tickers: list[str],
    cfg: TradingConfig,
    breadth_threshold: float = 35.0,
    stop_loss_pct: float = 0.12,
    min_turnover_inr: float = 500_000_000.0,
    top_n: int = 6,
) -> tuple[pd.DataFrame, dict[str, str | float]]:
    """Scan latest day for top Momentum Rotation leaders formatted for Today's Picks UI."""
    breadth = compute_market_breadth(ohlcv_map)
    cur_breadth = round(float(breadth.iloc[-1]), 1) if not breadth.empty else 50.0
    nifty_df = ohlcv_map.get(cfg.nifty_ticker)
    vix_df = ohlcv_map.get(cfg.vix_ticker)
    vix_lvl = round(float(vix_df["close"].iloc[-1]), 2) if (vix_df is not None and not vix_df.empty) else 15.0

    if cur_breadth >= breadth_threshold:
        regime_info: dict[str, str | float] = {
            "status": f"Healthy Breadth ({cur_breadth}% above 50-EMA)",
            "label": f"{cur_breadth}% of stocks are in uptrends (>= {breadth_threshold}% needed) — safe for Momentum Rotation.",
            "vix_level": vix_lvl,
            "risk_scale": 1.0,
        }
    else:
        regime_info = {
            "status": f"Weak Breadth ({cur_breadth}% above 50-EMA)",
            "label": f"Only {cur_breadth}% of stocks are above 50-EMA (< {breadth_threshold}%) — stay in CASH to avoid crashes.",
            "vix_level": vix_lvl,
            "risk_scale": 0.0,
        }

    score_df, close_df, _, _, adr_df = _compute_momentum_tables(
        ohlcv_map, tickers, cfg, min_turnover_inr=min_turnover_inr
    )
    if score_df.empty:
        return pd.DataFrame(), regime_info

    latest_scores = score_df.iloc[-1].dropna()
    latest_scores = latest_scores[latest_scores > 0].sort_values(ascending=False).head(top_n)
    if latest_scores.empty:
        return pd.DataFrame(), regime_info

    meta_map = meta_df.set_index("ticker").to_dict(orient="index") if not meta_df.empty else {}
    slot_budget = cfg.capital_inr / max(1, cfg.max_open_positions)
    picks: list[dict] = []

    for rank_i, (tkr, sc_val) in enumerate(latest_scores.items()):
        df_t = ohlcv_map[tkr]
        price = float(close_df[tkr].iloc[-1])
        if price > slot_budget or price <= 0:
            continue
        qty = int(slot_budget // price)
        if qty <= 0:
            continue
        invest_inr = round(qty * price, 2)
        sl_price = round(price * (1.0 - stop_loss_pct), 2)
        # Momentum leaders ride 20 trading days (illustrative 18% trail target)
        tp_pct = 0.18
        tp_price = round(price * (1.0 + tp_pct), 2)

        costs = calculate_round_trip_costs(price, tp_price, qty, cfg.fees)
        ret_90 = float((df_t["close"].iloc[-6] / df_t["close"].iloc[-91] - 1.0) * 100.0) if len(df_t) >= 92 else 0.0
        adr20 = round(float(adr_df[tkr].iloc[-1]), 2) if tkr in adr_df.columns else 3.0
        is_buy = (cur_breadth >= breadth_threshold) and (rank_i < cfg.max_open_positions)

        meta = meta_map.get(tkr, {})
        reasons = [
            f"Ranked #{rank_i + 1} in Nifty 500 by Risk-Adjusted Momentum (Score {sc_val:.2f}).",
            f"Strong 3-month climb (+{ret_90:.1f}% over ~90 days) with controlled daily volatility.",
            "Trading above its 100-day trend line and near its 52-week high (true market leader).",
            f"Fast & liquid: ~{adr20:.1f}% average daily swing.",
        ]

        picks.append(
            {
                "ticker": tkr,
                "company_name": meta.get("company_name", tkr.replace(".NS", "")),
                "industry": meta.get("industry", "Unknown"),
                "is_watchlist": bool(meta.get("is_watchlist", False)),
                "is_setup": True,
                "signal": "BUY" if is_buy else "WATCH",
                "signal_date": df_t.index[-1].strftime("%Y-%m-%d"),
                "last_close": round(price, 2),
                "entry_zone_low": round(price * 0.992, 2),
                "entry_zone_high": round(price * 1.008, 2),
                "stop_loss": sl_price,
                "stop_loss_pct": round(-stop_loss_pct * 100.0, 1),
                "target_price": tp_price,
                "target_pct": round(tp_pct * 100.0, 1),
                "suggested_qty": qty,
                "invest_inr": invest_inr,
                "win_prob_pct": 55.0 if is_buy else 45.0,
                "gross_expected_pct": 18.0,
                "net_expected_low_pct": -12.2,
                "net_expected_mid_pct": round(costs.net_return_pct * 0.55, 2),
                "net_expected_high_pct": costs.net_return_pct,
                "net_expected_mid_inr": round(costs.net_pnl * 0.55, 2),
                "net_expected_high_inr": costs.net_pnl,
                "target_net_inr": costs.net_pnl,
                "est_groww_fees_inr": costs.total_charges,
                "breakeven_pct": costs.breakeven_pct,
                "expected_hold_days": 20,
                "adr_pct_20": adr20,
                "reasons": reasons,
                "split_plan": None,
                "two_step_plan": None,
                "score": round(float(sc_val), 3),
            }
        )

    return pd.DataFrame(picks), regime_info
