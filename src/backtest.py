"""Realistic ₹10k-₹20k walk-forward portfolio backtester with Groww delivery fees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import GrowwFeeConfig, TradingConfig
from src.costs import TradeCostBreakdown, calculate_round_trip_costs, estimate_net_return_pct

Metrics = dict[str, float | int]


def breakeven_sell_price(
    entry_price: float,
    qty: int,
    fee_cfg: GrowwFeeConfig,
    slip: float,
) -> float:
    """Find lowest raw market price whose slipped sell yields net_pnl >= 0 after all broker fees."""
    lo = entry_price
    hi = entry_price * 1.15
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        costs = calculate_round_trip_costs(entry_price, mid * (1.0 - slip), qty, fee_cfg)
        if costs.net_pnl >= 0.0:
            hi = mid
        else:
            lo = mid
    return hi


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: Metrics


def empty_backtest_result() -> BacktestResult:
    """Result for a run that had nothing to simulate."""
    return BacktestResult(pd.DataFrame(), pd.DataFrame(), {"total_trades": 0})


def closed_trade_row(
    ticker: str,
    entry_date: str,
    exit_date: pd.Timestamp,
    quantity: int,
    entry_price: float,
    exit_price: float,
    hold_days: int,
    exit_reason: str,
    costs: TradeCostBreakdown,
) -> dict[str, str | float | int]:
    """One row of the trades table; every strategy reports closed trades in this shape."""
    return {
        "ticker": ticker,
        "entry_date": entry_date,
        "exit_date": exit_date.strftime("%Y-%m-%d"),
        "qty": quantity,
        "entry_price": round(entry_price, 2),
        "exit_price": round(exit_price, 2),
        "hold_days": hold_days,
        "exit_reason": exit_reason,
        "gross_pnl": costs.gross_pnl,
        "groww_charges": costs.total_charges,
        "net_pnl": costs.net_pnl,
        "net_return_pct": costs.net_return_pct,
    }


def benchmark_values(
    dates: pd.Series,
    nifty_df: pd.DataFrame | None,
    capital_inr: float,
) -> np.ndarray | float:
    """What the same capital would be worth in the Nifty 50 on each date; flat when there is no index data."""
    if nifty_df is None or nifty_df.empty:
        return float(capital_inr)
    n_close = nifty_df["close"].reindex(dates).ffill().bfill()
    if n_close.isna().all() or float(n_close.iloc[0]) <= 0:
        return float(capital_inr)
    return np.round(capital_inr * (n_close.to_numpy(dtype=float) / float(n_close.iloc[0])), 2)


def summarize_backtest(
    eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    capital_inr: float,
    still_open: int,
) -> Metrics:
    """Headline numbers for a finished run; `eq_df` must already hold `benchmark_value`."""
    if eq_df.empty:
        return {"total_trades": 0}

    start_cap = float(capital_inr)
    end_cap = float(eq_df["portfolio_value"].iloc[-1])
    bench_end = float(eq_df["benchmark_value"].iloc[-1])
    roll_max = eq_df["portfolio_value"].cummax()
    drawdown_pct = (eq_df["portfolio_value"] - roll_max) / roll_max * 100.0

    if trades_df.empty:
        win_rate = avg_net = avg_days = total_fees = 0.0
    else:
        win_rate = float((trades_df["net_pnl"] > 0).mean() * 100.0)
        avg_net = float(trades_df["net_return_pct"].mean())
        avg_days = float(trades_df["hold_days"].mean())
        total_fees = float(trades_df["groww_charges"].sum())

    return {
        "start_capital": round(start_cap, 2),
        "end_capital": round(end_cap, 2),
        "total_return_pct": round((end_cap - start_cap) / start_cap * 100.0, 2),
        "benchmark_return_pct": round((bench_end - start_cap) / start_cap * 100.0, 2),
        "win_rate_pct": round(win_rate, 1),
        "total_trades": len(trades_df),
        "avg_net_return_pct": round(avg_net, 2),
        "avg_hold_days": round(avg_days, 1),
        "max_drawdown_pct": round(float(drawdown_pct.min()), 2),
        "total_groww_fees_paid": round(total_fees, 2),
        "still_open_at_end": still_open,
    }


def run_portfolio_backtest(
    oos_df: pd.DataFrame,
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: TradingConfig,
) -> BacktestResult:
    """
    Simulate realistic day-by-day portfolio trading on out-of-sample ML predictions.

    - Signals from day d-1 execute at day d open (+ slippage).
    - Holds max `cfg.max_open_positions` stocks (2-3) to keep Groww fees low.
    - Applies exact Groww Equity Delivery brokerage, STT, stamp duty, DP, and GST.
    """
    if oos_df.empty:
        return empty_backtest_result()

    scored = oos_df.assign(date=pd.to_datetime(oos_df["date"]))
    all_dates = np.sort(scored["date"].unique())

    # Each day's candidates are filtered into new frames before any column is added,
    # so the groups can be shared views of `scored` instead of one copy per day.
    signals_by_date: dict[pd.Timestamp, pd.DataFrame] = dict(iter(scored.groupby("date")))

    cash = float(cfg.capital_inr)
    open_positions: list[dict] = []
    closed_trades: list[dict] = []
    equity_rows: list[dict] = []

    slip = cfg.slippage_pct_each_side

    for i, cur_dt_np in enumerate(all_dates):
        cur_dt = pd.Timestamp(cur_dt_np)

        # 1. Check exits on existing open positions using today's OHLC bar
        still_open: list[dict] = []
        for pos in open_positions:
            tkr = pos["ticker"]
            df_t = ohlcv_map.get(tkr)
            if df_t is None or cur_dt not in df_t.index:
                pos["days_held"] += 1
                still_open.append(pos)
                continue

            bar = df_t.loc[cur_dt]
            bar_open = float(bar["open"])
            bar_high = float(bar["high"])
            bar_low = float(bar["low"])
            bar_close = float(bar["close"])
            pos["days_held"] += 1

            exit_price = None
            exit_reason = None

            if cfg.never_loss_mode:
                be_price = pos["breakeven_raw_price"]
                if pos["sl_breached"]:
                    # SL was hit earlier (or past max hold underwater): sell immediately once net profit >= 0
                    if bar_high >= be_price:
                        fill = max(bar_open, be_price)
                        exit_price = fill * (1.0 - slip)
                        exit_reason = "Never-Loss Breakeven Exit"
                else:
                    if pos.get("trail_sl_price") is not None and bar_low <= pos["trail_sl_price"]:
                        fill = min(bar_open, pos["trail_sl_price"])
                        exit_price = fill * (1.0 - slip)
                        exit_reason = "Trailing Profit Lock"
                    elif bar_low <= pos["initial_sl_price"]:
                        # Do not sell at a loss; arm breakeven exit for subsequent recovery
                        pos["sl_breached"] = True
                    elif bar_high >= pos["tp_price"]:
                        fill = max(bar_open, pos["tp_price"])
                        exit_price = fill * (1.0 - slip)
                        exit_reason = "Target Hit"
                    elif pos["days_held"] >= cfg.max_hold_days:
                        candidate_exit = bar_close * (1.0 - slip)
                        check_c = calculate_round_trip_costs(pos["entry_price"], candidate_exit, pos["qty"], cfg.fees)
                        if check_c.net_pnl >= 0.0:
                            exit_price = candidate_exit
                            exit_reason = f"{cfg.max_hold_days}d Profit Exit"
                        else:
                            # Underwater at max_hold_days: hold indefinitely until net profit >= 0
                            pos["sl_breached"] = True
                    else:
                        lock_trigger = pos["entry_price"] + 0.70 * (pos["tp_price"] - pos["entry_price"])
                        if bar_high >= lock_trigger:
                            trail_target = max(pos["breakeven_raw_price"] * 1.015, pos["entry_price"] * 1.025)
                            pos["trail_sl_price"] = max(pos.get("trail_sl_price") or 0.0, trail_target)
            else:
                # Conservative tie-break: check stop-loss before target
                if bar_low <= pos["sl_price"]:
                    fill = min(bar_open, pos["sl_price"])
                    exit_price = fill * (1.0 - slip)
                    exit_reason = "Stop-Loss"
                elif bar_high >= pos["tp_price"]:
                    fill = max(bar_open, pos["tp_price"])
                    exit_price = fill * (1.0 - slip)
                    exit_reason = "Target Hit"
                elif pos["days_held"] >= cfg.max_hold_days:
                    exit_price = bar_close * (1.0 - slip)
                    exit_reason = f"{cfg.max_hold_days}d Time Exit"
                else:
                    # Trailing protection: once price reaches 70% of target, lock in +2.5% (beats fees cleanly)
                    lock_trigger = pos["entry_price"] + 0.70 * (pos["tp_price"] - pos["entry_price"])
                    if bar_high >= lock_trigger:
                        pos["sl_price"] = max(pos["sl_price"], pos["entry_price"] * 1.025)

            if exit_price is not None and exit_reason is not None:
                costs = calculate_round_trip_costs(
                    buy_price=pos["entry_price"],
                    sell_price=exit_price,
                    quantity=pos["qty"],
                    cfg=cfg.fees,
                )
                # On entry we reserved buy_value; now we receive sell_value minus all charges
                cash += costs.sell_value - costs.total_charges
                closed_trades.append(
                    closed_trade_row(
                        tkr,
                        pos["entry_date"].strftime("%Y-%m-%d"),
                        cur_dt,
                        pos["qty"],
                        pos["entry_price"],
                        exit_price,
                        pos["days_held"],
                        exit_reason,
                        costs,
                    )
                )
            else:
                still_open.append(pos)

        open_positions = still_open

        # 1b. In 2-Step Split Entry Mode, top up existing Step-1 positions that bounce +1.5%
        if cfg.split_entry_mode and open_positions:
            for pos in open_positions:
                if not pos.get("step2_pending") or pos.get("sl_breached"):
                    continue
                tkr_p = pos["ticker"]
                df_p = ohlcv_map.get(tkr_p)
                if df_p is None or cur_dt not in df_p.index:
                    continue
                p_bar = df_p.loc[cur_dt]
                p_open = float(p_bar["open"])
                p_high = float(p_bar["high"])
                if p_high < pos["bounce_trigger"]:
                    continue

                if cfg.reinvest_profits:
                    usable_cash_top = cash
                else:
                    invested_cost = sum(p["qty"] * p["entry_price"] for p in open_positions)
                    usable_cash_top = min(cash, max(0.0, cfg.capital_inr - invested_cost))

                fill2 = max(p_open, pos["bounce_trigger"]) * (1.0 + slip)
                add_budget = min(usable_cash_top, float(pos["step2_budget"]))
                add_qty = int(add_budget // fill2) if fill2 > 0 else 0
                if add_qty >= 1 and (add_qty * fill2) <= cash:
                    add_cost = add_qty * fill2
                    cash -= add_cost
                    tot_qty = pos["qty"] + add_qty
                    avg_entry = (pos["qty"] * pos["entry_price"] + add_cost) / tot_qty
                    pos["qty"] = tot_qty
                    pos["entry_price"] = avg_entry
                    pos["breakeven_raw_price"] = breakeven_sell_price(
                        avg_entry, tot_qty, cfg.fees, slip
                    )
                    pos["step2_pending"] = False
                    pos["bought_steps"] = 2

        # 2. Enter new trades from YESTERDAY'S signals at TODAY'S open
        if cfg.variable_max_positions:
            max_pos_limit = 999
        elif cfg.split_entry_mode:
            max_pos_limit = min(cfg.max_open_positions * 2, cfg.max_open_positions + 2)
        else:
            max_pos_limit = cfg.max_open_positions

        if cfg.split_entry_mode:
            entry_min_inr = 1200.0 if cfg.fees.brokerage_rate == 0.0 else min(cfg.min_position_inr, 2500.0)
        elif cfg.variable_max_positions:
            entry_min_inr = 2500.0 if cfg.fees.brokerage_rate == 0.0 else min(cfg.min_position_inr, 3500.0)
        else:
            entry_min_inr = cfg.min_position_inr
        if i > 0 and len(open_positions) < max_pos_limit and cash >= entry_min_inr:
            prev_dt = pd.Timestamp(all_dates[i - 1])
            cands = signals_by_date.get(prev_dt)
            if cands is not None and not cands.empty:
                held_tickers = {p["ticker"] for p in open_positions}
                cands = cands[~cands["ticker"].isin(held_tickers)].copy()
                # Apply universe, anti-knife, & quality filters
                is_setup = cands["is_candidate_setup"] if "is_candidate_setup" in cands.columns else True
                rs_20d = cands["rs_20d"] if "rs_20d" in cands.columns else 0.0
                up_vol_10 = cands["up_down_vol_10"] if "up_down_vol_10" in cands.columns else 0.5
                not_knife = (rs_20d >= -15.0) & (up_vol_10 >= 0.22)
                cands = cands[
                    is_setup
                    & not_knife
                    & (cands["pred_win_prob"] >= cfg.min_win_probability)
                    & ((cands["adr_pct_20"] >= cfg.min_adr_pct) | (cands["atr_pct_14"] >= cfg.min_atr_pct))
                    & (cands["avg_turnover_inr_20"] >= cfg.min_daily_turnover_inr)
                ].copy()

                if not cands.empty:
                    # Regime scaling: in weak market, require higher confidence
                    cands["rank_score"] = cands["pred_win_prob"] * cands["pred_ret_mid_pct"]
                    cands = cands.sort_values("rank_score", ascending=False)

                    for _, sig in cands.iterrows():
                        if len(open_positions) >= max_pos_limit or cash < entry_min_inr:
                            break

                        # Market regime guard
                        if float(sig.get("nifty_above_ema50", 0.0)) < -2.5 and float(sig["pred_win_prob"]) < 0.56:
                            continue

                        tkr = str(sig["ticker"])
                        df_t = ohlcv_map.get(tkr)
                        if df_t is None or cur_dt not in df_t.index:
                            continue

                        raw_open = float(df_t.loc[cur_dt, "open"])
                        if raw_open < cfg.min_stock_price or raw_open > cfg.max_stock_price:
                            continue

                        entry_price = raw_open * (1.0 + slip)
                        slots_left = max(1, cfg.max_open_positions - len(open_positions))
                        sl_pct = float(sig["sl_pct"])
                        tp_pct = float(sig["tp_pct"])

                        if cfg.reinvest_profits:
                            usable_cash = cash
                            total_eq_est = cash + sum(
                                p["qty"] * float(ohlcv_map[p["ticker"]].loc[cur_dt, "close"])
                                if cur_dt in ohlcv_map[p["ticker"]].index
                                else p["qty"] * p["entry_price"]
                                for p in open_positions
                            )
                        else:
                            # Fixed base capital: never risk profits above initial cfg.capital_inr
                            invested_cost = sum(p["qty"] * p["entry_price"] for p in open_positions)
                            usable_cash = min(cash, max(0.0, cfg.capital_inr - invested_cost))
                            total_eq_est = cfg.capital_inr

                        risk_cap = (total_eq_est * cfg.max_risk_per_trade_pct) / max(0.02, sl_pct)
                        if cfg.variable_max_positions:
                            full_slot_budget = max(entry_min_inr, total_eq_est * 0.25)
                        else:
                            full_slot_budget = total_eq_est / max(1, cfg.max_open_positions)

                        if cfg.split_entry_mode:
                            target_full_alloc = max(entry_min_inr * 2.0, min(full_slot_budget, risk_cap))
                            alloc = min(usable_cash, max(entry_min_inr, target_full_alloc * 0.50))
                            step2_budget = max(entry_min_inr, target_full_alloc * 0.50)
                        elif cfg.variable_max_positions:
                            alloc = min(usable_cash, max(entry_min_inr, min(full_slot_budget, risk_cap)))
                            step2_budget = 0.0
                        else:
                            base_alloc = usable_cash / slots_left
                            alloc = min(usable_cash, max(entry_min_inr, min(base_alloc, risk_cap)))
                            step2_budget = 0.0

                        if alloc < entry_min_inr:
                            continue

                        net_mid_pct, _, qty = estimate_net_return_pct(
                            entry_price=entry_price,
                            gross_return_pct=float(sig["pred_ret_mid_pct"]),
                            position_budget_inr=alloc,
                            cfg=cfg.fees,
                        )
                        min_fill_floor = (
                            entry_min_inr * 0.75
                            if (cfg.split_entry_mode or cfg.variable_max_positions)
                            else entry_min_inr
                        )
                        if qty <= 0 or (qty * entry_price) < min_fill_floor:
                            continue
                        if net_mid_pct < cfg.min_net_expected_return_pct:
                            continue

                        invested = qty * entry_price
                        if invested > cash:
                            continue

                        cash -= invested
                        be_raw = breakeven_sell_price(entry_price, qty, cfg.fees, slip)
                        open_positions.append(
                            {
                                "ticker": tkr,
                                "entry_date": cur_dt,
                                "entry_price": entry_price,
                                "qty": qty,
                                "sl_price": entry_price * (1.0 - sl_pct),
                                "initial_sl_price": entry_price * (1.0 - sl_pct),
                                "trail_sl_price": None,
                                "tp_price": entry_price * (1.0 + tp_pct),
                                "breakeven_raw_price": be_raw,
                                "sl_breached": False,
                                "days_held": 0,
                                "step2_pending": cfg.split_entry_mode,
                                "step2_budget": step2_budget,
                                "bounce_trigger": entry_price * 1.015,
                                "bought_steps": 1,
                            }
                        )

        # 3. Record end-of-day mark-to-market portfolio value
        mtm_value = 0.0
        for pos in open_positions:
            df_t = ohlcv_map.get(pos["ticker"])
            if df_t is not None and cur_dt in df_t.index:
                px = float(df_t.loc[cur_dt, "close"])
            else:
                px = pos["entry_price"]
            mtm_value += pos["qty"] * px

        equity_rows.append(
            {
                "date": cur_dt,
                "portfolio_value": round(cash + mtm_value, 2),
                "cash": round(cash, 2),
                "open_positions": len(open_positions),
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(closed_trades)
    if not eq_df.empty:
        eq_df["benchmark_value"] = benchmark_values(
            eq_df["date"], ohlcv_map.get(cfg.nifty_ticker), cfg.capital_inr
        )

    metrics = summarize_backtest(eq_df, trades_df, cfg.capital_inr, still_open=len(open_positions))
    if not eq_df.empty:
        metrics["max_simultaneous_open"] = int(eq_df["open_positions"].max())
    return BacktestResult(equity_curve=eq_df, trades=trades_df, metrics=metrics)
