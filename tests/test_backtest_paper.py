"""Unit tests for walk-forward backtester and SQLite paper trader."""

from pathlib import Path

import numpy as np
import pandas as pd

from config import TradingConfig
from src.backtest import run_portfolio_backtest
from src.paper_trader import close_paper_trade, list_paper_trades, open_paper_trade


def test_backtest_respects_max_positions_and_fees():
    cfg = TradingConfig(
        capital_inr=15000.0,
        max_open_positions=2,
        min_position_inr=3500.0,
        min_win_probability=0.5,
        min_net_expected_return_pct=2.0,
        min_adr_pct=2.0,
        min_daily_turnover_inr=1e6,
        max_hold_days=5,
        slippage_pct_each_side=0.0,
    )
    dates = pd.bdate_range("2025-01-01", periods=25)
    ohlcv_map = {}
    oos_rows = []

    for idx, tkr in enumerate(["OLAELEC.NS", "SUZLON.NS", "PAYTM.NS"]):
        prices = 100.0 + np.arange(25) * (1.2 + idx * 0.1)
        df = pd.DataFrame(
            {
                "open": prices,
                "high": prices * 1.02,
                "low": prices * 0.99,
                "close": prices * 1.01,
                "volume": [1_000_000.0] * 25,
            },
            index=dates,
        )
        ohlcv_map[tkr] = df
        for dt in dates:
            oos_rows.append(
                {
                    "date": dt,
                    "ticker": tkr,
                    "pred_win_prob": 0.65,
                    "pred_ret_mid_pct": 9.0,
                    "adr_pct_20": 3.5,
                    "atr_pct_14": 3.0,
                    "avg_turnover_inr_20": 5e8,
                    "nifty_above_ema50": 1.0,
                    "sl_pct": 0.05,
                    "tp_pct": 0.10,
                }
            )

    oos_df = pd.DataFrame(oos_rows)
    res = run_portfolio_backtest(oos_df, ohlcv_map, cfg)
    assert not res.equity_curve.empty
    assert res.equity_curve["open_positions"].max() <= 2
    assert res.metrics["total_trades"] >= 2
    assert res.metrics["total_groww_fees_paid"] > 0


def test_reinvest_vs_fixed_capital_modes():
    dates = pd.bdate_range("2025-01-01", periods=30)
    prices = 100.0 + np.arange(30) * 1.5
    df = pd.DataFrame(
        {"open": prices, "high": prices * 1.02, "low": prices * 0.99, "close": prices * 1.01, "volume": [1e6] * 30},
        index=dates,
    )
    ohlcv_map = {"OLAELEC.NS": df}
    oos_df = pd.DataFrame(
        [
            {
                "date": dt,
                "ticker": "OLAELEC.NS",
                "pred_win_prob": 0.70,
                "pred_ret_mid_pct": 12.0,
                "adr_pct_20": 3.5,
                "atr_pct_14": 3.0,
                "avg_turnover_inr_20": 5e8,
                "nifty_above_ema50": 1.0,
                "sl_pct": 0.05,
                "tp_pct": 0.12,
                "is_candidate_setup": True,
            }
            for dt in dates
        ]
    )

    cfg_reinvest = TradingConfig(
        capital_inr=20000.0,
        max_open_positions=1,
        min_position_inr=4500.0,
        max_risk_per_trade_pct=0.06,
        max_hold_days=5,
        slippage_pct_each_side=0.0,
        reinvest_profits=True,
    )
    cfg_fixed = TradingConfig(
        capital_inr=20000.0,
        max_open_positions=1,
        min_position_inr=4500.0,
        max_risk_per_trade_pct=0.06,
        max_hold_days=5,
        slippage_pct_each_side=0.0,
        reinvest_profits=False,
    )
    bt_re = run_portfolio_backtest(oos_df, ohlcv_map, cfg_reinvest)
    bt_fx = run_portfolio_backtest(oos_df, ohlcv_map, cfg_fixed)
    assert not bt_re.trades.empty
    assert not bt_fx.trades.empty
    # Later trades under fixed mode never exceed ₹20,000 initial capital
    max_fixed_buy = (bt_fx.trades["qty"] * bt_fx.trades["entry_price"]).max()
    assert max_fixed_buy <= 20000.0


def test_never_loss_mode_waits_for_breakeven_after_sl_breach():
    from config import get_broker_fee_config

    dates = pd.bdate_range("2025-01-01", periods=15)
    # Entry on day 1 at 100. Day 2-6 drop to 85 (below 5% SL=95) and stay underwater past 5d max_hold.
    # Day 10 recovers to 102 -> Never Loss Mode must exit at breakeven with net_pnl >= 0!
    opens =  [100, 100, 92, 88, 86, 86, 88, 92, 96, 100, 103, 104, 104, 104, 104]
    highs =  [101, 101, 93, 89, 87, 88, 90, 94, 98, 102, 105, 105, 105, 105, 105]
    lows =   [99,  94,  87, 85, 84, 85, 87, 91, 95, 99,  101, 102, 102, 102, 102]
    closes = [100, 95,  88, 86, 85, 87, 89, 93, 97, 101, 103, 104, 104, 104, 104]

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": [1e6] * 15},
        index=dates,
    )
    ohlcv_map = {"OLAELEC.NS": df}
    oos_df = pd.DataFrame(
        [
            {
                "date": dates[0],
                "ticker": "OLAELEC.NS",
                "pred_win_prob": 0.70,
                "pred_ret_mid_pct": 12.0,
                "adr_pct_20": 3.5,
                "atr_pct_14": 3.0,
                "avg_turnover_inr_20": 5e8,
                "nifty_above_ema50": 1.0,
                "sl_pct": 0.05,
                "tp_pct": 0.15,
                "is_candidate_setup": True,
            }
        ]
        + [
            {
                "date": dt,
                "ticker": "OLAELEC.NS",
                "pred_win_prob": 0.10,
                "pred_ret_mid_pct": 0.0,
                "adr_pct_20": 3.5,
                "atr_pct_14": 3.0,
                "avg_turnover_inr_20": 5e8,
                "nifty_above_ema50": 1.0,
                "sl_pct": 0.05,
                "tp_pct": 0.15,
                "is_candidate_setup": False,
            }
            for dt in dates[1:]
        ]
    )

    cfg = TradingConfig(
        capital_inr=15000.0,
        max_open_positions=1,
        min_position_inr=4500.0,
        max_risk_per_trade_pct=0.05,
        max_hold_days=5,
        slippage_pct_each_side=0.0,
        fees=get_broker_fee_config("Dhan"),
        never_loss_mode=True,
    )
    bt = run_portfolio_backtest(oos_df, ohlcv_map, cfg)
    assert len(bt.trades) == 1
    trade = bt.trades.iloc[0]
    assert trade["exit_reason"] == "Never-Loss Breakeven Exit"
    assert float(trade["net_pnl"]) >= 0.0
    assert int(trade["hold_days"]) > 5


def test_split_entry_half_in_and_winner_top_up():
    from config import get_broker_fee_config

    dates = pd.bdate_range("2025-01-01", periods=10)
    # WINNER.NS enters around 100, bounces +2% on Day 2 (triggers Step 2!), then hits +12% TP on Day 4.
    # LOSER.NS enters around 100, drifts down without bouncing (never triggers Step 2!), hits SL on Day 3.
    win_df = pd.DataFrame(
        {
            "open":  [100, 100, 102, 106, 112, 112, 112, 112, 112, 112],
            "high":  [101, 101, 104, 108, 114, 114, 114, 114, 114, 114],
            "low":   [99,  99,  101, 105, 110, 110, 110, 110, 110, 110],
            "close": [100, 100, 103, 107, 113, 113, 113, 113, 113, 113],
            "volume": [1e6] * 10,
        },
        index=dates,
    )
    lose_df = pd.DataFrame(
        {
            "open":  [100, 100, 97, 94, 93, 93, 93, 93, 93, 93],
            "high":  [101, 101, 98, 95, 94, 94, 94, 94, 94, 94],
            "low":   [99,  98,  96, 92, 91, 91, 91, 91, 91, 91],
            "close": [100, 99,  97, 93, 92, 92, 92, 92, 92, 92],
            "volume": [1e6] * 10,
        },
        index=dates,
    )
    ohlcv_map = {"WINNER.NS": win_df, "LOSER.NS": lose_df}
    oos_df = pd.DataFrame(
        [
            {
                "date": dt,
                "ticker": tkr,
                "pred_win_prob": 0.70 if dt == dates[0] else 0.10,
                "pred_ret_mid_pct": 10.0,
                "adr_pct_20": 3.5,
                "atr_pct_14": 3.0,
                "avg_turnover_inr_20": 5e8,
                "nifty_above_ema50": 1.0,
                "sl_pct": 0.06,
                "tp_pct": 0.12,
                "is_candidate_setup": dt == dates[0],
            }
            for dt in dates
            for tkr in ["LOSER.NS", "WINNER.NS"]
        ]
    )

    cfg = TradingConfig(
        capital_inr=16000.0,
        max_open_positions=2,
        min_position_inr=4500.0,
        max_risk_per_trade_pct=0.06,
        max_hold_days=8,
        slippage_pct_each_side=0.0,
        fees=get_broker_fee_config("Dhan"),
        split_entry_mode=True,
    )
    bt = run_portfolio_backtest(oos_df, ohlcv_map, cfg)
    assert len(bt.trades) == 2
    loser_row = bt.trades[bt.trades["ticker"] == "LOSER.NS"].iloc[0]
    winner_row = bt.trades[bt.trades["ticker"] == "WINNER.NS"].iloc[0]
    # WINNER got topped up (nearly 2x shares compared to LOSER which never bounced)
    assert int(winner_row["qty"]) > int(loser_row["qty"])
    assert winner_row["exit_reason"] == "Target Hit"


def test_variable_max_positions_exceeds_fixed_cap():
    from config import get_broker_fee_config

    dates = pd.bdate_range("2025-01-01", periods=10)
    ohlcv_map = {}
    rows = []
    for idx in range(4):
        tkr = f"STK{idx}.NS"
        prices = 100.0 + np.arange(10) * 1.5
        ohlcv_map[tkr] = pd.DataFrame(
            {"open": prices, "high": prices * 1.02, "low": prices * 0.99, "close": prices * 1.01, "volume": [1e6] * 10},
            index=dates,
        )
        for dt in dates:
            rows.append(
                {
                    "date": dt,
                    "ticker": tkr,
                    "pred_win_prob": 0.70 if dt == dates[0] else 0.10,
                    "pred_ret_mid_pct": 12.0,
                    "adr_pct_20": 3.5,
                    "atr_pct_14": 3.0,
                    "avg_turnover_inr_20": 5e8,
                    "nifty_above_ema50": 1.0,
                    "sl_pct": 0.05,
                    "tp_pct": 0.15,
                    "is_candidate_setup": dt == dates[0],
                }
            )

    oos_df = pd.DataFrame(rows)
    # Even though max_open_positions=1, variable_max_positions=True lets all 4 stocks enter!
    cfg = TradingConfig(
        capital_inr=20000.0,
        max_open_positions=1,
        min_position_inr=4500.0,
        max_risk_per_trade_pct=0.05,
        max_hold_days=8,
        slippage_pct_each_side=0.0,
        fees=get_broker_fee_config("Dhan"),
        variable_max_positions=True,
    )
    bt = run_portfolio_backtest(oos_df, ohlcv_map, cfg)
    assert bt.metrics["max_simultaneous_open"] == 4
    assert len(bt.trades) == 4


def test_anti_knife_guard_blocks_severe_dumping():
    dates = pd.bdate_range("2025-01-01", periods=10)
    prices = 100.0 + np.arange(10) * 1.0
    ohlcv_map = {
        "KNIFE.NS": pd.DataFrame(
            {"open": prices, "high": prices * 1.02, "low": prices * 0.99, "close": prices, "volume": [1e6] * 10},
            index=dates,
        )
    }
    oos_df = pd.DataFrame(
        [
            {
                "date": dt,
                "ticker": "KNIFE.NS",
                "pred_win_prob": 0.75,
                "pred_ret_mid_pct": 12.0,
                "adr_pct_20": 4.0,
                "atr_pct_14": 3.5,
                "avg_turnover_inr_20": 5e8,
                "nifty_above_ema50": 1.0,
                "rs_20d": -18.0,
                "up_down_vol_10": 0.18,
                "sl_pct": 0.05,
                "tp_pct": 0.15,
                "is_candidate_setup": True,
            }
            for dt in dates
        ]
    )
    cfg = TradingConfig(capital_inr=20000.0, max_open_positions=2, min_position_inr=4500.0)
    bt = run_portfolio_backtest(oos_df, ohlcv_map, cfg)
    assert bt.metrics["total_trades"] == 0


def test_paper_trader_lifecycle(tmp_path: Path):
    db_file = tmp_path / "test_paper.db"
    tid = open_paper_trade(
        ticker="OLAELEC.NS",
        entry_price=80.0,
        quantity=60,
        stop_loss=74.0,
        target_price=90.0,
        max_hold_days=15,
        expected_net_pct=10.5,
        entry_date="2026-12-01",
        db_path=db_file,
    )
    assert tid > 0

    dates = pd.bdate_range("2026-12-01", periods=5)
    mock_ohlcv = {
        "OLAELEC.NS": pd.DataFrame(
            {
                "open": [80, 82, 85, 88, 91],
                "high": [81, 84, 87, 90, 92],
                "low": [79, 81, 84, 87, 89],
                "close": [80, 83, 86, 89, 91],
                "volume": [1e6] * 5,
            },
            index=dates,
        )
    }

    open_df, closed_df = list_paper_trades(ohlcv_map=mock_ohlcv, db_path=db_file)
    assert len(open_df) == 1
    assert closed_df.empty
    assert "Target Reached" in open_df.iloc[0]["action_alert"]

    close_paper_trade(tid, exit_price=91.0, exit_reason="Target Hit", exit_date="2026-12-07", db_path=db_file)
    open_df2, closed_df2 = list_paper_trades(ohlcv_map=mock_ohlcv, db_path=db_file)
    assert open_df2.empty
    assert len(closed_df2) == 1
    assert float(closed_df2.iloc[0]["net_pnl"]) > 500.0
