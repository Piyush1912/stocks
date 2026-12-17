"""End-to-end synthetic pipeline test covering universe, ML model, walk-forward, and signals."""

import numpy as np
import pandas as pd

from config import TradingConfig
from src.backtest import run_portfolio_backtest
from src.model import (
    build_panel_dataset,
    fit_model_on_df,
    generate_walk_forward_predictions,
)
from src.signals import scan_today_signals
from src.universe import filter_high_swing_universe


def _make_stock(n: int = 240, drift: float = 0.001, vol: float = 0.03, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    closes = [120.0]
    for _ in range(n - 1):
        closes.append(max(25.0, closes[-1] * (1.0 + drift + rng.normal(0, vol))))
    c = np.array(closes)
    o = c * (1.0 + rng.normal(0, 0.006, size=n))
    h = np.maximum(o, c) * (1.0 + rng.uniform(0.01, 0.03, size=n))
    low = np.minimum(o, c) * (1.0 - rng.uniform(0.01, 0.03, size=n))
    v = rng.integers(1_500_000, 4_000_000, size=n).astype(float)
    return pd.DataFrame({"open": o, "high": h, "low": low, "close": c, "volume": v}, index=dates)


def test_end_to_end_ml_and_scanner():
    cfg = TradingConfig(
        capital_inr=15000.0,
        max_open_positions=3,
        min_adr_pct=2.0,
        min_atr_pct=1.8,
        min_daily_turnover_inr=1e7,
    )
    tickers = ["OLAELEC.NS", "SUZLON.NS", "PAYTM.NS", "IREDA.NS", "RVNL.NS"]
    ohlcv_map = {"^NSEI": _make_stock(240, drift=0.0005, vol=0.01, seed=100)}
    for i, t in enumerate(tickers):
        ohlcv_map[t] = _make_stock(240, drift=0.0015, vol=0.028, seed=10 + i)

    meta_df = pd.DataFrame(
        [
            {"ticker": t, "company_name": t.replace(".NS", ""), "industry": "Tech", "is_watchlist": True}
            for t in tickers
        ]
    )

    universe_df = filter_high_swing_universe(ohlcv_map, meta_df, cfg)
    assert len(universe_df) == len(tickers)

    panel_df = build_panel_dataset(ohlcv_map, tickers, cfg, include_labels=True)
    assert not panel_df.empty
    assert "xs_rank_ret_5d" in panel_df.columns

    oos_df = generate_walk_forward_predictions(panel_df, cfg, n_splits=2)
    assert not oos_df.empty

    bt = run_portfolio_backtest(oos_df, ohlcv_map, cfg)
    assert not bt.equity_curve.empty

    prod_model = fit_model_on_df(panel_df, cfg)
    assert "xs_rank_ret_5d" in prod_model.feature_columns
    assert len(prod_model.clip_bounds) > 0
    signals_df, regime_info = scan_today_signals(ohlcv_map, universe_df, prod_model, cfg)
    assert not signals_df.empty
    assert "status" in regime_info
    assert "net_expected_mid_pct" in signals_df.columns
    assert "reasons" in signals_df.columns
    assert "split_plan" in signals_df.columns
    first_plan = signals_df.iloc[0]["split_plan"]
    if first_plan is not None:
        assert (
            first_plan["step1_qty"] + first_plan["step2_qty"] + first_plan["step3_qty"]
            == int(signals_df.iloc[0]["suggested_qty"])
        )
