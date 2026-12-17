"""Unit tests for Breadth-Protected Momentum Rotation strategy."""

import numpy as np
import pandas as pd

from config import TradingConfig, get_broker_fee_config
from src.momentum_rotation import (
    compute_market_breadth,
    run_momentum_rotation_backtest,
    scan_momentum_picks,
)


def _make_trend_stock(n: int = 300, daily_drift: float = 0.002, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-06-01", periods=n)
    closes = [100.0]
    for _ in range(n - 1):
        closes.append(max(25.0, closes[-1] * (1.0 + daily_drift + rng.normal(0, 0.018))))
    c = np.array(closes)
    o = c * (1.0 + rng.normal(0, 0.004, size=n))
    h = np.maximum(o, c) * 1.02
    low = np.minimum(o, c) * 0.98
    v = np.full(n, 8_000_000.0)
    return pd.DataFrame({"open": o, "high": h, "low": low, "close": c, "volume": v}, index=dates)


def test_momentum_rotation_backtest_and_scanner():
    dhan = get_broker_fee_config("Dhan")
    cfg = TradingConfig(
        capital_inr=20000.0,
        max_open_positions=2,
        min_adr_pct=2.5,
        fees=dhan,
    )
    tickers = ["LEAD1.NS", "LEAD2.NS", "LEAD3.NS", "WEAK.NS"]
    ohlcv_map = {
        "^NSEI": _make_trend_stock(300, daily_drift=0.0004, seed=10),
        "LEAD1.NS": _make_trend_stock(300, daily_drift=0.0025, seed=11),
        "LEAD2.NS": _make_trend_stock(300, daily_drift=0.0020, seed=12),
        "LEAD3.NS": _make_trend_stock(300, daily_drift=0.0015, seed=13),
        "WEAK.NS": _make_trend_stock(300, daily_drift=-0.0050, seed=99),
    }

    breadth = compute_market_breadth(ohlcv_map)
    assert not breadth.empty
    assert breadth.iloc[-1] >= 50.0

    bt = run_momentum_rotation_backtest(
        ohlcv_map,
        tickers,
        cfg,
        start_date="2025-02-01",
        end_date=None,
        rebal_days=20,
        min_turnover_inr=1e8,
    )
    assert not bt.equity_curve.empty
    assert bt.metrics["end_capital"] > 20000.0

    meta_df = pd.DataFrame([{"ticker": t, "company_name": t, "industry": "Tech"} for t in tickers])
    picks, regime = scan_momentum_picks(ohlcv_map, meta_df, tickers, cfg, min_turnover_inr=1e8)
    assert not picks.empty
    assert "WEAK.NS" not in picks["ticker"].tolist()
    assert "Healthy Breadth" in str(regime["status"])
