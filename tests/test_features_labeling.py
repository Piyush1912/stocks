"""Unit tests for feature engineering (no look-ahead) and triple-barrier labeling."""

import numpy as np
import pandas as pd

from config import TradingConfig
from src.features import FEATURE_COLUMNS, build_market_regime_df, compute_stock_features
from src.labeling import label_triple_barrier


def _make_synthetic_ohlcv(n_days: int = 120, trend: float = 0.002, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    closes = [100.0]
    for _ in range(n_days - 1):
        closes.append(closes[-1] * (1.0 + trend + rng.normal(0, 0.02)))
    close_arr = np.array(closes)
    open_arr = close_arr * (1.0 + rng.normal(0, 0.005, size=n_days))
    high_arr = np.maximum(open_arr, close_arr) * (1.0 + rng.uniform(0.005, 0.025, size=n_days))
    low_arr = np.minimum(open_arr, close_arr) * (1.0 - rng.uniform(0.005, 0.025, size=n_days))
    vol_arr = rng.integers(500_000, 2_000_000, size=n_days).astype(float)
    return pd.DataFrame(
        {"open": open_arr, "high": high_arr, "low": low_arr, "close": close_arr, "volume": vol_arr},
        index=dates,
    )


def test_features_have_no_future_leakage():
    cfg = TradingConfig()
    stock_df = _make_synthetic_ohlcv(120)
    nifty_df = _make_synthetic_ohlcv(120, trend=0.0005, seed=99)

    reg1 = build_market_regime_df({"^NSEI": nifty_df}, cfg)
    feat1 = compute_stock_features(stock_df, reg1, cfg)

    # Perturb the last 10 days massively and ensure features on day 80 are identical
    stock_df2 = stock_df.copy()
    stock_df2.iloc[-10:, stock_df2.columns.get_loc("close")] *= 2.0
    stock_df2.iloc[-10:, stock_df2.columns.get_loc("high")] *= 2.0
    feat2 = compute_stock_features(stock_df2, reg1, cfg)

    check_date = stock_df.index[80]
    pd.testing.assert_series_equal(
        feat1.loc[check_date, FEATURE_COLUMNS],
        feat2.loc[check_date, FEATURE_COLUMNS],
    )


def test_triple_barrier_hits_target_and_stoploss():
    cfg = TradingConfig(min_sl_pct=0.05, max_sl_pct=0.05, min_tp_pct=0.10, max_tp_pct=0.10, max_hold_days=10, slippage_pct_each_side=0.0)
    dates = pd.bdate_range("2025-01-01", periods=30)
    df = pd.DataFrame(
        {
            "open": [100.0] * 30,
            "high": [102.0] * 30,
            "low": [98.0] * 30,
            "close": [100.0] * 30,
            "volume": [1_000_000.0] * 30,
            "sl_pct": [0.05] * 30,
            "tp_pct": [0.10] * 30,
        },
        index=dates,
    )
    # Day 0 signal enters at Day 1 open (100). Day 3 hits high=111 -> TP (+10%)
    df.iloc[3, df.columns.get_loc("high")] = 111.0
    # Day 12 signal enters at Day 13 open (100). Day 14 drops low=94 -> SL (-5%)
    df.iloc[14, df.columns.get_loc("low")] = 94.0

    labeled = label_triple_barrier(df, cfg)
    assert labeled.iloc[0]["barrier_outcome"] == "TP"
    assert labeled.iloc[0]["barrier_hold_days"] == 3.0
    assert labeled.iloc[0]["label_win"] == 1.0

    assert labeled.iloc[12]["barrier_outcome"] == "SL"
    assert labeled.iloc[12]["barrier_hold_days"] == 2.0
    assert labeled.iloc[12]["label_win"] == 0.0
