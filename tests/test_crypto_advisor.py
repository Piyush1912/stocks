"""Unit tests for standalone crypto_advisor.py (no network calls)."""

import numpy as np
import pandas as pd

from crypto_advisor import (
    CryptoConfig,
    TOP8_CRYPTO_UNIVERSE,
    run_crypto_backtest,
    scan_today_crypto_signals,
)


def _make_crypto_trend(start_px: float, drift: float, vol: float = 0.02, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=220, freq="D")
    rets = drift + rng.normal(0.0, vol, size=len(dates))
    closes = start_px * np.cumprod(1.0 + rets)
    opens = closes * (1.0 - 0.005)
    highs = np.maximum(opens, closes) * 1.015
    lows = np.minimum(opens, closes) * 0.985
    vols = np.full(len(dates), 50_000_000.0)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=dates,
    )


def test_crypto_backtest_and_scanner_fractional_and_tax():
    ohlcv = {
        "BTC-USD": _make_crypto_trend(40000.0, 0.003, vol=0.012, seed=10),
        "SOL-USD": _make_crypto_trend(50.0, 0.006, vol=0.018, seed=11),
        "ETH-USD": _make_crypto_trend(2500.0, 0.002, vol=0.015, seed=12),
        "ADA-USD": _make_crypto_trend(1.0, -0.002, vol=0.02, seed=13),
    }
    cfg_pre = CryptoConfig(capital_inr=20000.0, india_vda_tax_rate=0.0)
    cfg_tax = CryptoConfig(capital_inr=20000.0, india_vda_tax_rate=0.312)

    res_pre = run_crypto_backtest(ohlcv, cfg_pre, start_date="2022-03-01", end_date="2022-08-08")
    res_tax = run_crypto_backtest(ohlcv, cfg_tax, start_date="2022-03-01", end_date="2022-08-08")

    # Fractional sizing must let Rs 20k trade expensive coins like BTC-USD ($40k+)
    assert res_pre["metrics"]["end_capital"] > 20000.0
    assert res_pre["metrics"]["total_fees_inr"] >= 0.0
    assert res_tax["metrics"]["total_india_tax_inr"] >= 0.0
    assert res_tax["metrics"]["end_capital"] <= res_pre["metrics"]["end_capital"]

    picks_df, regime = scan_today_crypto_signals(ohlcv, cfg_pre)
    assert regime["btc_uptrend"] is True
    assert not picks_df.empty
    assert list(picks_df["signal"]) == sorted(
        picks_df["signal"], key=lambda s: {"BUY": 0, "WATCH": 1, "SKIP": 2}[s]
    )
    assert len(TOP8_CRYPTO_UNIVERSE) == 8
