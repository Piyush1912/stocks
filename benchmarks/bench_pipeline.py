"""Stage-by-stage timing of the pipeline on a synthetic Nifty-500-sized market.

Run before and after a performance change, on the same machine:

    .venv/bin/python -m benchmarks.bench_pipeline
    .venv/bin/python -m benchmarks.bench_pipeline --tickers 120 --profile panel

Prices are random but seeded, so two runs time identical work.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from config import TradingConfig
from src.backtest import run_portfolio_backtest
from src.data_loader import ensure_db, load_cached_ohlcv
from src.features import add_cross_sectional_ranks, build_market_regime_df, compute_stock_features
from src.model import build_panel_dataset
from src.momentum_rotation import (
    compute_market_breadth,
    run_momentum_rotation_backtest,
    scan_momentum_picks,
)
from src.universe import filter_high_swing_universe

TRADING_DAYS_3Y = 780
PROFILE_ROWS = 25


def synthetic_market(n_tickers: int, n_days: int, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Seeded random-walk OHLCV for the index, the VIX and `n_tickers` liquid stocks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-11-30", periods=n_days)

    def walk(start: float, drift: float, vol: float) -> pd.DataFrame:
        close = start * np.cumprod(1.0 + drift + rng.normal(0.0, vol, n_days))
        open_ = close * (1.0 + rng.normal(0.0, 0.006, n_days))
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.005, 0.03, n_days))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.005, 0.03, n_days))
        volume = rng.integers(2_000_000, 9_000_000, n_days).astype(float)
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=dates,
        )

    market = {"^NSEI": walk(22000.0, 0.0004, 0.008), "^INDIAVIX": walk(15.0, 0.0, 0.03)}
    for i in range(n_tickers):
        market[f"SYN{i:03d}.NS"] = walk(float(rng.uniform(80, 900)), 0.0008, 0.022)
    return market


def write_market(market: dict[str, pd.DataFrame], db_path: Path) -> None:
    """Store the market in the app's own SQLite layout so the load path is timed for real."""
    frames = [
        df.assign(ticker=ticker, date=df.index.strftime("%Y-%m-%d")) for ticker, df in market.items()
    ]
    rows = pd.concat(frames, ignore_index=True)[
        ["ticker", "date", "open", "high", "low", "close", "volume"]
    ]
    conn = ensure_db(db_path)
    try:
        rows.to_sql("ohlcv", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


def fake_predictions(panel: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Stand-in for model output, so the backtest is timed without training a model."""
    rng = np.random.default_rng(seed)
    scored = panel.dropna(subset=["label_win"]).copy()
    scored["pred_win_prob"] = rng.uniform(0.3, 0.8, len(scored))
    scored["pred_ret_mid_pct"] = rng.uniform(1.0, 9.0, len(scored))
    return scored


def stages(db_path: Path, n_tickers: int) -> dict[str, Callable[[], object]]:
    """Each pipeline stage as a no-argument call; inputs are built once, outside the timing."""
    cfg = TradingConfig(min_daily_turnover_inr=1e7)
    market = load_cached_ohlcv(db_path=db_path)
    tickers = [t for t in market if not t.startswith("^")]
    meta = pd.DataFrame(
        {"ticker": tickers, "company_name": tickers, "industry": "Synthetic", "is_watchlist": False}
    )
    regime = build_market_regime_df(market, cfg)
    panel = build_panel_dataset(market, tickers, cfg, include_labels=True)
    predictions = fake_predictions(panel)
    one = market[tickers[0]]
    return {
        "load": lambda: load_cached_ohlcv(db_path=db_path),
        "features_one": lambda: compute_stock_features(one, regime, cfg),
        "panel": lambda: build_panel_dataset(market, tickers, cfg, include_labels=True),
        "ranks": lambda: add_cross_sectional_ranks(panel),
        "universe": lambda: filter_high_swing_universe(market, meta, cfg),
        "breadth": lambda: compute_market_breadth(market),
        "momentum_scan": lambda: scan_momentum_picks(market, meta, tickers, cfg),
        "momentum_backtest": lambda: run_momentum_rotation_backtest(
            market, tickers, cfg, start_date="2025-03-27", min_turnover_inr=1e7
        ),
        "ml_backtest": lambda: run_portfolio_backtest(predictions, market, cfg),
    }


def best_seconds(call: Callable[[], object], repeats: int) -> float:
    """Fastest of `repeats` runs; the minimum is the least noisy estimate of the work itself."""
    timings = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        timings.append(time.perf_counter() - started)
    return min(timings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", type=int, default=500)
    parser.add_argument("--days", type=int, default=TRADING_DAYS_3Y)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", help="print a cProfile of this one stage instead of timing all")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "bench.db"
        write_market(synthetic_market(args.tickers, args.days), db_path)
        calls = stages(db_path, args.tickers)

        if args.profile:
            if args.profile not in calls:
                parser.error(f"unknown stage {args.profile!r}; choose from {tuple(calls)}")
            profiler = cProfile.Profile()
            profiler.runcall(calls[args.profile])
            pstats.Stats(profiler, stream=sys.stdout).sort_stats("cumulative").print_stats(PROFILE_ROWS)
            return 0

        sys.stdout.write(f"{args.tickers} tickers x {args.days} days, best of {args.repeats}\n")
        for name, call in calls.items():
            sys.stdout.write(f"{name:20s} {best_seconds(call, args.repeats) * 1000.0:10.1f} ms\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
