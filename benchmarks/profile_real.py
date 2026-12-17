"""cProfile of the real pipeline on the locally cached market data.

Needs storage/swing_advisor.db (run the app's download step once first):

    .venv/bin/python -m benchmarks.profile_real            # AI Dip / Pullback pipeline
    .venv/bin/python -m benchmarks.profile_real momentum   # Momentum Rotation pipeline

Prints wall time per stage, then the profiler's view of this project's own functions.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from config import TradingConfig
from src.backtest import run_portfolio_backtest
from src.data_loader import get_target_tickers, load_cached_ohlcv
from src.model import build_panel_dataset, fit_model_on_df, generate_walk_forward_predictions
from src.momentum_rotation import run_momentum_rotation_backtest, scan_momentum_picks
from src.signals import scan_today_signals
from src.universe import filter_high_swing_universe

PROJECT_FILES = r"stocks/(src|app|config|crypto_advisor)"
PROFILE_ROWS = 30

stage_seconds: dict[str, float] = {}


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Record the wall time of one pipeline stage."""
    started = time.perf_counter()
    yield
    stage_seconds[name] = time.perf_counter() - started


def run_dip_pipeline() -> None:
    """Everything the app's 'Download Prices & Train AI' button does after the download."""
    cfg = TradingConfig()
    with stage("symbol list"):
        tickers, meta = get_target_tickers(cfg)
    with stage("load prices"):
        market = load_cached_ohlcv()
    with stage("build panel"):
        panel = build_panel_dataset(market, tickers, cfg, include_labels=True)
    with stage("walk-forward training"):
        oos = generate_walk_forward_predictions(panel, cfg, n_splits=4)
    with stage("backtest"):
        run_portfolio_backtest(oos, market, cfg)
    with stage("final model fit"):
        model = fit_model_on_df(panel, cfg)
    with stage("universe filter"):
        universe = filter_high_swing_universe(market, meta, cfg)
    with stage("scan today"):
        scan_today_signals(market, universe, model, cfg)


def run_momentum_pipeline() -> None:
    """Everything the Momentum Rotation mode does on a scan."""
    cfg = TradingConfig(max_open_positions=3, min_adr_pct=2.5)
    with stage("symbol list"):
        tickers, meta = get_target_tickers(cfg)
    with stage("load prices"):
        market = load_cached_ohlcv()
    with stage("universe filter"):
        filter_high_swing_universe(market, meta, cfg)
    with stage("scan today"):
        scan_momentum_picks(market, meta, tickers, cfg)
    with stage("backtest"):
        run_momentum_rotation_backtest(market, tickers, cfg)


PIPELINES: dict[str, Callable[[], None]] = {
    "dip": run_dip_pipeline,
    "momentum": run_momentum_pipeline,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pipeline", nargs="?", default="dip", choices=tuple(PIPELINES))
    args = parser.parse_args(argv)

    profiler = cProfile.Profile()
    profiler.runcall(PIPELINES[args.pipeline])

    total = sum(stage_seconds.values())
    for name, seconds in stage_seconds.items():
        sys.stdout.write(f"{name:24s} {seconds:8.2f} s  {seconds / total:6.1%}\n")
    sys.stdout.write(f"{'total':24s} {total:8.2f} s\n\n")
    stats = pstats.Stats(profiler, stream=sys.stdout).sort_stats("cumulative")
    stats.print_stats(PROJECT_FILES, PROFILE_ROWS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
