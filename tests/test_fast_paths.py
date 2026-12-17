"""Fast paths must agree with their slow, obviously-correct references."""

import numpy as np
import pandas as pd
import pytest
import requests

from config import TradingConfig
from src import data_loader, notifier
from src.features import RANK_COLS, RANK_SOURCE_COLS, add_cross_sectional_ranks
from src.labeling import label_triple_barrier
from src.universe import compute_atr
from tests.reference import label_triple_barrier_rowwise

LABEL_COLUMNS = ["barrier_gross_ret_pct", "barrier_hold_days", "barrier_outcome", "label_win"]


def _random_bars(n: int, seed: int, vol: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, vol, n))
    open_ = close * (1.0 + rng.normal(0.0, vol / 2, n))
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1.0 + rng.uniform(0.0, vol, n)),
            "low": np.minimum(open_, close) * (1.0 - rng.uniform(0.0, vol, n)),
            "close": close,
            "sl_pct": rng.uniform(0.045, 0.12, n),
            "tp_pct": rng.uniform(0.08, 0.25, n),
        },
        index=pd.bdate_range("2024-01-01", periods=n),
    )
    # Rows the labeller must skip: no barrier yet, and a missing or zero open.
    frame.iloc[:14, frame.columns.get_indexer(["sl_pct", "tp_pct"])] = np.nan
    if n > 55:
        frame.iloc[40, frame.columns.get_loc("open")] = np.nan
        frame.iloc[55, frame.columns.get_loc("open")] = 0.0
    return frame


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("vol", [0.005, 0.03, 0.08])
@pytest.mark.parametrize("max_hold_days", [5, 25])
def test_vectorised_labels_match_rowwise_reference(seed: int, vol: float, max_hold_days: int) -> None:
    cfg = TradingConfig(max_hold_days=max_hold_days)
    bars = _random_bars(160, seed, vol)
    fast = label_triple_barrier(bars, cfg)
    slow = label_triple_barrier_rowwise(bars, cfg)
    pd.testing.assert_frame_equal(fast[LABEL_COLUMNS], slow[LABEL_COLUMNS], rtol=1e-12)
    assert set(fast["barrier_outcome"]) >= {"SL", "TP"} or vol < 0.01


def test_labels_empty_when_history_shorter_than_hold_window() -> None:
    cfg = TradingConfig(max_hold_days=25)
    assert label_triple_barrier(_random_bars(27, 1, 0.02), cfg).empty


def test_atr_first_bar_uses_high_minus_low() -> None:
    bars = _random_bars(30, 3, 0.02)
    atr1 = compute_atr(bars, period=1)
    assert atr1.iloc[0] == pytest.approx(bars["high"].iloc[0] - bars["low"].iloc[0])
    prev_close = bars["close"].shift(1)
    expected = pd.concat(
        [bars["high"] - bars["low"], (bars["high"] - prev_close).abs(), (bars["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    pd.testing.assert_series_equal(atr1, expected, check_names=False)


def test_cross_sectional_ranks_match_per_column_rank() -> None:
    rng = np.random.default_rng(5)
    panel = pd.DataFrame(rng.normal(size=(60, len(RANK_SOURCE_COLS))), columns=RANK_SOURCE_COLS)
    panel["date"] = np.repeat(pd.bdate_range("2025-01-01", periods=6), 10)
    panel.iloc[3, 0] = np.nan
    ranked = add_cross_sectional_ranks(panel)
    for source, rank_col in zip(RANK_SOURCE_COLS, RANK_COLS, strict=True):
        pd.testing.assert_series_equal(
            ranked[rank_col], panel.groupby("date")[source].rank(pct=True), check_names=False
        )
    assert "xs_rank_ret_1d" not in panel.columns  # input is not mutated


@pytest.mark.parametrize(
    ("typed", "expected"),
    [("olaelec", "OLAELEC.NS"), (" Suzlon.ns ", "SUZLON.NS"), ("500325.BO", "500325.BO"), ("^nsei", "^NSEI"), ("  ", "")],
)
def test_normalize_ticker(typed: str, expected: str) -> None:
    assert data_loader.normalize_ticker(typed) == expected


def test_symbol_list_is_downloaded_at_most_once_a_day(tmp_path, monkeypatch) -> None:
    calls = []
    listing = pd.DataFrame(
        {"ticker": ["AAA.NS", "BBB.NS"], "company_name": ["A", "B"], "industry": ["X", "Y"], "source": "nifty500"}
    )

    def fake_download() -> pd.DataFrame:
        calls.append(1)
        return listing if len(calls) == 1 else pd.DataFrame()

    monkeypatch.setattr(data_loader, "download_nifty500_symbols", fake_download)
    db = tmp_path / "t.db"
    first = data_loader.fetch_nifty500_symbols(db)
    second = data_loader.fetch_nifty500_symbols(db)
    assert len(calls) == 1
    assert first["ticker"].tolist() == second["ticker"].tolist() == ["AAA.NS", "BBB.NS"]

    # Next day: the download fails, so the cached list is served and not retried that day.
    monkeypatch.setattr(data_loader, "_today", lambda: "2099-01-01")
    assert data_loader.fetch_nifty500_symbols(db)["ticker"].tolist() == ["AAA.NS", "BBB.NS"]
    assert data_loader.fetch_nifty500_symbols(db)["ticker"].tolist() == ["AAA.NS", "BBB.NS"]
    assert len(calls) == 2


def test_symbol_list_falls_back_when_nothing_is_cached(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(data_loader, "download_nifty500_symbols", pd.DataFrame)
    fallback = data_loader.fetch_nifty500_symbols(tmp_path / "t.db")
    assert set(fallback["source"]) == {"fallback"}


def test_normalize_ohlcv_handles_both_yfinance_column_layouts() -> None:
    dates = pd.date_range("2026-01-01", periods=3, tz="Asia/Kolkata")
    flat = pd.DataFrame(
        {"Open": [1.0, 2.0, 3.0], "High": [2.0, 3.0, 1.0], "Low": [0.5, 1.5, 2.5], "Close": [1.5, 2.5, 2.0],
         "Volume": [10.0, np.nan, 30.0]},
        index=dates,
    )
    rows = data_loader.normalize_ohlcv(flat, "AAA.NS")
    # Third bar has high < low and is dropped; missing volume becomes zero.
    assert rows["date"].tolist() == ["2026-01-01", "2026-01-02"]
    assert rows["volume"].tolist() == [10.0, 0.0]
    assert rows.columns.tolist() == ["ticker", "date", "open", "high", "low", "close", "volume"]

    for nested in (
        pd.concat({"AAA.NS": flat}, axis=1),
        pd.concat({"AAA.NS": flat}, axis=1).swaplevel(axis=1),
    ):
        pd.testing.assert_frame_equal(data_loader.normalize_ohlcv(nested, "AAA.NS"), rows)
        assert data_loader.normalize_ohlcv(nested, "ZZZ.NS") is None
    assert data_loader.normalize_ohlcv(None, "AAA.NS") is None


def test_telegram_failure_message_never_contains_the_bot_token(monkeypatch) -> None:
    token = "123456:SECRET-TOKEN"

    def failing_post(url: str, **_: object) -> None:
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")

    monkeypatch.setattr(notifier.requests, "post", failing_post)
    ok, message = notifier.send_telegram_alert(token, "42", "hello")
    assert not ok
    assert token not in message
    assert "SECRET" not in message
