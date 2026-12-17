"""Adaptive Triple-Barrier labeling for 5-15 day swing trades."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config import TradingConfig

# A trade counts as a win only if it clears the ~1% round-trip fee with room to spare.
WIN_GROSS_RETURN_PCT = 2.0


def label_triple_barrier(
    feat_df: pd.DataFrame,
    cfg: TradingConfig,
) -> pd.DataFrame:
    """
    Simulate realistic next-open entry and ATR-scaled Target / Stop-Loss / timeout.

    At close of day t, entry happens at open[t+1] (with slippage).
    From day t+1 through t+max_hold_days, we check if Stop-Loss or Target hits first;
    when both hit on the same day the stop-loss is assumed to come first.

    All rows are labelled at once on a (rows x max_hold_days) window matrix; the
    row-by-row version this replaced is kept as the oracle in tests/reference.py.
    """
    max_h = cfg.max_hold_days
    if feat_df.empty or len(feat_df) <= max_h + 2:
        return pd.DataFrame()

    opens = feat_df["open"].to_numpy(dtype=float)
    highs = feat_df["high"].to_numpy(dtype=float)
    lows = feat_df["low"].to_numpy(dtype=float)
    closes = feat_df["close"].to_numpy(dtype=float)

    n = len(feat_df)
    n_lab = n - max_h - 1  # rows with a full forward window
    slip = cfg.slippage_pct_each_side

    sl_pct = feat_df["sl_pct"].to_numpy(dtype=float)[:n_lab]
    tp_pct = feat_df["tp_pct"].to_numpy(dtype=float)[:n_lab]
    entry = opens[1 : n_lab + 1] * (1.0 + slip)
    sl_price = entry * (1.0 - sl_pct)
    tp_price = entry * (1.0 + tp_pct)
    # NaN compares False, so `entry > 0` also drops rows with a missing open.
    valid = ~np.isnan(sl_pct) & ~np.isnan(tp_pct) & (entry > 0)

    # Row t of each window holds days t+1 .. t+max_h.
    win_open = sliding_window_view(opens[1:], max_h)[:n_lab]
    hit_sl = sliding_window_view(lows[1:], max_h)[:n_lab] <= sl_price[:, None]
    hit_tp = sliding_window_view(highs[1:], max_h)[:n_lab] >= tp_price[:, None]
    hit = hit_sl | hit_tp
    any_hit = hit.any(axis=1)
    first = hit.argmax(axis=1)
    rows = np.arange(n_lab)
    is_sl = any_hit & hit_sl[rows, first]
    is_tp = any_hit & ~is_sl

    # On the entry day the fill is the barrier itself; later days can gap through it at the open.
    open_at_hit = win_open[rows, first]
    later_day = first > 0
    sl_fill = np.minimum(np.where(later_day, open_at_hit, entry), sl_price)
    tp_fill = np.where(later_day, np.maximum(open_at_hit, tp_price), tp_price)
    fill = np.where(is_sl, sl_fill, np.where(is_tp, tp_fill, closes[max_h : max_h + n_lab]))

    gross_rets = np.full(n, np.nan)
    hold_days = np.full(n, np.nan)
    outcomes = np.full(n, "", dtype=object)
    with np.errstate(divide="ignore", invalid="ignore"):  # invalid rows are masked out below
        gross_ret_pct = (fill * (1.0 - slip) - entry) / entry * 100.0
    gross_rets[:n_lab] = np.where(valid, gross_ret_pct, np.nan)
    hold_days[:n_lab] = np.where(valid, np.where(any_hit, first + 1.0, float(max_h)), np.nan)
    outcomes[:n_lab] = np.where(valid, np.where(is_sl, "SL", np.where(is_tp, "TP", "TIME")), "")

    out = feat_df.copy()
    out["barrier_gross_ret_pct"] = gross_rets
    out["barrier_hold_days"] = hold_days
    out["barrier_outcome"] = outcomes
    out["label_win"] = np.where(
        np.isnan(gross_rets),
        np.nan,
        (gross_rets >= WIN_GROSS_RETURN_PCT).astype(float),
    )
    return out
