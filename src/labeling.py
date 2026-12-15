"""Adaptive Triple-Barrier labeling for 5-15 day swing trades."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TradingConfig


def label_triple_barrier(
    feat_df: pd.DataFrame,
    cfg: TradingConfig,
) -> pd.DataFrame:
    """
    Simulate realistic next-open entry and ATR-scaled Target / Stop-Loss / 15-day timeout.

    At close of day t, entry happens at open[t+1] (with slippage).
    From day t+1 through t+max_hold_days, we check if Stop-Loss or Target hits first.
    """
    if feat_df.empty or len(feat_df) <= cfg.max_hold_days + 2:
        return pd.DataFrame()

    opens = feat_df["open"].to_numpy(dtype=float)
    highs = feat_df["high"].to_numpy(dtype=float)
    lows = feat_df["low"].to_numpy(dtype=float)
    closes = feat_df["close"].to_numpy(dtype=float)
    sl_pcts = feat_df["sl_pct"].to_numpy(dtype=float)
    tp_pcts = feat_df["tp_pct"].to_numpy(dtype=float)

    n = len(feat_df)
    gross_rets = np.full(n, np.nan, dtype=float)
    hold_days = np.full(n, np.nan, dtype=float)
    outcomes = np.full(n, "", dtype=object)

    slip = cfg.slippage_pct_each_side
    max_h = cfg.max_hold_days

    for t in range(n - max_h - 1):
        sl_p = sl_pcts[t]
        tp_p = tp_pcts[t]
        if np.isnan(sl_p) or np.isnan(tp_p):
            continue

        entry = opens[t + 1] * (1.0 + slip)
        if entry <= 0 or np.isnan(entry):
            continue

        sl_price = entry * (1.0 - sl_p)
        tp_price = entry * (1.0 + tp_p)

        exit_price = closes[t + max_h] * (1.0 - slip)
        days_held = max_h
        outcome = "TIME"

        for d in range(1, max_h + 1):
            idx = t + d
            bar_low = lows[idx]
            bar_high = highs[idx]

            # Conservative tie-breaker: if both hit on same day, assume stop-loss hit first.
            if bar_low <= sl_price:
                # If day opens gapped below SL, fill at open; else at SL price
                fill = min(opens[idx], sl_price) if d > 1 else min(entry, sl_price)
                exit_price = fill * (1.0 - slip)
                days_held = d
                outcome = "SL"
                break
            if bar_high >= tp_price:
                fill = max(opens[idx], tp_price) if d > 1 else tp_price
                exit_price = fill * (1.0 - slip)
                days_held = d
                outcome = "TP"
                break

        gross_rets[t] = (exit_price - entry) / entry * 100.0
        hold_days[t] = float(days_held)
        outcomes[t] = outcome

    out = feat_df.copy()
    out["barrier_gross_ret_pct"] = gross_rets
    out["barrier_hold_days"] = hold_days
    out["barrier_outcome"] = outcomes
    # Win = closed comfortably positive after overcoming typical ~1% Groww round-trip fee
    out["label_win"] = np.where(
        np.isnan(gross_rets),
        np.nan,
        (gross_rets >= 2.0).astype(float),
    )
    return out
