"""Feature engineering for high-swing NSE stocks and market regime context."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TradingConfig
from src.universe import true_range, wilder_average

FEATURE_COLUMNS = [
    "dist_ema10_pct",
    "dist_ema20_pct",
    "dist_ema50_pct",
    "ema10_above_ema20",
    "ema20_slope_5d",
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "rs_5d",
    "rs_20d",
    "rs_60d",
    "atr_pct_14",
    "adr_pct_20",
    "atr_ratio_5_20",
    "bb_width_20",
    "bb_pos_20",
    "range_pos_20",
    "range_pos_60",
    "rsi_14",
    "candle_body_pct",
    "close_near_high",
    "vol_ratio_5_20",
    "vol_spike_1d",
    "up_down_vol_10",
    "nifty_ret_5d",
    "nifty_ret_20d",
    "nifty_above_ema50",
    "vix_level",
    "vix_chg_5d",
]

RANK_SOURCE_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "atr_pct_14",
    "vol_spike_1d",
    "rsi_14",
    "dist_ema20_pct",
]
RANK_COLS = [f"xs_rank_{col}" for col in RANK_SOURCE_COLS]
ALL_FEATURE_COLUMNS = FEATURE_COLUMNS + RANK_COLS

# Longest lookback is 60 days; a few more are needed before the first usable row.
MIN_HISTORY_DAYS = 65
RETURN_LOOKBACKS = (1, 3, 5, 10, 20, 60)
# India VIX level assumed when the index has no data for a day.
NEUTRAL_VIX = 15.0


def add_cross_sectional_ranks(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Compute per-day percentile rank across all stocks on that exact trading date."""
    if df.empty:
        return df.copy()
    # One grouped rank over all columns: grouping by date once instead of once per column.
    ranks = df.groupby(date_col)[RANK_SOURCE_COLS].rank(pct=True)
    ranks.columns = RANK_COLS
    return pd.concat([df, ranks], axis=1)


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = wilder_average(gain, period)
    avg_loss = wilder_average(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_market_regime_df(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: TradingConfig,
) -> pd.DataFrame:
    """Build daily Nifty 50 + India VIX market mood features."""
    nifty = ohlcv_map.get(cfg.nifty_ticker)
    if nifty is None or nifty.empty:
        return pd.DataFrame()

    n_close = nifty["close"]
    n_ema50 = n_close.ewm(span=50, adjust=False).mean()
    reg = pd.DataFrame(index=nifty.index)
    reg["nifty_ret_5d"] = n_close.pct_change(5) * 100.0
    reg["nifty_ret_20d"] = n_close.pct_change(20) * 100.0
    reg["nifty_ret_60d"] = n_close.pct_change(60) * 100.0
    reg["nifty_above_ema50"] = (n_close - n_ema50) / n_ema50.replace(0.0, np.nan) * 100.0

    vix = ohlcv_map.get(cfg.vix_ticker)
    if vix is not None and not vix.empty:
        v_aligned = vix["close"].reindex(nifty.index).ffill()
        reg["vix_level"] = v_aligned
        reg["vix_chg_5d"] = v_aligned.pct_change(5) * 100.0
    else:
        reg["vix_level"] = 15.0
        reg["vix_chg_5d"] = 0.0

    return reg


def compute_stock_features(
    df: pd.DataFrame,
    regime_df: pd.DataFrame,
    cfg: TradingConfig,
) -> pd.DataFrame:
    """Compute strictly backward-looking technical and regime features for one stock."""
    if df is None or len(df) < MIN_HISTORY_DAYS:
        return pd.DataFrame()

    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_p = df["open"]
    vol = df["volume"]

    # Columns are collected in a dict and the frame is built once at the end: inserting
    # ~40 columns one by one into a DataFrame cost more than computing them.
    cols: dict[str, pd.Series | float] = {
        "open": open_p,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    }

    ema10 = close.ewm(span=10, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    cols["dist_ema10_pct"] = (close - ema10) / ema10 * 100.0
    cols["dist_ema20_pct"] = (close - ema20) / ema20 * 100.0
    cols["dist_ema50_pct"] = (close - ema50) / ema50 * 100.0
    cols["ema10_above_ema20"] = (ema10 - ema20) / ema20 * 100.0
    cols["ema20_slope_5d"] = ema20.pct_change(5) * 100.0

    rets = {lb: close.pct_change(lb) * 100.0 for lb in RETURN_LOOKBACKS}
    cols.update({f"ret_{lb}d": ret for lb, ret in rets.items()})

    tr = true_range(df)
    atr_pct_14 = wilder_average(tr, 14) / close * 100.0
    hl_range = high - low
    cols["atr_pct_14"] = atr_pct_14
    cols["adr_pct_20"] = (hl_range / close * 100.0).rolling(20).mean()
    cols["atr_ratio_5_20"] = wilder_average(tr, 5) / wilder_average(tr, 20).replace(0.0, np.nan)

    roll_close_20 = close.rolling(20)
    sma20 = roll_close_20.mean()
    std20 = roll_close_20.std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    cols["bb_width_20"] = (bb_upper - bb_lower) / sma20.replace(0.0, np.nan) * 100.0
    cols["bb_pos_20"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)

    low20 = low.rolling(20).min()
    high20 = high.rolling(20).max()
    low60 = low.rolling(60).min()
    high60 = high.rolling(60).max()
    cols["range_pos_20"] = (close - low20) / (high20 - low20).replace(0.0, np.nan)
    cols["range_pos_60"] = (close - low60) / (high60 - low60).replace(0.0, np.nan)

    cols["rsi_14"] = _compute_rsi(close, 14)

    hl_span = hl_range.replace(0.0, np.nan)
    cols["candle_body_pct"] = (close - open_p) / hl_span
    cols["close_near_high"] = (close - low) / hl_span

    vol_ma20 = vol.rolling(20).mean().replace(0.0, np.nan)
    cols["vol_ratio_5_20"] = vol.rolling(5).mean() / vol_ma20
    cols["vol_spike_1d"] = vol / vol_ma20

    up_vol = vol.where(close >= close.shift(1), 0.0).rolling(10).sum()
    cols["up_down_vol_10"] = up_vol / vol.rolling(10).sum().replace(0.0, np.nan)

    cols["avg_turnover_inr_20"] = (close * vol).rolling(20).mean()

    if not regime_df.empty:
        reg_aligned = regime_df.reindex(df.index).ffill()
        cols["nifty_ret_5d"] = reg_aligned["nifty_ret_5d"]
        cols["nifty_ret_20d"] = reg_aligned["nifty_ret_20d"]
        cols["nifty_above_ema50"] = reg_aligned["nifty_above_ema50"]
        cols["vix_level"] = reg_aligned["vix_level"].fillna(NEUTRAL_VIX)
        cols["vix_chg_5d"] = reg_aligned["vix_chg_5d"].fillna(0.0)
        cols["rs_5d"] = rets[5] - reg_aligned["nifty_ret_5d"]
        cols["rs_20d"] = rets[20] - reg_aligned["nifty_ret_20d"]
        cols["rs_60d"] = rets[60] - reg_aligned["nifty_ret_60d"]
    else:
        cols["nifty_ret_5d"] = 0.0
        cols["nifty_ret_20d"] = 0.0
        cols["nifty_above_ema50"] = 0.0
        cols["vix_level"] = NEUTRAL_VIX
        cols["vix_chg_5d"] = 0.0
        cols["rs_5d"] = rets[5]
        cols["rs_20d"] = rets[20]
        cols["rs_60d"] = rets[60]

    # Adaptive ATR-scaled Stop-Loss and Target % for this stock
    atr_frac = atr_pct_14 / 100.0
    cols["sl_pct"] = (atr_frac * cfg.sl_atr_mult).clip(lower=cfg.min_sl_pct, upper=cfg.max_sl_pct)
    cols["tp_pct"] = (atr_frac * cfg.tp_atr_mult).clip(lower=cfg.min_tp_pct, upper=cfg.max_tp_pct)

    out = pd.DataFrame(cols, index=df.index)
    out["is_candidate_setup"] = mark_dip_pullback_setup(out, cfg)
    return out


def mark_dip_pullback_setup(df: pd.DataFrame, cfg: TradingConfig) -> pd.Series:
    """
    Identify high-swing Dip/Pullback setups with buyer confirmation:
    1) Pullback in an uptrend (above 50-EMA, cooled RSI 35-54, buyers closed strong)
    2) Sharp oversold dip below 20-EMA with volume surge and strong close
    """
    pullback = (
        (df["dist_ema50_pct"] > 0.0)
        & (df["rsi_14"].between(35.0, 54.0))
        & (df["close_near_high"] > 0.55)
    )
    oversold_bounce = (
        (df["dist_ema20_pct"] < -5.5)
        & (df["vol_spike_1d"] > 1.25)
        & (df["close_near_high"] > 0.55)
    )
    liquid_swing = (
        (df["adr_pct_20"] >= cfg.min_adr_pct)
        & (df["avg_turnover_inr_20"] >= cfg.min_daily_turnover_inr)
    )
    return (liquid_swing & (pullback | oversold_bounce)).fillna(False)


def assess_market_regime(regime_df: pd.DataFrame) -> dict[str, str | float]:
    """Summarize current overall Indian market health in plain English."""
    if regime_df.empty:
        return {
            "status": "Neutral",
            "label": "Market data unavailable (treating as cautious)",
            "nifty_above_ema50": 0.0,
            "vix_level": 15.0,
            "risk_scale": 0.7,
        }

    latest = regime_df.iloc[-1]
    above_ema = float(latest.get("nifty_above_ema50", 0.0) or 0.0)
    ret_20 = float(latest.get("nifty_ret_20d", 0.0) or 0.0)
    vix = float(latest.get("vix_level", 15.0) or 15.0)

    if above_ema > 0.5 and vix < 20.0:
        return {
            "status": "Healthy (Uptrend)",
            "label": "Overall market is healthy — good environment for swing trades.",
            "nifty_above_ema50": round(above_ema, 2),
            "vix_level": round(vix, 2),
            "risk_scale": 1.0,
        }
    if above_ema < -2.0 or vix >= 23.0 or ret_20 < -5.0:
        return {
            "status": "Weak / High Fear",
            "label": "Market is weak or jumpy — better to wait in cash or take only top setups.",
            "nifty_above_ema50": round(above_ema, 2),
            "vix_level": round(vix, 2),
            "risk_scale": 0.4,
        }
    return {
        "status": "Mixed / Sideways",
        "label": "Market is choppy — be selective and keep safety stop-losses tight.",
        "nifty_above_ema50": round(above_ema, 2),
        "vix_level": round(vix, 2),
        "risk_scale": 0.75,
    }
