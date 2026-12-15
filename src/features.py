"""Feature engineering for high-swing NSE stocks and market regime context."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TradingConfig
from src.universe import compute_atr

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


def add_cross_sectional_ranks(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Compute per-day percentile rank across all stocks on that exact trading date."""
    if df.empty:
        return df.copy()
    out = df.copy()
    for col in RANK_SOURCE_COLS:
        out[f"xs_rank_{col}"] = out.groupby(date_col)[col].rank(pct=True)
    return out


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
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
    if df is None or len(df) < 65:
        return pd.DataFrame()

    out = df[["open", "high", "low", "close", "volume"]].copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_p = out["open"]
    vol = out["volume"]

    ema10 = close.ewm(span=10, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    out["dist_ema10_pct"] = (close - ema10) / ema10 * 100.0
    out["dist_ema20_pct"] = (close - ema20) / ema20 * 100.0
    out["dist_ema50_pct"] = (close - ema50) / ema50 * 100.0
    out["ema10_above_ema20"] = (ema10 - ema20) / ema20 * 100.0
    out["ema20_slope_5d"] = ema20.pct_change(5) * 100.0

    for lb in (1, 3, 5, 10, 20, 60):
        out[f"ret_{lb}d"] = close.pct_change(lb) * 100.0

    atr14 = compute_atr(out, period=14)
    atr5 = compute_atr(out, period=5)
    atr20 = compute_atr(out, period=20)
    out["atr_pct_14"] = atr14 / close * 100.0
    out["adr_pct_20"] = ((high - low) / close * 100.0).rolling(20).mean()
    out["atr_ratio_5_20"] = atr5 / atr20.replace(0.0, np.nan)

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    out["bb_width_20"] = (bb_upper - bb_lower) / sma20.replace(0.0, np.nan) * 100.0
    out["bb_pos_20"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)

    low20 = low.rolling(20).min()
    high20 = high.rolling(20).max()
    low60 = low.rolling(60).min()
    high60 = high.rolling(60).max()
    out["range_pos_20"] = (close - low20) / (high20 - low20).replace(0.0, np.nan)
    out["range_pos_60"] = (close - low60) / (high60 - low60).replace(0.0, np.nan)

    out["rsi_14"] = _compute_rsi(close, 14)

    hl_span = (high - low).replace(0.0, np.nan)
    out["candle_body_pct"] = (close - open_p) / hl_span
    out["close_near_high"] = (close - low) / hl_span

    vol_ma5 = vol.rolling(5).mean()
    vol_ma20 = vol.rolling(20).mean()
    out["vol_ratio_5_20"] = vol_ma5 / vol_ma20.replace(0.0, np.nan)
    out["vol_spike_1d"] = vol / vol_ma20.replace(0.0, np.nan)

    up_vol = vol.where(close >= close.shift(1), 0.0).rolling(10).sum()
    tot_vol10 = vol.rolling(10).sum().replace(0.0, np.nan)
    out["up_down_vol_10"] = up_vol / tot_vol10

    out["avg_turnover_inr_20"] = (close * vol).rolling(20).mean()

    if not regime_df.empty:
        reg_aligned = regime_df.reindex(out.index).ffill()
        out["nifty_ret_5d"] = reg_aligned["nifty_ret_5d"]
        out["nifty_ret_20d"] = reg_aligned["nifty_ret_20d"]
        out["nifty_above_ema50"] = reg_aligned["nifty_above_ema50"]
        out["vix_level"] = reg_aligned["vix_level"].fillna(15.0)
        out["vix_chg_5d"] = reg_aligned["vix_chg_5d"].fillna(0.0)
        out["rs_5d"] = out["ret_5d"] - out["nifty_ret_5d"]
        out["rs_20d"] = out["ret_20d"] - out["nifty_ret_20d"]
        out["rs_60d"] = out["ret_60d"] - reg_aligned["nifty_ret_60d"]
    else:
        out["nifty_ret_5d"] = 0.0
        out["nifty_ret_20d"] = 0.0
        out["nifty_above_ema50"] = 0.0
        out["vix_level"] = 15.0
        out["vix_chg_5d"] = 0.0
        out["rs_5d"] = out["ret_5d"]
        out["rs_20d"] = out["ret_20d"]
        out["rs_60d"] = out["ret_60d"]

    # Adaptive ATR-scaled Stop-Loss and Target % for this stock
    atr_frac = out["atr_pct_14"] / 100.0
    out["sl_pct"] = (atr_frac * cfg.sl_atr_mult).clip(lower=cfg.min_sl_pct, upper=cfg.max_sl_pct)
    out["tp_pct"] = (atr_frac * cfg.tp_atr_mult).clip(lower=cfg.min_tp_pct, upper=cfg.max_tp_pct)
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
