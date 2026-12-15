"""Walk-forward ML model for win probability, expected return, and holding duration."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline

from config import MODEL_PATH, STORAGE_DIR, TradingConfig
from src.features import (
    ALL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    add_cross_sectional_ranks,
    build_market_regime_df,
    compute_stock_features,
)
from src.labeling import label_triple_barrier


@dataclass
class TrainedSwingModel:
    """Container for trained swing prediction models and metadata."""

    clf_win: HistGradientBoostingClassifier
    reg_ret_p25: HistGradientBoostingRegressor
    reg_ret_p50: HistGradientBoostingRegressor
    reg_ret_p75: HistGradientBoostingRegressor
    reg_hold_days: HistGradientBoostingRegressor
    feature_columns: list[str]
    trained_until_date: str
    train_rows: int
    clip_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    clf_extra: Pipeline | None = None


def _make_clf() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=4,
        max_iter=160,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=2.5,
        random_state=42,
    )


def _make_quantile_reg(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_depth=4,
        max_iter=160,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=2.5,
        random_state=42,
    )


def _make_mse_reg() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_depth=4,
        max_iter=120,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=2.5,
        random_state=42,
    )


def build_panel_dataset(
    ohlcv_map: dict[str, pd.DataFrame],
    tickers: list[str],
    cfg: TradingConfig,
    include_labels: bool = True,
) -> pd.DataFrame:
    """Build combined multi-stock feature (and optionally labeled) panel DataFrame."""
    regime_df = build_market_regime_df(ohlcv_map, cfg)
    frames: list[pd.DataFrame] = []

    for ticker in tickers:
        if ticker.startswith("^"):
            continue
        df = ohlcv_map.get(ticker)
        if df is None or len(df) < 65:
            continue
        feat = compute_stock_features(df, regime_df, cfg)
        if feat.empty:
            continue
        if include_labels:
            feat = label_triple_barrier(feat, cfg)
            if feat.empty:
                continue

        feat = feat.copy()
        feat["ticker"] = ticker
        feat["date"] = feat.index
        # Filter training rows to days where the stock actually met swing/liquidity sanity
        # (prevents sleepy days from diluting high-swing patterns)
        frames.append(feat)

    if not frames:
        return pd.DataFrame()

    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    panel = add_cross_sectional_ranks(panel, date_col="date")
    return panel


def fit_model_on_df(train_df: pd.DataFrame, cfg: TradingConfig) -> TrainedSwingModel:
    """Fit win classifier, expected return regressors, and holding-days regressor."""
    clean = train_df.dropna(subset=["label_win", "barrier_gross_ret_pct", "barrier_hold_days"]).copy()
    # Train specifically on candidate Dip/Pullback setups when enough history exists
    # so the model specializes in separating real bounces from falling knives.
    if "is_candidate_setup" in clean.columns:
        setup_only = clean[clean["is_candidate_setup"] == True]
        if len(setup_only) >= 300:
            clean = setup_only
    if len(clean) >= 500:
        swing_mask = (
            (clean["adr_pct_20"] >= max(1.5, cfg.min_adr_pct * 0.7))
            & (clean["avg_turnover_inr_20"] >= cfg.min_daily_turnover_inr * 0.5)
        )
        filtered = clean[swing_mask]
        if len(filtered) >= 300:
            clean = filtered

    use_cols = list(ALL_FEATURE_COLUMNS) if all(c in clean.columns for c in ALL_FEATURE_COLUMNS) else list(FEATURE_COLUMNS)
    X = clean[use_cols].copy()

    # Kaggle Winsorization: clip extreme 1st/99th percentile feature spikes on train fold only
    clip_bounds: dict[str, tuple[float, float]] = {}
    for col in FEATURE_COLUMNS:
        if col in X.columns and X[col].notna().any():
            lo, hi = X[col].quantile([0.01, 0.99])
            if pd.notna(lo) and pd.notna(hi):
                clip_bounds[col] = (float(lo), float(hi))
                X[col] = X[col].clip(float(lo), float(hi))

    y_win = clean["label_win"].astype(int)
    y_ret = clean["barrier_gross_ret_pct"].astype(float)
    r_lo, r_hi = y_ret.quantile([0.01, 0.99])
    y_ret_clipped = y_ret.clip(float(r_lo), float(r_hi)) if pd.notna(r_lo) and pd.notna(r_hi) else y_ret
    y_days = clean["barrier_hold_days"].astype(float)

    clf = _make_clf().fit(X, y_win)
    clf_extra = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=25,
            random_state=42,
            n_jobs=-1,
        ),
    ).fit(X, y_win)
    reg_p25 = _make_quantile_reg(0.25).fit(X, y_ret_clipped)
    reg_p50 = _make_mse_reg().fit(X, y_ret_clipped)
    reg_p75 = _make_quantile_reg(0.75).fit(X, y_ret_clipped)
    reg_days = _make_mse_reg().fit(X, y_days)

    max_dt = clean["date"].max().strftime("%Y-%m-%d")
    return TrainedSwingModel(
        clf_win=clf,
        reg_ret_p25=reg_p25,
        reg_ret_p50=reg_p50,
        reg_ret_p75=reg_p75,
        reg_hold_days=reg_days,
        feature_columns=use_cols,
        trained_until_date=max_dt,
        train_rows=len(clean),
        clip_bounds=clip_bounds,
        clf_extra=clf_extra,
    )


def predict_with_model(model: TrainedSwingModel, df: pd.DataFrame) -> pd.DataFrame:
    """Add model prediction columns to a feature DataFrame."""
    if df.empty:
        return df.copy()
    X = df[model.feature_columns].copy()
    bounds = getattr(model, "clip_bounds", {}) or {}
    for col, (lo, hi) in bounds.items():
        if col in X.columns:
            X[col] = X[col].clip(lo, hi)
    out = df.copy()
    probs = model.clf_win.predict_proba(X)
    win_idx = list(model.clf_win.classes_).index(1) if 1 in model.clf_win.classes_ else -1
    p_hgb = probs[:, win_idx] if win_idx >= 0 else np.full(len(X), 0.5)
    clf_extra = getattr(model, "clf_extra", None)
    if clf_extra is not None:
        probs_et = clf_extra.predict_proba(X)
        et_classes = list(clf_extra.classes_)
        et_idx = et_classes.index(1) if 1 in et_classes else -1
        p_et = probs_et[:, et_idx] if et_idx >= 0 else p_hgb
        out["pred_win_prob"] = 0.65 * p_hgb + 0.35 * p_et
    else:
        out["pred_win_prob"] = p_hgb
    p25 = model.reg_ret_p25.predict(X)
    p50 = model.reg_ret_p50.predict(X)
    p75 = model.reg_ret_p75.predict(X)
    # Enforce monotonic quantiles
    out["pred_ret_low_pct"] = np.minimum(p25, p50)
    out["pred_ret_mid_pct"] = p50
    out["pred_ret_high_pct"] = np.maximum(p75, p50)
    out["pred_hold_days"] = np.clip(np.round(model.reg_hold_days.predict(X)), 4, 25).astype(int)
    return out


def generate_walk_forward_predictions(
    panel_df: pd.DataFrame,
    cfg: TradingConfig,
    n_splits: int = 4,
    min_train_fraction: float = 0.45,
) -> pd.DataFrame:
    """
    Generate strictly out-of-sample predictions across chronological folds.

    Leaves an embargo gap of `max_hold_days` trading days between train and test
    so labels from the training window never overlap the test window.
    """
    labeled = panel_df.dropna(subset=["label_win", "barrier_gross_ret_pct"]).copy()
    unique_dates = np.sort(labeled["date"].unique())
    if len(unique_dates) < 120:
        return pd.DataFrame()

    start_idx = int(len(unique_dates) * min_train_fraction)
    test_span = max(20, (len(unique_dates) - start_idx) // n_splits)
    embargo = cfg.max_hold_days + 1

    oos_parts: list[pd.DataFrame] = []
    cur = start_idx
    while cur < len(unique_dates):
        train_end_idx = max(0, cur - embargo)
        if train_end_idx < 40:
            cur += test_span
            continue

        train_cutoff = unique_dates[train_end_idx]
        test_start = unique_dates[cur]
        test_end = unique_dates[min(len(unique_dates) - 1, cur + test_span - 1)]

        train_slice = labeled[labeled["date"] <= train_cutoff]
        test_slice = labeled[(labeled["date"] >= test_start) & (labeled["date"] <= test_end)]

        if len(train_slice) >= 400 and not test_slice.empty:
            fold_model = fit_model_on_df(train_slice, cfg)
            scored = predict_with_model(fold_model, test_slice)
            oos_parts.append(scored)

        cur += test_span

    if not oos_parts:
        return pd.DataFrame()
    return pd.concat(oos_parts, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


def explain_setup_plain_english(row: pd.Series) -> list[str]:
    """Generate jargon-free reasons explaining why the AI picked this stock."""
    reasons: list[str] = []

    vol_spike = float(row.get("vol_spike_1d", 1.0) or 1.0)
    vol_ratio = float(row.get("vol_ratio_5_20", 1.0) or 1.0)
    rs20 = float(row.get("rs_20d", 0.0) or 0.0)
    atr_ratio = float(row.get("atr_ratio_5_20", 1.0) or 1.0)
    rsi = float(row.get("rsi_14", 50.0) or 50.0)
    dist_ema20 = float(row.get("dist_ema20_pct", 0.0) or 0.0)
    nifty_ema = float(row.get("nifty_above_ema50", 0.0) or 0.0)
    adr = float(row.get("adr_pct_20", 0.0) or 0.0)

    if vol_spike >= 1.5:
        reasons.append(f"Heavy buying interest today ({vol_spike:.1f}x more shares traded than normal).")
    elif vol_ratio >= 1.2:
        reasons.append("More buyers have been stepping in over the last 5 days.")

    if rs20 >= 4.0:
        reasons.append(f"Moving much stronger than the overall market (+{rs20:.1f}% ahead of Nifty over 20 days).")
    elif rs20 <= -5.0 and rsi < 42:
        reasons.append("Stock dropped recently and is near a possible bounce zone.")

    if atr_ratio <= 0.85:
        reasons.append("Price has been unusually calm for a few days — often happens right before a big swing.")

    if 0.0 <= dist_ema20 <= 5.0:
        reasons.append("Price is sitting in a healthy upward trend without being overly stretched.")
    elif dist_ema20 > 12.0:
        reasons.append("Price jumped fast already — keep your safety exit strict in case of a pullback.")

    if 45.0 <= rsi <= 68.0:
        reasons.append("Momentum is positive with room left to climb.")
    elif rsi > 75.0:
        reasons.append("Already very hot right now — high chance of quick ups and downs.")

    if nifty_ema > 0:
        reasons.append("Overall Indian market trend is supportive.")
    else:
        reasons.append("Overall market is a bit shaky, so stick closely to the safety stop-loss.")

    if adr >= 3.5:
        reasons.append(f"Fast mover: normally swings ~{adr:.1f}% per day.")

    return reasons[:4]


def save_model(model: TrainedSwingModel, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: Path = MODEL_PATH) -> TrainedSwingModel | None:
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)
