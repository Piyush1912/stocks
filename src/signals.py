"""Daily swing signal scanner producing Buy recommendations with Groww fee math."""

from __future__ import annotations

import pandas as pd

from config import TradingConfig
from src.costs import calculate_round_trip_costs, estimate_net_return_pct
from src.features import (
    add_cross_sectional_ranks,
    assess_market_regime,
    build_market_regime_df,
    compute_stock_features,
)
from src.model import TrainedSwingModel, explain_setup_plain_english, predict_with_model


def build_2step_plan(total_qty: int, price: float) -> dict[str, int | float] | None:
    """
    2-Step "Half-In + Winner Top-Up" plan:
    - Step 1 (~50%): Enter half-size around current price
    - Step 2 (~50%): Top up only if stock bounces +1.5% upward
    """
    if total_qty < 2 or price <= 0:
        return None
    q1 = max(1, total_qty // 2)
    q2 = total_qty - q1
    if q2 <= 0:
        return None
    bounce_px = round(price * 1.015, 2)
    return {
        "step1_qty": int(q1),
        "step1_price": round(price, 2),
        "step1_inr": round(q1 * price, 0),
        "step2_qty": int(q2),
        "step2_price": bounce_px,
        "step2_inr": round(q2 * bounce_px, 0),
    }


def build_split_buy_plan(total_qty: int, price: float, stop_loss: float) -> dict[str, int | float] | None:
    """
    Split a position into 3 planned tranches for ₹0-brokerage dip buying:
    - Step 1 (~40%): Enter now around current price
    - Step 2 (~35%): Add on a deeper dip (45% of the way toward Stop-Loss)
    - Step 3 (~25%): Add on bounce confirmation (+1.5% above current price)
    """
    if total_qty < 3 or price <= 0 or stop_loss >= price:
        return None

    q1 = max(1, round(total_qty * 0.40))
    q2 = max(1, round(total_qty * 0.35))
    q3 = total_qty - q1 - q2
    if q3 <= 0:
        q2 = max(1, q2 - 1)
        q3 = total_qty - q1 - q2
    if q3 <= 0:
        return None

    dip_price = round(price - 0.45 * (price - stop_loss), 2)
    bounce_price = round(price * 1.015, 2)
    return {
        "step1_qty": int(q1),
        "step1_price": round(price, 2),
        "step1_inr": round(q1 * price, 0),
        "step2_qty": int(q2),
        "step2_price": dip_price,
        "step2_inr": round(q2 * dip_price, 0),
        "step3_qty": int(q3),
        "step3_price": bounce_price,
        "step3_inr": round(q3 * bounce_price, 0),
    }


def scan_today_signals(
    ohlcv_map: dict[str, pd.DataFrame],
    universe_df: pd.DataFrame,
    model: TrainedSwingModel,
    cfg: TradingConfig,
    top_n: int = 8,
) -> tuple[pd.DataFrame, dict[str, str | float]]:
    """Score latest trading day across qualified high-swing stocks and rank top BUY picks."""
    regime_df = build_market_regime_df(ohlcv_map, cfg)
    regime_info = assess_market_regime(regime_df)

    if universe_df.empty:
        return pd.DataFrame(), regime_info

    meta_map = universe_df.set_index("ticker").to_dict(orient="index")
    universe_set = set(universe_df["ticker"].tolist())
    latest_rows: list[pd.DataFrame] = []

    # Score across all non-index cached stocks first so daily cross-sectional ranks match training
    all_scan_tickers = list(
        dict.fromkeys(
            universe_df["ticker"].tolist()
            + [t for t in ohlcv_map.keys() if not t.startswith("^")]
        )
    )
    for ticker in all_scan_tickers:
        df = ohlcv_map.get(ticker)
        if df is None or len(df) < 65:
            continue
        feat = compute_stock_features(df, regime_df, cfg)
        if feat.empty:
            continue
        last_row = feat.iloc[[-1]].copy()
        last_row["ticker"] = ticker
        last_row["signal_date"] = feat.index[-1].strftime("%Y-%m-%d")
        latest_rows.append(last_row)

    if not latest_rows:
        return pd.DataFrame(), regime_info

    latest_df = pd.concat(latest_rows, ignore_index=True)
    latest_df = add_cross_sectional_ranks(latest_df, date_col="signal_date")
    latest_df = latest_df[latest_df["ticker"].isin(universe_set)].reset_index(drop=True)
    if latest_df.empty:
        return pd.DataFrame(), regime_info
    scored = predict_with_model(model, latest_df)

    slot_budget = (
        max(2500.0, cfg.capital_inr * 0.25)
        if cfg.variable_max_positions
        else cfg.capital_inr / max(1, cfg.max_open_positions)
    )
    min_order_floor = (
        1200.0 if (cfg.split_entry_mode or cfg.variable_max_positions) else cfg.min_position_inr * 0.7
    )
    picks: list[dict] = []

    for _, row in scored.iterrows():
        tkr = str(row["ticker"])
        price = float(row["close"])
        sl_pct = float(row["sl_pct"])
        tp_pct = float(row["tp_pct"])
        win_prob = float(row["pred_win_prob"])

        # Risk-adjusted position budget (bounded by slot_budget and min_position_inr)
        risk_cap = (cfg.capital_inr * cfg.max_risk_per_trade_pct) / max(0.02, sl_pct)
        min_b = 2500.0 if cfg.variable_max_positions else cfg.min_position_inr
        budget = min(slot_budget, max(min_b, risk_cap))
        budget = min(cfg.capital_inr, budget)

        if price > budget or price < cfg.min_stock_price:
            continue

        qty = int(budget // price)
        if qty <= 0:
            continue
        invest_inr = round(qty * price, 2)
        if invest_inr < min_order_floor:
            continue

        # Blend ML expected return with barrier math (win_prob * TP - (1 - win_prob) * SL)
        barrier_ev_pct = (win_prob * tp_pct - (1.0 - win_prob) * sl_pct) * 100.0
        blended_gross_mid = 0.5 * float(row["pred_ret_mid_pct"]) + 0.5 * barrier_ev_pct

        # Compute exact net returns after broker charges for low / mid / high projections
        net_low_pct, _, _ = estimate_net_return_pct(price, float(row["pred_ret_low_pct"]), invest_inr, cfg.fees)
        net_mid_pct, net_mid_inr, _ = estimate_net_return_pct(
            price, blended_gross_mid, invest_inr, cfg.fees
        )
        net_high_pct, net_high_inr, _ = estimate_net_return_pct(
            price, float(row["pred_ret_high_pct"]), invest_inr, cfg.fees
        )
        # Also calculate exact fees if Target Price is hit
        target_price = round(price * (1.0 + tp_pct), 2)
        stop_loss_price = round(price * (1.0 - sl_pct), 2)
        target_costs = calculate_round_trip_costs(price, target_price, qty, cfg.fees)

        # Quality filter for BUY signal: must be a Dip/Pullback setup + pass win chance & fee hurdle
        min_prob = cfg.min_win_probability
        if float(regime_info["risk_scale"]) < 0.6:
            min_prob = max(min_prob, 0.60)

        is_setup = bool(row.get("is_candidate_setup", True))
        rs_20d = float(row.get("rs_20d", 0.0) or 0.0)
        up_vol_10 = float(row.get("up_down_vol_10", 0.5) if row.get("up_down_vol_10") is not None else 0.5)
        not_knife = (rs_20d >= -15.0) and (up_vol_10 >= 0.22)
        is_buy = (
            is_setup
            and not_knife
            and (win_prob >= min_prob)
            and (net_mid_pct >= cfg.min_net_expected_return_pct)
        )
        signal_label = "BUY" if is_buy else "WATCH"

        meta = meta_map.get(tkr, {})
        reasons = explain_setup_plain_english(row)
        split_plan = build_split_buy_plan(qty, price, stop_loss_price)
        two_step_plan = build_2step_plan(qty, price)

        picks.append(
            {
                "ticker": tkr,
                "company_name": meta.get("company_name", tkr.replace(".NS", "")),
                "industry": meta.get("industry", "Unknown"),
                "is_watchlist": bool(meta.get("is_watchlist", False)),
                "is_setup": is_setup,
                "signal": signal_label,
                "signal_date": row["signal_date"],
                "last_close": round(price, 2),
                "entry_zone_low": round(price * 0.992, 2),
                "entry_zone_high": round(price * 1.008, 2),
                "stop_loss": stop_loss_price,
                "stop_loss_pct": round(-sl_pct * 100.0, 1),
                "target_price": target_price,
                "target_pct": round(tp_pct * 100.0, 1),
                "suggested_qty": qty,
                "invest_inr": invest_inr,
                "win_prob_pct": round(win_prob * 100.0, 1),
                "gross_expected_pct": round(blended_gross_mid, 2),
                "net_expected_low_pct": net_low_pct,
                "net_expected_mid_pct": net_mid_pct,
                "net_expected_high_pct": net_high_pct,
                "net_expected_mid_inr": net_mid_inr,
                "net_expected_high_inr": net_high_inr,
                "target_net_inr": target_costs.net_pnl,
                "est_groww_fees_inr": target_costs.total_charges,
                "breakeven_pct": target_costs.breakeven_pct,
                "expected_hold_days": int(row["pred_hold_days"]),
                "adr_pct_20": meta.get("adr_pct_20", round(float(row["adr_pct_20"]), 2)),
                "reasons": reasons,
                "split_plan": split_plan,
                "two_step_plan": two_step_plan,
                "score": round(win_prob * max(0.0, net_mid_pct), 3),
            }
        )

    if not picks:
        return pd.DataFrame(), regime_info

    out = pd.DataFrame(picks).sort_values(
        by=["signal", "is_setup", "score", "win_prob_pct"],
        ascending=[True, False, False, False],  # 'BUY' < 'WATCH' alphabetically
    )
    return out.head(top_n).reset_index(drop=True), regime_info
