"""Local browser dashboard for the Groww Swing AI Advisor."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import DEFAULT_CUSTOM_WATCHLIST, MODEL_PATH, TradingConfig, get_broker_fee_config
from src.backtest import BacktestResult, run_portfolio_backtest
from src.costs import calculate_round_trip_costs
from src.data_loader import (
    get_last_sync_date,
    get_target_tickers,
    load_cached_ohlcv,
    sync_market_data,
)
from src.fundamentals import CompanyHealthReport, get_company_health_report
from src.model import (
    build_panel_dataset,
    fit_model_on_df,
    generate_walk_forward_predictions,
    load_model,
    save_model,
)
from src.momentum_rotation import run_momentum_rotation_backtest, scan_momentum_picks
from src.news_analyzer import StockNewsReport, fetch_stock_news_report
from src.notifier import format_signals_message, send_telegram_alert
from src.paper_trader import (
    close_paper_trade,
    delete_paper_trade,
    list_paper_trades,
    open_paper_trade,
)
from src.signals import scan_today_signals
from src.universe import filter_high_swing_universe

st.set_page_config(
    page_title="AI Swing Trading Advisor",
    page_icon="📈",
    layout="wide",
)


def _plot_stock_setup(df: pd.DataFrame, ticker: str, entry: float, sl: float, tp: float) -> go.Figure:
    recent = df.tail(65)
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=recent.index,
                open=recent["open"],
                high=recent["high"],
                low=recent["low"],
                close=recent["close"],
                name=ticker.replace(".NS", ""),
            )
        ]
    )
    fig.add_hline(y=entry, line_dash="dot", line_color="#60a5fa", annotation_text=f"Buy ~₹{entry:.2f}")
    fig.add_hline(y=tp, line_dash="dash", line_color="#22c55e", annotation_text=f"Target ₹{tp:.2f}")
    fig.add_hline(y=sl, line_dash="dash", line_color="#ef4444", annotation_text=f"Safety Exit ₹{sl:.2f}")
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
    )
    return fig


def _plot_equity_curve(eq_df: pd.DataFrame, broker_name: str = "Dhan") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eq_df["date"],
            y=eq_df["portfolio_value"],
            mode="lines",
            name=f"AI Swing Strategy (After {broker_name} Fees)",
            line=dict(color="#22c55e", width=2.5),
        )
    )
    if "benchmark_value" in eq_df.columns:
        fig.add_trace(
            go.Scatter(
                x=eq_df["date"],
                y=eq_df["benchmark_value"],
                mode="lines",
                name="Nifty 50 (Buy & Hold)",
                line=dict(color="#94a3b8", width=1.8, dash="dot"),
            )
        )
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Portfolio Value (₹)",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def main() -> None:
    st.title("AI Swing Trading Advisor (Adaptive 5–25 Day Fast-Mover Picks)")
    st.caption(
        "Built for small & medium capital • Dip/Pullback Setup AI + Live Stock News Scanner • "
        "Calculates real profit AFTER broker fees & taxes"
    )

    with st.sidebar:
        st.header("Your Settings")
        strategy_mode = st.radio(
            "Strategy Mode",
            [
                "Momentum Rotation (Leader Ride)",
                "AI Dip / Pullback (5–25d)",
            ],
            index=0,
            help=(
                "Momentum Rotation holds the top 3 fast-moving Nifty 500 leaders near 52-week highs with a 35% market-breadth crash shield and 12% Stop-Loss. "
                "AI Dip / Pullback uses the 2-Model Kaggle Blend to buy oversold/resting pullbacks."
            ),
        )
        is_momentum = "Momentum Rotation" in strategy_mode
        broker_name = st.selectbox(
            "Broker (Fees Calculator)",
            ["Dhan", "FYERS", "Zerodha", "Groww"],
            index=0,
            help="Dhan & FYERS have ₹0 delivery brokerage + ₹0 yearly AMC + ₹12.50 sell DP fee. Zerodha has ₹0 brokerage (₹300/yr AMC after yr 1). Groww charges ₹5–₹20 brokerage + ₹20 DP fee.",
        )
        capital = st.number_input(
            "Starting Money (₹)",
            min_value=5000,
            max_value=500000,
            value=15000,
            step=1000,
            help="With ₹10k–₹20k, holding 2 bigger trades (~₹7,500 each) cuts fee drag.",
        )
        profit_mode = st.radio(
            "Profit Mode (What to do with profits?)",
            [
                "Reinvest Profits (Compound: ₹20k → ₹21k)",
                "Keep Capital Fixed (Set profits aside)",
            ],
            index=0,
            help="Reinvest adds earned profits into your next trades so your capital compounds. Keep Fixed always trades using your starting amount and keeps profits safe on the side.",
        )
        reinvest_profits = "Reinvest" in profit_mode
        variable_max_positions = st.toggle(
            "Variable Max Stocks Mode (Auto)",
            value=False,
            disabled=is_momentum,
            help=(
                "Ignores the fixed stock limit and buys as many strong setups as your cash allows "
                "(AI Dip/Pullback mode only)."
            ),
        )
        max_positions = st.slider(
            "Max Stocks Held at Once",
            min_value=1,
            max_value=5,
            value=3 if is_momentum else 2,
            disabled=(variable_max_positions and not is_momentum),
            key=f"max_pos_{is_momentum}",
            help="3 stocks is ideal for Momentum Rotation; 2 or 3 stocks works best for ₹10k–₹20k Dip/Pullback.",
        )
        never_loss_mode = st.toggle(
            "Never Loss Mode",
            value=False,
            help=(
                "Never sells at a loss: ignores Stop-Loss and time limits while in loss. "
                "If Stop-Loss is breached once while ON, sells immediately as soon as net profit recovers to ≥ ₹0 "
                "(warning: losing stocks can lock up your cash for a long time!)."
            ),
        )
        split_entry_mode = st.toggle(
            "2-Step Split Entry (Half-In + Winner Top-Up)",
            value=False,
            disabled=is_momentum,
            help=(
                "Buys ~50% first so cash isn't trapped in one dud stock, and adds the 2nd ~50% "
                "only if the stock bounces +1.5% upward (AI Dip/Pullback mode only)."
            ),
        )
        min_adr = st.slider(
            "Minimum Daily Swing (%)",
            min_value=1.0,
            max_value=5.0,
            value=2.5 if is_momentum else 2.2,
            step=0.2,
            key=f"min_adr_{is_momentum}",
            help="Higher = skips slow stocks and focuses on fast movers like Ola Electric.",
        )
        auto_fetch_news = st.checkbox(
            "Auto-Check Live News for Top Picks",
            value=True,
            help="Scrapes recent Indian stock headlines (Google News / Yahoo) to flag catalysts or red flags.",
        )
        auto_check_fundamentals = st.checkbox(
            "Check Company Health (Fundamentals)",
            value=True,
            help="Checks profit margin, sales growth, ROE, and debt (cached 7 days) to flag financially weak stocks.",
        )
        scan_scope = st.radio(
            "Stock Scan Size",
            ["Fast Scan (Watchlist + Top 120)", "Full Scan (Watchlist + Nifty 500)"],
            index=1 if is_momentum else 0,
            key=f"scope_{is_momentum}",
            help="Momentum Rotation works best on Full Scan (Nifty 500). Fast Scan is quicker for Dip/Pullback.",
        )
        watchlist_text = st.text_area(
            "Your Custom Fast-Mover Watchlist",
            value=", ".join(s.replace(".NS", "") for s in DEFAULT_CUSTOM_WATCHLIST),
            height=95,
            help="Comma-separated NSE stock names (e.g. OLAELEC, SUZLON, PAYTM).",
        )

        custom_tickers = [
            f"{s.strip().upper()}.NS" if not s.strip().upper().endswith(".NS") else s.strip().upper()
            for s in watchlist_text.split(",")
            if s.strip()
        ]
        min_pos = min(4500.0, round(capital * 0.45, 0))
        cfg = TradingConfig(
            capital_inr=float(capital),
            max_open_positions=int(max_positions),
            min_position_inr=min_pos,
            min_adr_pct=float(min_adr),
            min_atr_pct=max(1.5, float(min_adr) - 0.2),
            custom_watchlist=custom_tickers,
            fees=get_broker_fee_config(broker_name),
            reinvest_profits=reinvest_profits,
            never_loss_mode=never_loss_mode,
            split_entry_mode=split_entry_mode,
            variable_max_positions=variable_max_positions,
        )

        _, closed_paper = list_paper_trades(fee_cfg=cfg.fees)
        realized_paper_pnl = float(closed_paper["net_pnl"].sum()) if not closed_paper.empty else 0.0
        effective_capital = (
            max(min_pos, round(float(capital) + realized_paper_pnl, 2))
            if reinvest_profits
            else float(capital)
        )
        scan_cfg = replace(
            cfg,
            capital_inr=effective_capital,
            min_position_inr=min(4500.0, round(effective_capital * 0.45, 0)),
        )
        if reinvest_profits and realized_paper_pnl != 0.0:
            st.caption(
                f"**Active Trading Capital:** ₹{effective_capital:,.0f} "
                f"(₹{capital:,.0f} start {realized_paper_pnl:+,.0f} practice profit)"
            )

        st.divider()
        last_sync = get_last_sync_date()
        st.write(f"**Last Data Update:** {last_sync or 'Not synced yet'}")
        model_exists = MODEL_PATH.exists()
        st.write(f"**AI Model Status:** {'Ready' if model_exists else 'Needs first training'}")

        run_full_pipeline = st.button("1. Download Prices & Train AI", type="primary", use_container_width=True)
        run_scan_only = st.button("2. Scan Today's Picks (Fast)", use_container_width=True)

    max_nifty = 120 if "Fast Scan" in scan_scope else None
    tickers, meta_df = get_target_tickers(cfg, custom_tickers=custom_tickers, max_nifty_symbols=max_nifty)
    cfg_key = (
        strategy_mode,
        broker_name,
        float(capital),
        float(effective_capital),
        reinvest_profits,
        never_loss_mode,
        split_entry_mode,
        variable_max_positions,
        int(max_positions),
        float(min_adr),
        tuple(custom_tickers),
        scan_scope,
    )

    # Pipeline execution
    if run_full_pipeline:
        progress_bar = st.progress(0.0, text="Starting market data download...")

        def _cb(pct: float, msg: str) -> None:
            progress_bar.progress(min(1.0, max(0.0, pct)), text=msg)

        sync_stats = sync_market_data(tickers, cfg, force_refresh=False, progress_cb=_cb)
        progress_bar.progress(0.75, text="Loading cached charts & building strategy...")
        ohlcv_map = load_cached_ohlcv()

        if is_momentum:
            with st.spinner("Running Breadth-Protected Momentum Rotation backtest & live scan..."):
                bt_result = run_momentum_rotation_backtest(ohlcv_map, tickers, cfg)
                universe_df = filter_high_swing_universe(ohlcv_map, meta_df, scan_cfg)
                signals_df, regime_info = scan_momentum_picks(ohlcv_map, meta_df, tickers, scan_cfg)
                st.session_state["ohlcv_map"] = ohlcv_map
                st.session_state["universe_df"] = universe_df
                st.session_state["signals_df"] = signals_df
                st.session_state["regime_info"] = regime_info
                st.session_state["bt_result"] = bt_result
                st.session_state["cfg_key"] = cfg_key
            progress_bar.empty()
            st.success(
                f"Done! Downloaded {sync_stats['fetched']} new/updated stocks "
                f"(reused {sync_stats['skipped_cached']} cached). Momentum Rotation ready!"
            )
        else:
            with st.spinner("Training Walk-Forward AI & running past test (backtest)..."):
                panel_df = build_panel_dataset(ohlcv_map, tickers, cfg, include_labels=True)
                if panel_df.empty:
                    st.error("Not enough price history downloaded yet. Check your internet connection and retry.")
                    return

                oos_df = generate_walk_forward_predictions(panel_df, cfg, n_splits=4)
                bt_result = run_portfolio_backtest(oos_df, ohlcv_map, cfg) if not oos_df.empty else None

                prod_model = fit_model_on_df(panel_df, cfg)
                save_model(prod_model)

                universe_df = filter_high_swing_universe(ohlcv_map, meta_df, scan_cfg)
                signals_df, regime_info = scan_today_signals(ohlcv_map, universe_df, prod_model, scan_cfg)

                st.session_state["ohlcv_map"] = ohlcv_map
                st.session_state["universe_df"] = universe_df
                st.session_state["signals_df"] = signals_df
                st.session_state["regime_info"] = regime_info
                st.session_state["oos_df"] = oos_df
                st.session_state["bt_result"] = bt_result
                st.session_state["prod_model"] = prod_model
                st.session_state["cfg_key"] = cfg_key

            progress_bar.empty()
            st.success(
                f"Done! Downloaded {sync_stats['fetched']} new/updated stocks "
                f"(reused {sync_stats['skipped_cached']} cached). Trained on {prod_model.train_rows:,} historical setups."
            )

    elif run_scan_only:
        ohlcv_map = load_cached_ohlcv()
        if not ohlcv_map:
            st.warning("Please click **1. Download Prices & Train AI** first to set up local data.")
        elif is_momentum:
            with st.spinner("Scanning Momentum Rotation leaders..."):
                universe_df = filter_high_swing_universe(ohlcv_map, meta_df, scan_cfg)
                signals_df, regime_info = scan_momentum_picks(ohlcv_map, meta_df, tickers, scan_cfg)
                bt_result = run_momentum_rotation_backtest(ohlcv_map, tickers, cfg)
                st.session_state["ohlcv_map"] = ohlcv_map
                st.session_state["universe_df"] = universe_df
                st.session_state["signals_df"] = signals_df
                st.session_state["regime_info"] = regime_info
                st.session_state["bt_result"] = bt_result
                st.session_state["cfg_key"] = cfg_key
        else:
            prod_model = load_model()
            if prod_model is None:
                st.warning("Please click **1. Download Prices & Train AI** first to train the AI Dip model.")
            else:
                with st.spinner("Scanning fast-moving stocks..."):
                    universe_df = filter_high_swing_universe(ohlcv_map, meta_df, scan_cfg)
                    signals_df, regime_info = scan_today_signals(ohlcv_map, universe_df, prod_model, scan_cfg)
                    st.session_state["ohlcv_map"] = ohlcv_map
                    st.session_state["universe_df"] = universe_df
                    st.session_state["signals_df"] = signals_df
                    st.session_state["regime_info"] = regime_info
                    st.session_state["prod_model"] = prod_model

    # Auto-load cached data & model on fresh page load, and auto-rescore when settings change
    if run_full_pipeline:
        pass
    elif "ohlcv_map" not in st.session_state:
        cached_map = load_cached_ohlcv()
        saved_model = load_model()
        if cached_map:
            universe_df = filter_high_swing_universe(cached_map, meta_df, scan_cfg)
            if is_momentum:
                signals_df, regime_info = scan_momentum_picks(cached_map, meta_df, tickers, scan_cfg)
                st.session_state["bt_result"] = run_momentum_rotation_backtest(cached_map, tickers, cfg)
                st.session_state["ohlcv_map"] = cached_map
                st.session_state["universe_df"] = universe_df
                st.session_state["signals_df"] = signals_df
                st.session_state["regime_info"] = regime_info
                st.session_state["cfg_key"] = cfg_key
            elif saved_model is not None:
                signals_df, regime_info = scan_today_signals(cached_map, universe_df, saved_model, scan_cfg)
                st.session_state["ohlcv_map"] = cached_map
                st.session_state["universe_df"] = universe_df
                st.session_state["signals_df"] = signals_df
                st.session_state["regime_info"] = regime_info
                st.session_state["prod_model"] = saved_model
                st.session_state["cfg_key"] = cfg_key
    elif (
        st.session_state.get("cfg_key") != cfg_key
        and st.session_state.get("ohlcv_map")
    ):
        cached_map = st.session_state["ohlcv_map"]
        universe_df = filter_high_swing_universe(cached_map, meta_df, scan_cfg)
        if is_momentum:
            signals_df, regime_info = scan_momentum_picks(cached_map, meta_df, tickers, scan_cfg)
            st.session_state["universe_df"] = universe_df
            st.session_state["signals_df"] = signals_df
            st.session_state["regime_info"] = regime_info
            st.session_state["bt_result"] = run_momentum_rotation_backtest(cached_map, tickers, cfg)
            st.session_state["cfg_key"] = cfg_key
        elif st.session_state.get("prod_model") is not None:
            saved_model = st.session_state["prod_model"]
            signals_df, regime_info = scan_today_signals(cached_map, universe_df, saved_model, scan_cfg)
            st.session_state["universe_df"] = universe_df
            st.session_state["signals_df"] = signals_df
            st.session_state["regime_info"] = regime_info
            cached_oos = st.session_state.get("oos_df")
            if cached_oos is not None and not cached_oos.empty:
                st.session_state["bt_result"] = run_portfolio_backtest(cached_oos, cached_map, cfg)
            st.session_state["cfg_key"] = cfg_key

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Today's Picks",
            "Practice Portfolio (Paper Trading)",
            "Past Test Results (Backtest)",
            "Fast-Mover List & Telegram",
        ]
    )

    ohlcv_map: dict[str, pd.DataFrame] = st.session_state.get("ohlcv_map", {})
    signals_df: pd.DataFrame = st.session_state.get("signals_df", pd.DataFrame())
    regime_info: dict = st.session_state.get("regime_info", {})
    universe_df: pd.DataFrame = st.session_state.get("universe_df", pd.DataFrame())
    bt_result: BacktestResult | None = st.session_state.get("bt_result")

    # ---------------- TAB 1: TODAY'S PICKS ----------------
    with tab1:
        if not ohlcv_map:
            st.info(
                "Welcome! Click **1. Download Prices & Train AI** in the left sidebar to download NSE stock data "
                "(including Ola Electric, Suzlon, Paytm, and Nifty stocks) and run your first scan."
            )
        else:
            status = str(regime_info.get("status", "Neutral"))
            label = str(regime_info.get("label", ""))
            vix = regime_info.get("vix_level", 15.0)
            if "Healthy" in status:
                st.success(f"**Overall Market Mood: {status}** (India VIX: {vix}) — {label}")
            elif "Weak" in status:
                st.error(f"**Overall Market Mood: {status}** (India VIX: {vix}) — {label}")
            else:
                st.warning(f"**Overall Market Mood: {status}** (India VIX: {vix}) — {label}")

            if signals_df.empty:
                st.warning("No stocks matched your price/liquidity/swing filters right now.")
            else:
                buys = signals_df[signals_df["signal"] == "BUY"]
                watches = signals_df[signals_df["signal"] == "WATCH"]

                if buys.empty:
                    st.info(
                        f"No high-confidence **BUY** signal right now that clears {broker_name} fees. "
                        "Below are top stocks on the **Watchlist** to keep an eye on."
                    )
                else:
                    st.subheader(f"Top {len(buys)} Buy Setup(s) Right Now")

                display_df = buys if not buys.empty else watches.head(4)
                for idx, row in display_df.iterrows():
                    sym = row["ticker"].replace(".NS", "")
                    badge = "BUY" if row["signal"] == "BUY" else "WATCH (Not Ready Yet)"
                    with st.container(border=True):
                        c1, c2 = st.columns([1.25, 1.0])
                        with c1:
                            st.markdown(f"### {sym} — {row['company_name']}  `{badge}`")
                            st.caption(
                                f"Last Close ({row['signal_date']}): ₹{row['last_close']} • "
                                f"Avg Daily Swing: {row['adr_pct_20']}% • {row['industry']}"
                            )
                            m1, m2 = st.columns(2)
                            m1.metric("Buy Around", f"₹{row['last_close']:,.2f}", f"₹{row['entry_zone_low']}–{row['entry_zone_high']}")
                            m2.metric("Target Price", f"₹{row['target_price']:,.2f}", f"+{row['target_pct']}%")
                            m3, m4 = st.columns(2)
                            m3.metric("Safety Stop-Loss", f"₹{row['stop_loss']:,.2f}", f"{row['stop_loss_pct']}%")
                            m4.metric("Hold Time", f"~{row['expected_hold_days']} days", "5–25d adaptive")

                            net_inr_val = float(row["net_expected_mid_inr"])
                            net_inr_str = f"+₹{net_inr_val:,.0f}" if net_inr_val >= 0 else f"-₹{abs(net_inr_val):,.0f}"
                            st.markdown(
                                f"**Suggested Order for ₹{effective_capital:,.0f} Capital ({broker_name}):** Buy **{row['suggested_qty']} shares** "
                                f"(~**₹{row['invest_inr']:,.0f}**)  \n"
                                f"**Expected Net Profit (after ~₹{row['est_groww_fees_inr']:.0f} {broker_name} fees & taxes):** "
                                f"**{net_inr_str} ({row['net_expected_mid_pct']:+.1f}%)** "
                                f"| Range: `{row['net_expected_low_pct']:+.1f}%` to `{row['net_expected_high_pct']:+.1f}%`  \n"
                                f"**Win Chance:** **{row['win_prob_pct']}%** "
                                f"*(needs +{row['breakeven_pct']}% just to cover fees)*"
                            )

                            st.markdown("**Why the AI picked this (simple words):**")
                            for r in row["reasons"]:
                                st.write(f"- {r}")

                            two_step_plan = row.get("two_step_plan")
                            if split_entry_mode and isinstance(two_step_plan, dict):
                                with st.container(border=True):
                                    st.markdown("**2-Step Plan (Half-In + Winner Top-Up)**")
                                    if cfg.fees.brokerage_rate > 0.0:
                                        st.warning(
                                            f"Note: **{broker_name}** charges ₹5+ min brokerage per order. "
                                            "2-Step Entry works best on ₹0-brokerage brokers like Dhan / FYERS / Zerodha."
                                        )
                                    st.markdown(
                                        f"1. **Step 1 — Half-In Now (~50%):** Buy **{two_step_plan['step1_qty']} shares** around **₹{two_step_plan['step1_price']}** (~₹{two_step_plan['step1_inr']:,.0f})  \n"
                                        f"2. **Step 2 — Top Up ONLY on +1.5% Bounce (~50%):** Add **{two_step_plan['step2_qty']} shares** if price rises above **₹{two_step_plan['step2_price']}** (~₹{two_step_plan['step2_inr']:,.0f})  \n"
                                        f"**Hard Rule:** If it falls instead, never add Step 2—exit at **₹{row['stop_loss']}**. Sell all shares together at Target."
                                    )

                            split_plan = row.get("split_plan")
                            if (not split_entry_mode) and isinstance(split_plan, dict):
                                with st.expander("3-Step Split Dip-Buying Plan (Optional)", expanded=(cfg.fees.brokerage_rate == 0.0)):
                                    if cfg.fees.brokerage_rate == 0.0:
                                        st.caption(
                                            f"Because **{broker_name}** charges **₹0 delivery brokerage**, you can buy in 3 smaller steps "
                                            "and sell **all shares together at Target** (paying the ~₹15 sell DP fee only once)."
                                        )
                                    else:
                                        st.warning(
                                            f"Note: **Groww** charges ₹5+ minimum brokerage per order. Splitting into 3 buys adds extra fees; "
                                            "buying in 1 order (or switching to Dhan / FYERS / Zerodha) saves money."
                                        )
                                    st.markdown(
                                        f"1. **Step 1 — Buy First Part (~40%):** **{split_plan['step1_qty']} shares** around **₹{split_plan['step1_price']}** (~₹{split_plan['step1_inr']:,.0f})  \n"
                                        f"2. **Step 2 — Add If It Dips (~35%):** **{split_plan['step2_qty']} shares** near **₹{split_plan['step2_price']}** (~₹{split_plan['step2_inr']:,.0f}) *(still above Stop-Loss)*  \n"
                                        f"3. **Step 3 — Add on Bounce (~25%):** **{split_plan['step3_qty']} shares** above **₹{split_plan['step3_price']}** (~₹{split_plan['step3_inr']:,.0f}) *(confirms upward move)*  \n"
                                        f"**Hard Rule:** Never add more below **₹{row['stop_loss']}** — if it breaks below, exit all shares."
                                    )

                            news_cache: dict[str, StockNewsReport] = st.session_state.setdefault("news_cache", {})
                            tkr_key = str(row["ticker"])
                            if auto_check_fundamentals:
                                fund_cache: dict[str, CompanyHealthReport] = st.session_state.setdefault("fund_cache", {})
                                if tkr_key not in fund_cache:
                                    fund_cache[tkr_key] = get_company_health_report(tkr_key)
                                frep = fund_cache[tkr_key]
                                if "Caution" in frep.verdict:
                                    st.warning(f"**Company Health: {frep.verdict}** — {frep.summary}")
                                elif "Strong" in frep.verdict:
                                    st.success(f"**Company Health: {frep.verdict}** — {frep.summary}")
                                elif frep.verdict != "Unavailable":
                                    st.info(f"**Company Health: {frep.verdict}** — {frep.summary}")

                            if auto_fetch_news and tkr_key not in news_cache:
                                news_cache[tkr_key] = fetch_stock_news_report(
                                    tkr_key, company_name=str(row["company_name"])
                                )
                            elif st.button(f"Check Live News for {sym}", key=f"news_{idx}_{sym}"):
                                news_cache[tkr_key] = fetch_stock_news_report(
                                    tkr_key, company_name=str(row["company_name"])
                                )

                            if tkr_key in news_cache:
                                rep = news_cache[tkr_key]
                                if "RED FLAG" in rep.label:
                                    st.error(f"**Live News Check: {rep.label}** — {rep.summary}")
                                elif "Bullish" in rep.label:
                                    st.success(f"**Live News Check: {rep.label}** — {rep.summary}")
                                elif "Negative" in rep.label:
                                    st.warning(f"**Live News Check: {rep.label}** — {rep.summary}")
                                else:
                                    st.info(f"**Live News Check: {rep.label}** — {rep.summary}")
                                if rep.headlines:
                                    with st.expander(f"See {len(rep.headlines)} Recent News Headlines"):
                                        for h in rep.headlines[:5]:
                                            tag = "🟢" if h.sentiment == "Bullish" else ("🔴" if h.sentiment == "Bearish" else "⚪")
                                            if h.link:
                                                st.markdown(f"{tag} [{h.title}]({h.link}) — *{h.source}* ({h.published})")
                                            else:
                                                st.markdown(f"{tag} {h.title} — *{h.source}* ({h.published})")

                            if st.button(f"Track {sym} in Practice Portfolio", key=f"paper_{idx}_{sym}"):
                                open_paper_trade(
                                    ticker=row["ticker"],
                                    entry_price=float(row["last_close"]),
                                    quantity=int(row["suggested_qty"]),
                                    stop_loss=float(row["stop_loss"]),
                                    target_price=float(row["target_price"]),
                                    max_hold_days=cfg.max_hold_days,
                                    expected_net_pct=float(row["net_expected_mid_pct"]),
                                    notes="Added from Today's Picks",
                                )
                                st.toast(f"Added {sym} ({row['suggested_qty']} shares) to Practice Portfolio!")

                        with c2:
                            if row["ticker"] in ohlcv_map:
                                st.plotly_chart(
                                    _plot_stock_setup(
                                        ohlcv_map[row["ticker"]],
                                        row["ticker"],
                                        float(row["last_close"]),
                                        float(row["stop_loss"]),
                                        float(row["target_price"]),
                                    ),
                                    use_container_width=True,
                                )

    # ---------------- TAB 2: PRACTICE PORTFOLIO ----------------
    with tab2:
        st.subheader("Practice Portfolio (Paper Trading — Zero Real Money Risk)")
        st.caption(
            f"Test the AI on live prices first! Profit/loss automatically subtracts {broker_name} brokerage, STT, stamp duty, and DP fees."
        )
        open_df, closed_df = list_paper_trades(
            ohlcv_map=ohlcv_map, fee_cfg=cfg.fees, never_loss_mode=never_loss_mode
        )

        if open_df.empty:
            st.info("No open practice trades right now. Click **Track in Practice Portfolio** on any stock in Tab 1!")
        else:
            for _, t in open_df.iterrows():
                sym = str(t["ticker"]).replace(".NS", "")
                with st.container(border=True):
                    col_a, col_b, col_c, col_d = st.columns([1.4, 1.0, 1.0, 1.0])
                    col_a.markdown(f"**{sym}** — {int(t['quantity'])} shares @ ₹{t['entry_price']:.2f}")
                    col_a.caption(f"Bought on {t['entry_date']} • Held ~{int(t['trading_days_held'])} trading days")
                    col_b.metric("Current Price", f"₹{t['current_price']:.2f}", f"{t['est_net_pct']:+.2f}% net")
                    col_c.metric(
                        "Est. Net P&L (After Fees)",
                        f"₹{t['est_net_pnl']:+.2f}",
                        str(t["action_alert"]),
                    )
                    with col_d:
                        st.write(f"Target: ₹{t['target_price']:.2f} | Stop: ₹{t['stop_loss']:.2f}")
                        if st.button("Close at Current Price", key=f"close_{t['id']}"):
                            close_paper_trade(
                                int(t["id"]),
                                exit_price=float(t["current_price"]),
                                exit_reason=str(t["action_alert"]),
                                fee_cfg=cfg.fees,
                            )
                            st.rerun()
                        if st.button("Delete", key=f"del_{t['id']}"):
                            delete_paper_trade(int(t["id"]))
                            st.rerun()

        st.divider()
        if not closed_df.empty:
            st.subheader("Completed Practice Trades")
            total_net = float(closed_df["net_pnl"].sum())
            total_fees = float(closed_df["groww_charges"].sum())
            win_pct = float((closed_df["net_pnl"] > 0).mean() * 100.0)
            k1, k2, k3 = st.columns(3)
            k1.metric("Total Practice Net Profit", f"₹{total_net:+,.2f}")
            k2.metric("Practice Win Rate", f"{win_pct:.1f}%")
            k3.metric(f"{broker_name} Fees Simulated", f"₹{total_fees:,.2f}")
            st.dataframe(
                closed_df[
                    [
                        "ticker",
                        "entry_date",
                        "exit_date",
                        "quantity",
                        "entry_price",
                        "exit_price",
                        "exit_reason",
                        "groww_charges",
                        "net_pnl",
                    ]
                ].rename(columns={"groww_charges": "broker_charges"}),
                use_container_width=True,
                hide_index=True,
            )

    # ---------------- TAB 3: PAST TEST RESULTS ----------------
    with tab3:
        st.subheader("Past Test Results (Honest Out-of-Sample Backtest)")
        st.caption(
            "Simulates trading your exact capital over past months using strict time-split training "
            f"(the AI never sees future prices) and subtracts every {broker_name} fee."
        )
        if bt_result is None or bt_result.equity_curve.empty:
            st.info(
                "Click **1. Download Prices & Train AI** in the left sidebar to generate the past backtest report."
            )
        else:
            m = bt_result.metrics
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Starting Money", f"₹{m['start_capital']:,.0f}")
            c2.metric("Ending Money", f"₹{m['end_capital']:,.0f}", f"{m['total_return_pct']:+.1f}%")
            c3.metric("Nifty 50 Same Period", f"{m['benchmark_return_pct']:+.1f}%")
            c4.metric("Win Rate", f"{m['win_rate_pct']}%", f"{m['total_trades']} trades")
            c5.metric("Worst Drop (Drawdown)", f"{m['max_drawdown_pct']}%", f"Fees: ₹{m['total_groww_fees_paid']:,.0f}")

            if m.get("still_open_at_end", 0) > 0:
                st.warning(
                    f"**Note:** {m['still_open_at_end']} trade(s) were still open at the end of the test "
                    "(waiting to recover above breakeven in Never Loss Mode)."
                )

            st.plotly_chart(_plot_equity_curve(bt_result.equity_curve, broker_name=broker_name), use_container_width=True)

            if not bt_result.trades.empty:
                max_held_info = (
                    f" | **Max Held at Once:** {m['max_simultaneous_open']} stocks"
                    if "max_simultaneous_open" in m
                    else ""
                )
                st.markdown(
                    f"**Average Holding Time:** {m['avg_hold_days']} trading days | "
                    f"**Avg Net Return per Trade:** {m['avg_net_return_pct']:+.2f}%{max_held_info}"
                )
                st.dataframe(
                    bt_result.trades.rename(columns={"groww_charges": "broker_charges"}),
                    use_container_width=True,
                    hide_index=True,
                )

    # ---------------- TAB 4: FAST-MOVERS & TELEGRAM ----------------
    with tab4:
        col_left, col_right = st.columns([1.2, 1.0])
        with col_left:
            st.subheader("Qualified Fast-Moving Stocks")
            st.caption(
                "These stocks passed your swing speed, daily trading volume, and affordability filters."
            )
            if universe_df.empty:
                st.info("Sync prices first to inspect qualified fast-moving stocks.")
            else:
                st.dataframe(universe_df, use_container_width=True, hide_index=True)

        with col_right:
            st.subheader("Telegram Alert Preview (Ready for Later)")
            msg = format_signals_message(signals_df, regime_info, float(effective_capital), broker_name=broker_name)
            st.text_area("Message that will go to your phone:", value=msg, height=280)

            with st.expander("Optional: Test Telegram Bot Now"):
                bot_tok = st.text_input("Telegram Bot Token", type="password")
                chat_id = st.text_input("Your Telegram Chat ID")
                if st.button("Send Test Alert to Telegram"):
                    ok, status_msg = send_telegram_alert(bot_tok, chat_id, msg)
                    if ok:
                        st.success(status_msg)
                    else:
                        st.error(status_msg)


if __name__ == "__main__":
    main()
