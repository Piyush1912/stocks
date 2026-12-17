# Groww Swing AI Advisor (5–15 Day Fast-Mover Picks)

A local AI swing-trading advisor built for **₹10,000–₹20,000 capital** on **Groww Equity Delivery**, with **zero ₹589/month API subscription** required.

## What It Does
- **Targets fast-moving NSE stocks** (e.g., `OLAELEC.NS`, `SUZLON.NS`, `PAYTM.NS`, plus Nifty 500 high-swing movers) while filtering out illiquid or circuit-locked traps.
- **Calculates exact Groww Equity Delivery fees** (₹5–₹20 brokerage per leg, STT, stamp duty, NSE/SEBI charges, ₹23.60 DP charge on sell, and 18% GST) so every expected return is **net after fees**.
- **Adaptive 5–15 day setups:** Adjusts Target Price and Stop-Loss to each stock's daily swing speed (ATR) and checks overall market mood (Nifty 50 + India VIX).
- **Honest Walk-Forward Backtest:** Trains only on past data before scoring future dates, comparing against Nifty 50.
- **Practice Portfolio (Paper Trading):** Track picks with live prices before risking real money.
- **Telegram-ready alerts:** Preview formatted alerts in the browser and plug in a Telegram Bot Token later.

## How to Run
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```
Then open the local browser URL shown in the terminal (usually `http://localhost:8501`) and click **1. Download Prices & Train AI**.

## Strategy Modes
- **Momentum Rotation** — holds the top risk-adjusted Nifty 500 leaders with a market-breadth shield.
- **AI Dip / Pullback** — a walk-forward ML model that scores pullback setups.

## Run Tests and Checks
```bash
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/mypy
```

## Measure Performance
```bash
.venv/bin/python -m benchmarks.bench_pipeline   # per-stage timings on a synthetic 500-stock market
.venv/bin/python -m benchmarks.profile_real     # cProfile of the real pipeline on your cached data
```
