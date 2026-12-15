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
cd /Users/nobita/Documents/projects/stocks
.venv/bin/streamlit run app.py
```
Then open the local browser URL shown in the terminal (usually `http://localhost:8501`) and click **1. Download Prices & Train AI**.

## Run Tests
```bash
.venv/bin/pytest -v
```
