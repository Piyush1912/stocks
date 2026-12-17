"""SQLite-backed Paper Trading ledger with exact Groww delivery fees."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from config import DB_PATH, GrowwFeeConfig
from src.costs import calculate_round_trip_costs
from src.data_loader import ensure_db


def _ensure_paper_table(db_path: Path = DB_PATH) -> None:
    conn = ensure_db(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                entry_price REAL NOT NULL,
                quantity INTEGER NOT NULL,
                stop_loss REAL NOT NULL,
                target_price REAL NOT NULL,
                max_hold_days INTEGER NOT NULL,
                expected_net_pct REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                exit_date TEXT,
                exit_price REAL,
                exit_reason TEXT,
                gross_pnl REAL,
                groww_charges REAL,
                net_pnl REAL,
                notes TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def open_paper_trade(
    ticker: str,
    entry_price: float,
    quantity: int,
    stop_loss: float,
    target_price: float,
    max_hold_days: int = 15,
    expected_net_pct: float = 0.0,
    entry_date: str | None = None,
    notes: str = "",
    db_path: Path = DB_PATH,
) -> int:
    """Record a new virtual (paper) trade."""
    _ensure_paper_table(db_path)
    dt = entry_date or datetime.now().strftime("%Y-%m-%d")
    conn = ensure_db(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO paper_trades (
                ticker, entry_date, entry_price, quantity, stop_loss, target_price,
                max_hold_days, expected_net_pct, status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?)
            """,
            (
                ticker,
                dt,
                float(entry_price),
                int(quantity),
                float(stop_loss),
                float(target_price),
                int(max_hold_days),
                float(expected_net_pct),
                notes,
            ),
        )
        conn.commit()
        if cur.lastrowid is None:
            raise RuntimeError("paper trade insert returned no row id")
        return cur.lastrowid
    finally:
        conn.close()


def close_paper_trade(
    trade_id: int,
    exit_price: float,
    exit_reason: str = "Manual Close",
    exit_date: str | None = None,
    fee_cfg: GrowwFeeConfig | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """Close an open paper trade and record exact Groww charges & net P&L."""
    _ensure_paper_table(db_path)
    dt = exit_date or datetime.now().strftime("%Y-%m-%d")
    conn = ensure_db(db_path)
    try:
        row = conn.execute(
            "SELECT entry_price, quantity FROM paper_trades WHERE id = ? AND status = 'OPEN'",
            (trade_id,),
        ).fetchone()
        if not row:
            return
        entry_price, qty = float(row[0]), int(row[1])
        costs = calculate_round_trip_costs(entry_price, float(exit_price), qty, fee_cfg)
        conn.execute(
            """
            UPDATE paper_trades
            SET status = 'CLOSED', exit_date = ?, exit_price = ?, exit_reason = ?,
                gross_pnl = ?, groww_charges = ?, net_pnl = ?
            WHERE id = ?
            """,
            (
                dt,
                float(exit_price),
                exit_reason,
                costs.gross_pnl,
                costs.total_charges,
                costs.net_pnl,
                trade_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def delete_paper_trade(trade_id: int, db_path: Path = DB_PATH) -> None:
    """Delete a paper trade entry."""
    _ensure_paper_table(db_path)
    conn = ensure_db(db_path)
    try:
        conn.execute("DELETE FROM paper_trades WHERE id = ?", (trade_id,))
        conn.commit()
    finally:
        conn.close()


def list_paper_trades(
    ohlcv_map: dict[str, pd.DataFrame] | None = None,
    fee_cfg: GrowwFeeConfig | None = None,
    never_loss_mode: bool = False,
    db_path: Path = DB_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (open_trades_with_live_status, closed_trades)."""
    _ensure_paper_table(db_path)
    conn = ensure_db(db_path)
    try:
        df = pd.read_sql("SELECT * FROM paper_trades ORDER BY id DESC", conn)
    finally:
        conn.close()

    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    open_df = df[df["status"] == "OPEN"].copy()
    closed_df = df[df["status"] == "CLOSED"].copy()

    if not open_df.empty:
        live_prices = []
        live_net_pnls = []
        live_net_pcts = []
        days_held_list = []
        alerts = []

        today = datetime.now().date()
        for _, row in open_df.iterrows():
            tkr = str(row["ticker"])
            entry_px = float(row["entry_price"])
            qty = int(row["quantity"])
            sl = float(row["stop_loss"])
            tp = float(row["target_price"])
            max_h = int(row["max_hold_days"])

            cur_px = entry_px
            if ohlcv_map and tkr in ohlcv_map and not ohlcv_map[tkr].empty:
                cur_px = float(ohlcv_map[tkr]["close"].iloc[-1])

            costs = calculate_round_trip_costs(entry_px, cur_px, qty, fee_cfg)
            entry_dt = datetime.strptime(str(row["entry_date"]), "%Y-%m-%d").date()
            cal_days = max(0, (today - entry_dt).days)
            approx_trading_days = int(round(cal_days * 5 / 7))

            alert = "HOLD"
            if never_loss_mode:
                if cur_px >= tp:
                    alert = "SELL: Target Reached!"
                elif costs.net_pnl < 0:
                    alert = "HOLD (Never-Loss: Waiting for recovery)"
                elif cur_px <= sl or approx_trading_days >= max_h:
                    alert = "SELL: Recovered (No Loss!)"
            else:
                if cur_px <= sl:
                    alert = "EXIT: Stop-Loss Reached!"
                elif cur_px >= tp:
                    alert = "SELL: Target Reached!"
                elif approx_trading_days >= max_h:
                    alert = f"EXIT: {max_h}-Day Limit Reached"

            live_prices.append(round(cur_px, 2))
            live_net_pnls.append(costs.net_pnl)
            live_net_pcts.append(costs.net_return_pct)
            days_held_list.append(approx_trading_days)
            alerts.append(alert)

        open_df["current_price"] = live_prices
        open_df["est_net_pnl"] = live_net_pnls
        open_df["est_net_pct"] = live_net_pcts
        open_df["trading_days_held"] = days_held_list
        open_df["action_alert"] = alerts

    return open_df, closed_df
