"""Company financial health (fundamentals) fetcher and SQLite cache for live stock picks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import DB_PATH
from src.data_loader import ensure_db

logger = logging.getLogger(__name__)


@dataclass
class CompanyHealthReport:
    ticker: str
    verdict: str  # "Strong Health", "Moderate / Okay", "Caution: Weak Financials", "Unavailable"
    summary: str
    profit_margin_pct: float | None = None
    revenue_growth_pct: float | None = None
    earnings_growth_pct: float | None = None
    roe_pct: float | None = None
    debt_to_equity: float | None = None
    pe_ratio: float | None = None


def _ensure_fundamentals_table(db_path: Path = DB_PATH) -> None:
    conn = ensure_db(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fundamentals_cache (
                ticker TEXT PRIMARY KEY,
                updated_date TEXT NOT NULL,
                profit_margin_pct REAL,
                revenue_growth_pct REAL,
                earnings_growth_pct REAL,
                roe_pct REAL,
                debt_to_equity REAL,
                pe_ratio REAL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def evaluate_company_health(
    ticker: str,
    profit_margin_pct: float | None,
    revenue_growth_pct: float | None,
    earnings_growth_pct: float | None,
    roe_pct: float | None,
    debt_to_equity: float | None,
    pe_ratio: float | None,
) -> CompanyHealthReport:
    """Turn raw financial ratios into a plain-English health verdict."""
    available = [
        v
        for v in (profit_margin_pct, revenue_growth_pct, earnings_growth_pct, roe_pct, debt_to_equity)
        if v is not None
    ]
    if not available:
        return CompanyHealthReport(
            ticker=ticker,
            verdict="Unavailable",
            summary="Financial statement details are not available right now.",
        )

    warnings: list[str] = []
    positives: list[str] = []

    if profit_margin_pct is not None:
        if profit_margin_pct < 0:
            warnings.append(f"loss-making (margin {profit_margin_pct:.1f}%)")
        elif profit_margin_pct >= 8.0:
            positives.append(f"healthy profit margin ({profit_margin_pct:.1f}%)")

    if revenue_growth_pct is not None:
        if revenue_growth_pct >= 12.0:
            positives.append(f"growing sales (+{revenue_growth_pct:.1f}%)")
        elif revenue_growth_pct < -5.0:
            warnings.append(f"shrinking sales ({revenue_growth_pct:.1f}%)")

    if earnings_growth_pct is not None:
        if earnings_growth_pct >= 15.0:
            positives.append(f"strong profit growth (+{earnings_growth_pct:.1f}%)")
        elif earnings_growth_pct < -20.0:
            warnings.append(f"falling profits ({earnings_growth_pct:.1f}%)")

    if roe_pct is not None:
        if roe_pct >= 14.0:
            positives.append(f"strong efficiency (ROE {roe_pct:.1f}%)")
        elif roe_pct < 0:
            warnings.append("negative return on equity")

    if debt_to_equity is not None and debt_to_equity > 150.0:
        warnings.append(f"high debt (D/E {debt_to_equity:.0f}%)")

    if len(warnings) >= 2 or (profit_margin_pct is not None and profit_margin_pct < -5.0):
        verdict = "Caution: Weak Financials"
        summary = "Watch out: " + ", ".join(warnings) + "."
    elif len(positives) >= 2 and len(warnings) == 0:
        verdict = "Strong Health"
        summary = "Good business fundamentals: " + ", ".join(positives) + "."
    elif positives and not warnings:
        verdict = "Strong Health"
        summary = "Supportive fundamentals: " + ", ".join(positives) + "."
    elif warnings:
        verdict = "Moderate / Mixed"
        summary = "Mixed picture — " + ", ".join(warnings) + "."
    else:
        verdict = "Moderate / Okay"
        summary = "Average financial health with no major warning signs."

    return CompanyHealthReport(
        ticker=ticker,
        verdict=verdict,
        summary=summary,
        profit_margin_pct=profit_margin_pct,
        revenue_growth_pct=revenue_growth_pct,
        earnings_growth_pct=earnings_growth_pct,
        roe_pct=roe_pct,
        debt_to_equity=debt_to_equity,
        pe_ratio=pe_ratio,
    )


def _to_num(val: object, scale: float = 1.0) -> float | None:
    """A Yahoo field as a rounded number; the feed mixes numbers, None, NaN and text."""
    try:
        number = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else round(number * scale, 2)


def _to_pct(val: object) -> float | None:
    return _to_num(val, scale=100.0)


def get_company_health_report(
    ticker: str,
    max_age_days: int = 7,
    db_path: Path = DB_PATH,
) -> CompanyHealthReport:
    """Fetch company fundamentals from SQLite cache or Yahoo Finance (.info)."""
    _ensure_fundamentals_table(db_path)
    cutoff = (datetime.now() - timedelta(days=max_age_days)).strftime("%Y-%m-%d")

    conn = ensure_db(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM fundamentals_cache WHERE ticker = ? AND updated_date >= ?",
            (ticker, cutoff),
        ).fetchone()
        if row:
            return evaluate_company_health(
                ticker=ticker,
                profit_margin_pct=row[2],
                revenue_growth_pct=row[3],
                earnings_growth_pct=row[4],
                roe_pct=row[5],
                debt_to_equity=row[6],
                pe_ratio=row[7],
            )
    finally:
        conn.close()

    pm = rg = eg = roe = dte = pe = None
    try:
        info = yf.Ticker(ticker).info or {}
        pm = _to_pct(info.get("profitMargins"))
        rg = _to_pct(info.get("revenueGrowth"))
        eg = _to_pct(info.get("earningsGrowth"))
        roe = _to_pct(info.get("returnOnEquity"))
        dte = _to_num(info.get("debtToEquity"))
        pe = _to_num(info.get("trailingPE") or info.get("forwardPE"))
    except Exception:  # noqa: BLE001 - yfinance raises many unrelated types; health is optional
        logger.warning("fundamentals lookup failed for %s", ticker, exc_info=True)

    today_str = datetime.now().strftime("%Y-%m-%d")
    conn = ensure_db(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO fundamentals_cache (
                ticker, updated_date, profit_margin_pct, revenue_growth_pct,
                earnings_growth_pct, roe_pct, debt_to_equity, pe_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ticker, today_str, pm, rg, eg, roe, dte, pe),
        )
        conn.commit()
    finally:
        conn.close()

    return evaluate_company_health(
        ticker=ticker,
        profit_margin_pct=pm,
        revenue_growth_pct=rg,
        earnings_growth_pct=eg,
        roe_pct=roe,
        debt_to_equity=dte,
        pe_ratio=pe,
    )
