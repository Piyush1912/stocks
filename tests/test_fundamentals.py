"""Unit tests for company financial health evaluator and SQLite caching."""

from pathlib import Path

from src.fundamentals import evaluate_company_health, get_company_health_report


def test_evaluate_strong_vs_weak_company():
    strong = evaluate_company_health(
        ticker="GOOD.NS",
        profit_margin_pct=14.5,
        revenue_growth_pct=22.0,
        earnings_growth_pct=28.0,
        roe_pct=19.0,
        debt_to_equity=25.0,
        pe_ratio=24.0,
    )
    assert strong.verdict == "Strong Health"

    weak = evaluate_company_health(
        ticker="BAD.NS",
        profit_margin_pct=-12.0,
        revenue_growth_pct=-10.0,
        earnings_growth_pct=-30.0,
        roe_pct=-15.0,
        debt_to_equity=210.0,
        pe_ratio=None,
    )
    assert "Caution" in weak.verdict


def test_fundamentals_sqlite_cache_read(tmp_path: Path):
    from datetime import datetime

    from src.data_loader import ensure_db
    from src.fundamentals import _ensure_fundamentals_table

    db_file = tmp_path / "fund_test.db"
    _ensure_fundamentals_table(db_file)
    conn = ensure_db(db_file)
    conn.execute(
        """
        INSERT INTO fundamentals_cache (
            ticker, updated_date, profit_margin_pct, revenue_growth_pct,
            earnings_growth_pct, roe_pct, debt_to_equity, pe_ratio
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("CACHED.NS", datetime.now().strftime("%Y-%m-%d"), 12.0, 18.0, 20.0, 16.0, 30.0, 22.0),
    )
    conn.commit()
    conn.close()

    rep = get_company_health_report("CACHED.NS", db_path=db_file)
    assert rep.verdict == "Strong Health"
    assert rep.profit_margin_pct == 12.0
