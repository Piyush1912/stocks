"""Unit tests for stock news catalyst & red-flag analyzer."""

from src.news_analyzer import analyze_headlines, score_headline


def test_bullish_and_red_flag_scoring():
    score_pos, pos_hits, _ = score_headline("Ola Electric wins order and posts record sales")
    assert score_pos > 2.0
    assert "wins order" in pos_hits or "record sales" in pos_hits

    score_neg, _, neg_hits = score_headline("Company receives SEBI probe notice over accounting fraud")
    assert score_neg < -3.0
    assert "sebi" in neg_hits
    assert "fraud" in neg_hits


def test_analyze_headlines_verdict():
    report_bad = analyze_headlines(
        ticker="TEST.NS",
        query="TEST NSE",
        raw_items=[
            {"title": "SEBI launches probe into company over promoter pledge", "source": "ET", "published": "Today", "link": ""},
            {"title": "Stock crashes to lower circuit after loss widens", "source": "MC", "published": "Today", "link": ""},
        ],
    )
    assert "RED FLAG" in report_bad.label
    assert report_bad.sentiment_score < 0
    assert len(report_bad.red_flags) == 2

    report_good = analyze_headlines(
        ticker="TEST.NS",
        query="TEST NSE",
        raw_items=[
            {"title": "Company bags order worth Rs 500 crore, profit jumps 40%", "source": "Mint", "published": "Today", "link": ""},
            {"title": "Brokerage issues upgrade and buy rating on strong revenue growth", "source": "ET", "published": "Today", "link": ""},
        ],
    )
    assert report_good.label == "Bullish News"
    assert report_good.sentiment_score > 0.25
    assert len(report_good.catalysts) == 2
