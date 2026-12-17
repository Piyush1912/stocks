"""Real-time NSE stock news scraper (Google News RSS + Yahoo Finance) and catalyst analyzer."""

from __future__ import annotations

import html
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, datetime

import requests
import yfinance as yf

logger = logging.getLogger(__name__)

WHITESPACE = re.compile(r"\s+")
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

# Domain-tuned Indian equity catalyst & red-flag phrases
BULLISH_KEYWORDS: dict[str, float] = {
    "order win": 2.0,
    "wins order": 2.0,
    "bags order": 2.0,
    "new order": 1.6,
    "contract": 1.2,
    "partnership": 1.2,
    "tie-up": 1.2,
    "profit jumps": 2.0,
    "profit rises": 1.7,
    "net profit up": 1.8,
    "revenue growth": 1.5,
    "strong q": 1.5,
    "beats estimates": 1.8,
    "upgrade": 1.6,
    "buy rating": 1.6,
    "target price": 1.0,
    "record sales": 1.8,
    "delivery surge": 1.6,
    "expansion": 1.2,
    "buyback": 1.6,
    "dividend": 1.1,
    "debt free": 1.8,
    "debt reduction": 1.5,
    "approval": 1.3,
    "launch": 1.1,
    "rallies": 1.2,
    "surges": 1.2,
    "jumps": 1.1,
    "bullish": 1.3,
    "outperform": 1.4,
}

BEARISH_KEYWORDS: dict[str, float] = {
    "sebi": -1.5,
    "probe": -2.0,
    "investigation": -2.0,
    "fraud": -3.0,
    "scam": -3.0,
    "default": -2.5,
    "penalty": -1.8,
    "fine": -1.5,
    "ban": -2.5,
    "show cause": -2.0,
    "recall": -2.0,
    "resigns": -1.8,
    "resignation": -1.8,
    "downgrade": -1.8,
    "sell rating": -1.8,
    "loss widens": -2.0,
    "net loss": -1.6,
    "misses estimates": -1.8,
    "slumps": -1.4,
    "crashes": -1.6,
    "plunges": -1.6,
    "tumbles": -1.5,
    "lower circuit": -2.2,
    "promoter pledge": -1.8,
    "stake sale": -1.2,
    "block deal": -0.6,
    "tax notice": -1.8,
    "layoffs": -1.2,
    "shutdown": -2.0,
    "bearish": -1.3,
}

SEVERE_RED_FLAGS = (
    "fraud",
    "scam",
    "default",
    "ban",
    "sebi",
    "probe",
    "investigation",
    "show cause",
    "lower circuit",
    "tax notice",
)


@dataclass
class NewsHeadline:
    title: str
    source: str
    published: str
    link: str
    score: float
    sentiment: str


@dataclass
class StockNewsReport:
    ticker: str
    query: str
    sentiment_score: float  # -1.0 to +1.0
    label: str
    summary: str
    red_flags: list[str] = field(default_factory=list)
    catalysts: list[str] = field(default_factory=list)
    headlines: list[NewsHeadline] = field(default_factory=list)


def score_headline(title: str) -> tuple[float, list[str], list[str]]:
    """Score a single news headline for bullish/bearish Indian equity catalysts."""
    low = title.lower()
    score = 0.0
    pos_hits: list[str] = []
    neg_hits: list[str] = []

    for phrase, weight in BULLISH_KEYWORDS.items():
        if phrase in low:
            score += weight
            pos_hits.append(phrase)

    for phrase, weight in BEARISH_KEYWORDS.items():
        if phrase in low:
            score += weight
            neg_hits.append(phrase)

    return score, pos_hits, neg_hits


def analyze_headlines(
    ticker: str,
    query: str,
    raw_items: list[dict[str, str]],
) -> StockNewsReport:
    """Aggregate scored headlines into an overall catalyst/risk verdict."""
    if not raw_items:
        return StockNewsReport(
            ticker=ticker,
            query=query,
            sentiment_score=0.0,
            label="Neutral / Quiet",
            summary="No recent major news headlines found.",
        )

    scored_headlines: list[NewsHeadline] = []
    total_score = 0.0
    red_flags: list[str] = []
    catalysts: list[str] = []
    severe_hit = False

    for item in raw_items:
        title = html.unescape(WHITESPACE.sub(" ", item.get("title", "")).strip())
        if not title:
            continue
        s, pos_hits, neg_hits = score_headline(title)
        total_score += s

        if any(rf in title.lower() for rf in SEVERE_RED_FLAGS):
            severe_hit = True
            red_flags.append(title)
        elif s <= -1.2:
            red_flags.append(title)
        elif s >= 1.2:
            catalysts.append(title)

        sent = "Bullish" if s >= 0.8 else ("Bearish" if s <= -0.8 else "Neutral")
        scored_headlines.append(
            NewsHeadline(
                title=title,
                source=item.get("source", "News"),
                published=item.get("published", ""),
                link=item.get("link", ""),
                score=round(s, 2),
                sentiment=sent,
            )
        )

    n = max(1, len(scored_headlines))
    # Normalize average headline score into [-1.0, 1.0]
    norm_score = max(-1.0, min(1.0, total_score / (n * 1.5)))

    if severe_hit or norm_score <= -0.35:
        label = "RED FLAG (Caution / Negative News)"
        summary = (
            f"Found {len(red_flags)} concerning headline(s) (e.g., regulatory, loss, or sell-off news). "
            "Be extra careful before buying."
        )
    elif norm_score >= 0.25 or (len(catalysts) >= 2 and len(red_flags) == 0):
        label = "Bullish News"
        summary = f"Positive news flow ({len(catalysts)} supportive catalyst headline(s) found)."
    elif norm_score <= -0.12:
        label = "Slightly Negative News"
        summary = "More cautious/negative headlines than positive ones right now."
    else:
        label = "Neutral / Mixed News"
        summary = "Normal news flow with no major red flags or breakout catalysts."

    return StockNewsReport(
        ticker=ticker,
        query=query,
        sentiment_score=round(norm_score, 2),
        label=label,
        summary=summary,
        red_flags=red_flags[:3],
        catalysts=catalysts[:3],
        headlines=scored_headlines[:8],
    )


def fetch_google_news_rss(query: str, limit: int = 8, timeout: int = 8) -> list[dict[str, str]]:
    """Fetch recent Indian market news headlines via Google News RSS (free, no API key)."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en"
    items: list[dict[str, str]] = []
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for item in root.findall("./channel/item")[:limit]:
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub_date = item.findtext("pubDate") or ""
            source_el = item.find("source")
            source = source_el.text if source_el is not None and source_el.text else "Google News"
            # Strip trailing " - Source" from Google News title if present
            if " - " in title:
                parts = title.rsplit(" - ", 1)
                if len(parts[1]) < 40:
                    title = parts[0]
                    if source == "Google News":
                        source = parts[1]
            items.append(
                {
                    "title": title,
                    "source": source,
                    "published": pub_date[:16],
                    "link": link,
                }
            )
    except (requests.RequestException, ET.ParseError) as exc:
        logger.warning("Google News fetch failed for %r: %s", query, exc)
        return []
    return items


def fetch_yfinance_news(ticker: str, limit: int = 6) -> list[dict[str, str]]:
    """Fallback news fetch using yfinance ticker news."""
    items: list[dict[str, str]] = []
    try:
        raw = yf.Ticker(ticker).news or []
        for entry in raw[:limit]:
            content = entry.get("content", entry)
            title = content.get("title") or entry.get("title") or ""
            if not title:
                continue
            provider = (
                (content.get("provider") or {}).get("displayName")
                or entry.get("publisher")
                or "Yahoo Finance"
            )
            pub_raw = content.get("pubDate") or entry.get("providerPublishTime") or ""
            if isinstance(pub_raw, (int, float)):
                pub_str = datetime.fromtimestamp(pub_raw, tz=UTC).strftime("%Y-%m-%d")
            else:
                pub_str = str(pub_raw)[:10]
            link = (
                (content.get("canonicalUrl") or {}).get("url")
                or entry.get("link")
                or ""
            )
            items.append(
                {
                    "title": str(title),
                    "source": str(provider),
                    "published": pub_str,
                    "link": str(link),
                }
            )
    except Exception:  # noqa: BLE001 - yfinance raises many unrelated types; news is optional
        logger.warning("Yahoo news fetch failed for %s", ticker, exc_info=True)
        return []
    return items


def fetch_stock_news_report(
    ticker: str,
    company_name: str | None = None,
    limit: int = 8,
) -> StockNewsReport:
    """Scrape live Indian stock news and return a structured catalyst & red-flag report."""
    clean_sym = ticker.replace(".NS", "").replace(".BO", "").strip()
    search_name = (company_name or clean_sym).replace("Limited", "").replace("Ltd.", "").strip()
    query = f"{search_name} {clean_sym} NSE stock"

    items = fetch_google_news_rss(query, limit=limit)
    if not items:
        items = fetch_yfinance_news(ticker, limit=limit)

    return analyze_headlines(ticker=ticker, query=query, raw_items=items)
