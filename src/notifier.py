"""Modular alert formatter and Telegram notification channel (ready when needed)."""

from __future__ import annotations

import logging

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def format_signals_message(
    signals_df: pd.DataFrame,
    regime_info: dict[str, str | float],
    capital_inr: float,
    broker_name: str = "Groww",
) -> str:
    """Format daily signals into a clean, jargon-free alert message (Telegram/Console ready)."""
    lines = [
        f"Swing AI Report ({broker_name} Fees | Capital: ₹{capital_inr:,.0f})",
        f"Market Mood: {regime_info.get('status', 'Neutral')}",
        f"Note: {regime_info.get('label', '')}",
        "",
    ]

    buys = signals_df[signals_df["signal"] == "BUY"] if not signals_df.empty else pd.DataFrame()
    if buys.empty:
        lines.append("No strong BUY setups right now. Best move today: stay patient in cash.")
        return "\n".join(lines)

    lines.append(f"Top {len(buys)} Buy Setup(s):")
    for row in buys.to_dict(orient="records"):
        lines.extend(
            [
                "",
                f"• {row['ticker'].replace('.NS', '')} ({row['company_name']})",
                f"  Buy around: ₹{row['entry_zone_low']} - ₹{row['entry_zone_high']}"
                f" | Qty: {row['suggested_qty']} (₹{row['invest_inr']:,.0f})",
                f"  Target: ₹{row['target_price']} (+{row['target_pct']}%)"
                f" | Safety Stop: ₹{row['stop_loss']} ({row['stop_loss_pct']}%)",
                f"  Expected Net Profit (after {broker_name} fees): +₹{row['net_expected_mid_inr']:,.0f}"
                f" ({row['net_expected_mid_pct']:+.1f}%)",
                f"  Win Chance: {row['win_prob_pct']}% | Expected Hold: ~{row['expected_hold_days']} trading days",
            ]
        )
    return "\n".join(lines)


def send_telegram_alert(bot_token: str, chat_id: str, message: str) -> tuple[bool, str]:
    """Send a Telegram message via Bot API (used later when user connects Telegram)."""
    if not bot_token.strip() or not chat_id.strip():
        return False, "Missing Telegram Bot Token or Chat ID."
    url = f"https://api.telegram.org/bot{bot_token.strip()}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id.strip(), "text": message},
            timeout=10,
        )
        if resp.ok:
            return True, "Alert sent to Telegram."
        return False, f"Telegram API error ({resp.status_code}): {resp.text}"
    except requests.RequestException as exc:
        # The exception text includes the request URL, and the URL contains the bot
        # token, so only the error type is shown or logged.
        logger.warning("Telegram request failed: %s", type(exc).__name__)
        return False, f"Failed to reach Telegram ({type(exc).__name__}). Check your connection and token."
