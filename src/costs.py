"""Exact Groww Equity Delivery fee, tax, and net-profit calculator."""

from dataclasses import dataclass

from config import GrowwFeeConfig


@dataclass
class TradeCostBreakdown:
    """Itemized Groww Equity Delivery charges for a round-trip trade."""

    buy_value: float
    sell_value: float
    buy_brokerage: float
    sell_brokerage: float
    stt: float
    stamp_duty: float
    exchange_and_reg_charges: float
    dp_charges: float
    gst: float
    total_charges: float
    gross_pnl: float
    net_pnl: float
    net_return_pct: float
    breakeven_pct: float


def _calc_brokerage(trade_value: float, cfg: GrowwFeeConfig) -> float:
    """Calculate Groww equity delivery brokerage for one order leg."""
    if trade_value <= 0:
        return 0.0
    raw = trade_value * cfg.brokerage_rate
    # Groww caps min brokerage at ₹5 (or 2.5% for ultra-tiny orders) and max at ₹20.
    min_floor = min(cfg.brokerage_min, trade_value * 0.025)
    return min(cfg.brokerage_max, max(min_floor, raw))


def calculate_round_trip_costs(
    buy_price: float,
    sell_price: float,
    quantity: int,
    cfg: GrowwFeeConfig | None = None,
) -> TradeCostBreakdown:
    """Compute exact round-trip Groww Equity Delivery fees and net P&L."""
    if cfg is None:
        cfg = GrowwFeeConfig()

    if quantity <= 0 or buy_price <= 0 or sell_price <= 0:
        return TradeCostBreakdown(
            buy_value=0.0,
            sell_value=0.0,
            buy_brokerage=0.0,
            sell_brokerage=0.0,
            stt=0.0,
            stamp_duty=0.0,
            exchange_and_reg_charges=0.0,
            dp_charges=0.0,
            gst=0.0,
            total_charges=0.0,
            gross_pnl=0.0,
            net_pnl=0.0,
            net_return_pct=0.0,
            breakeven_pct=0.0,
        )

    buy_val = buy_price * quantity
    sell_val = sell_price * quantity

    buy_brok = _calc_brokerage(buy_val, cfg)
    sell_brok = _calc_brokerage(sell_val, cfg)

    # STT: 0.1% on buy and sell, rounded to nearest rupee per leg per exchange convention
    stt = round(buy_val * cfg.stt_rate) + round(sell_val * cfg.stt_rate)

    # Stamp duty: 0.015% on buy side
    stamp_duty = round(buy_val * cfg.stamp_duty_buy_rate)

    # Exchange txn + SEBI + IPFT on both legs
    reg_rate = cfg.exchange_txn_rate + cfg.sebi_turnover_rate + cfg.ipft_rate
    exchange_reg = (buy_val + sell_val) * reg_rate

    # DP charge applies only on sell
    dp_base = cfg.dp_charge_sell if sell_val >= cfg.dp_waiver_threshold else cfg.dp_depository_only

    # 18% GST on brokerage, exchange/SEBI/IPFT, and DP charges
    gst = (buy_brok + sell_brok + exchange_reg + dp_base) * cfg.gst_rate

    total_charges = buy_brok + sell_brok + stt + stamp_duty + exchange_reg + dp_base + gst
    gross_pnl = sell_val - buy_val
    net_pnl = gross_pnl - total_charges
    net_return_pct = (net_pnl / buy_val) * 100.0 if buy_val > 0 else 0.0
    breakeven_pct = (total_charges / buy_val) * 100.0 if buy_val > 0 else 0.0

    return TradeCostBreakdown(
        buy_value=round(buy_val, 2),
        sell_value=round(sell_val, 2),
        buy_brokerage=round(buy_brok, 2),
        sell_brokerage=round(sell_brok, 2),
        stt=round(float(stt), 2),
        stamp_duty=round(float(stamp_duty), 2),
        exchange_and_reg_charges=round(exchange_reg, 2),
        dp_charges=round(dp_base, 2),
        gst=round(gst, 2),
        total_charges=round(total_charges, 2),
        gross_pnl=round(gross_pnl, 2),
        net_pnl=round(net_pnl, 2),
        net_return_pct=round(net_return_pct, 2),
        breakeven_pct=round(breakeven_pct, 2),
    )


def estimate_net_return_pct(
    entry_price: float,
    gross_return_pct: float,
    position_budget_inr: float,
    cfg: GrowwFeeConfig | None = None,
) -> tuple[float, float, int]:
    """Estimate net return %, net INR profit, and affordable share count for a budget."""
    if entry_price <= 0 or position_budget_inr < entry_price:
        return 0.0, 0.0, 0
    qty = int(position_budget_inr // entry_price)
    if qty <= 0:
        return 0.0, 0.0, 0
    target_price = entry_price * (1.0 + gross_return_pct / 100.0)
    breakdown = calculate_round_trip_costs(entry_price, target_price, qty, cfg)
    return breakdown.net_return_pct, breakdown.net_pnl, qty
