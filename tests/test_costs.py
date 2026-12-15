"""Unit tests for Groww Equity Delivery cost calculations."""

from config import get_broker_fee_config
from src.costs import calculate_round_trip_costs, estimate_net_return_pct


def test_broker_presets_dhan_cheaper_than_groww():
    groww = calculate_round_trip_costs(100.0, 110.0, 50, cfg=get_broker_fee_config("Groww"))
    dhan = calculate_round_trip_costs(100.0, 110.0, 50, cfg=get_broker_fee_config("Dhan"))
    assert dhan.buy_brokerage == 0.0
    assert dhan.sell_brokerage == 0.0
    assert dhan.dp_charges == 12.50
    assert dhan.total_charges < groww.total_charges
    assert dhan.net_pnl > groww.net_pnl


def test_small_trade_hits_min_brokerage_and_dp():
    # ₹5,000 buy, +10% sell at ₹5,500 (50 shares @ ₹100 -> ₹110)
    res = calculate_round_trip_costs(buy_price=100.0, sell_price=110.0, quantity=50)
    assert res.buy_value == 5000.0
    assert res.sell_value == 5500.0
    # 0.1% of 5000 = ₹5.0; 0.1% of 5500 = ₹5.5
    assert res.buy_brokerage == 5.0
    assert res.sell_brokerage == 5.5
    assert res.dp_charges == 20.0
    assert res.gross_pnl == 500.0
    assert res.total_charges > 40.0
    assert res.net_pnl == round(500.0 - res.total_charges, 2)
    assert 8.5 < res.net_return_pct < 9.5


def test_tiny_trade_dp_waiver():
    # Sell value under ₹100 waives Groww DP portion (only ₹3.50 depository fee)
    res = calculate_round_trip_costs(buy_price=40.0, sell_price=45.0, quantity=2)
    assert res.sell_value == 90.0
    assert res.dp_charges == 3.5


def test_estimate_net_return_pct_unaffordable_stock():
    net_pct, net_inr, qty = estimate_net_return_pct(
        entry_price=8000.0,
        gross_return_pct=10.0,
        position_budget_inr=5000.0,
    )
    assert qty == 0
    assert net_pct == 0.0
    assert net_inr == 0.0
