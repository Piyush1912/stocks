"""Central configuration for the Groww Swing AI Advisor."""

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = STORAGE_DIR / "swing_advisor.db"
MODEL_PATH = STORAGE_DIR / "swing_model.pkl"

# Popular high-swing NSE stocks (always included alongside Nifty 500)
DEFAULT_CUSTOM_WATCHLIST = [
    "OLAELEC.NS",
    "SUZLON.NS",
    "PAYTM.NS",
    "IREDA.NS",
    "RVNL.NS",
    "IRFC.NS",
    "BSE.NS",
    "CDSL.NS",
    "HAL.NS",
    "KPITTECH.NS",
    "BEL.NS",
    "YESBANK.NS",
    "HUDCO.NS",
    "COCHINSHIP.NS",
    "MAZDOCK.NS",
]


@dataclass
class GrowwFeeConfig:
    """Exact Groww Equity Delivery fee & tax parameters (NSE)."""

    brokerage_rate: float = 0.001  # 0.1%
    brokerage_min: float = 5.0
    brokerage_max: float = 20.0
    stt_rate: float = 0.001  # 0.1% buy + 0.1% sell
    stamp_duty_buy_rate: float = 0.00015  # 0.015% buy only
    exchange_txn_rate: float = 0.0000297  # NSE 0.00297% each side
    sebi_turnover_rate: float = 0.000001  # 0.0001% each side
    ipft_rate: float = 0.000001  # NSE IPFT 0.0001% each side
    dp_charge_sell: float = 20.0  # ₹20 (+ GST) on sell (₹16.50 Groww + ₹3.50 CDSL)
    dp_waiver_threshold: float = 100.0  # Groww fee waived if sell value < ₹100
    dp_depository_only: float = 3.50
    gst_rate: float = 0.18  # 18% on brokerage, exchange, SEBI, IPFT, DP
    broker_name: str = "Groww"


BROKER_FEE_PRESETS: dict[str, GrowwFeeConfig] = {
    "Groww": GrowwFeeConfig(
        broker_name="Groww",
        brokerage_rate=0.001,
        brokerage_min=5.0,
        brokerage_max=20.0,
        dp_charge_sell=20.0,
        dp_waiver_threshold=100.0,
    ),
    "Dhan": GrowwFeeConfig(
        broker_name="Dhan",
        brokerage_rate=0.0,
        brokerage_min=0.0,
        brokerage_max=0.0,
        dp_charge_sell=12.50,
        dp_waiver_threshold=0.0,
    ),
    "FYERS": GrowwFeeConfig(
        broker_name="FYERS",
        brokerage_rate=0.0,
        brokerage_min=0.0,
        brokerage_max=0.0,
        dp_charge_sell=12.50,
        dp_waiver_threshold=0.0,
    ),
    "Zerodha": GrowwFeeConfig(
        broker_name="Zerodha",
        brokerage_rate=0.0,
        brokerage_min=0.0,
        brokerage_max=0.0,
        dp_charge_sell=13.00,
        dp_waiver_threshold=0.0,
    ),
}


def get_broker_fee_config(broker_name: str) -> GrowwFeeConfig:
    """Return exact Equity Delivery fee preset for a supported Indian broker."""
    return BROKER_FEE_PRESETS.get(broker_name, BROKER_FEE_PRESETS["Groww"])


@dataclass
class TradingConfig:
    """Default trading, universe, and model parameters."""

    capital_inr: float = 15000.0
    max_open_positions: int = 2
    min_position_inr: float = 4500.0
    max_risk_per_trade_pct: float = 0.04  # Max ~4% of total capital risked per stop-loss
    reinvest_profits: bool = True  # True: ₹20k + ₹1k profit -> ₹21k; False: stay at fixed base capital
    never_loss_mode: bool = False  # True: hold past SL/max days until net_pnl >= 0 (after SL breach, exit at breakeven)
    split_entry_mode: bool = False  # True: 2-Step "Half-In + Winner Top-Up" (+1.5% bounce adds 2nd half)
    variable_max_positions: bool = False  # True: dynamically hold as many good setups as cash & risk allow

    # Holding window (trading days)
    min_hold_days: int = 5
    max_hold_days: int = 25

    # ATR-scaled adaptive barriers (wider room so volatile stocks don't get shaken out)
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 3.5
    min_sl_pct: float = 0.045
    max_sl_pct: float = 0.12
    min_tp_pct: float = 0.08
    max_tp_pct: float = 0.25

    # High-swing universe filter (targets fast movers like OLAELEC, skips sleepy blue-chips)
    min_adr_pct: float = 2.2  # Minimum 20-day Average Daily Range %
    min_atr_pct: float = 2.0  # Minimum 14-day ATR %
    min_daily_turnover_inr: float = 150_000_000.0  # ₹15 Cr daily NSE turnover floor
    min_stock_price: float = 20.0
    max_stock_price: float = 4000.0  # Must be affordable for a ₹5k-₹7.5k trade

    # Scanner thresholds (high conviction -> fewer trades -> much lower Groww fee drag)
    min_win_probability: float = 0.56
    min_net_expected_return_pct: float = 2.5  # After ALL Groww fees
    slippage_pct_each_side: float = 0.001  # 0.1% realistic slippage assumption

    # Data & model
    history_years: int = 3
    nifty_ticker: str = "^NSEI"
    vix_ticker: str = "^INDIAVIX"
    custom_watchlist: list[str] = field(default_factory=lambda: list(DEFAULT_CUSTOM_WATCHLIST))
    fees: GrowwFeeConfig = field(default_factory=GrowwFeeConfig)
