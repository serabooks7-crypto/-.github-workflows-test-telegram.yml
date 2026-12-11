# PK BOT V9 - MASTER CONFIGURATION

BOT_VERSION = "PK BOT V9"

# Strategy
RVI_LENGTH = 8
RVI_SIGNAL_LENGTH = 4

# Signal thresholds
BUY_ZONE_LOW = -0.700
BUY_ZONE_HIGH = -0.500

SELL_ZONE_LOW = 0.500
SELL_ZONE_HIGH = 0.700

# Risk management
RISK_REWARD = 4.0
SWING_LEFT = 2
SWING_RIGHT = 2
SL_BUFFER = 0.0

# Markets
MARKETS = {
    "XAUUSD": "XAUUSD",
    "XAGUSD": "XAGUSD",
    "USTEC": "USTEC",
    "DXY": "DXY",
    "USOIL": "USOIL",
    "US10": "US10",
    "BTCUSD": "BTCUSD",
    "ETHUSD": "ETHUSD",
    "EURUSD": "EURUSD",
    "SP500": "SP500",
}

# Timeframes
TIMEFRAMES = [
    "15m",
    "30m",
    "1h",
    "2h",
    "4h",
    "1d",
]

# Candle confirmation
USE_CLOSED_CANDLE = True

# Duplicate prevention
PREVENT_DUPLICATE_SIGNALS = True

# Signal monitoring
MONITOR_ACTIVE_TRADES = True

# Reporting
TIMEZONE = "Asia/Dhaka"
DAILY_REPORT_HOUR = 0
DAILY_REPORT_MINUTE = 0

# Chart settings
GENERATE_SIGNAL_CHART = True
SHOW_ENTRY_SL_TP = True

# Telegram
USE_EXISTING_TELEGRAM_BOT = True

# State
STATE_FILE = "pk_v9_state.json"
