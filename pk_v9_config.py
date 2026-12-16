
# ============================================================
# PK BOT V9 — CENTRAL CONFIGURATION
# Version: 9.1
# ============================================================

from datetime import time

# -------------------- BOT SETTINGS ---------------------------

BOT_NAME = "PK BOT V9"
BOT_VERSION = "9.1"

TIMEZONE = "Asia/Dhaka"
SCAN_INTERVAL_MINUTES = 5

USE_CLOSED_CANDLE = True
PREVENT_DUPLICATE_SIGNALS = True
MONITOR_ACTIVE_TRADES = True

MAX_SIGNALS_PER_MARKET_PER_SCAN = 1

# -------------------- MARKETS (20) ---------------------------

MARKETS = {
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "USTEC": "NQ=F",
    "DXY": "DX-Y.NYB",
    "USOIL": "CL=F",
    "US10": "^TNX",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "EURUSD": "EURUSD=X",
    "SP500": "^GSPC",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "USDCAD": "USDCAD=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "AUDJPY": "AUDJPY=X",
}

SYMBOLS = list(MARKETS.keys())

CRYPTO_MARKETS = ["BTCUSD", "ETHUSD"]

# -------------------- TIMEFRAMES -----------------------------

TIMEFRAME_PRIORITY = [
    "1d",
    "4h",
    "2h",
    "1h",
    "30m",
    "15m",
]

TIMEFRAMES = TIMEFRAME_PRIORITY.copy()

TIMEFRAME_INTERVALS = {
    "1d": "1d",
    "4h": "1h",
    "2h": "1h",
    "1h": "1h",
    "30m": "30m",
    "15m": "15m",
}

RESAMPLE_TIMEFRAMES = {
    "4h": "4h",
    "2h": "2h",
}

# Higher timeframe has priority.
# Maximum one NEW signal per market per scan.

# -------------------- RVI SETTINGS --------------------------

RVI_LENGTH = 8
RVI_SIGNAL_LENGTH = 4

BUY_RVI_MIN = -0.700
BUY_RVI_MAX = -0.350

SELL_RVI_MIN = 0.350
SELL_RVI_MAX = 0.700

# Zone validation MUST use RVI MAIN LINE.
# BUY: Main crosses upward over Signal.
# SELL: Main crosses downward under Signal.
# Both conditions use fully closed candles only.

# -------------------- SWING SETTINGS -------------------------

SWING_LEFT = 2
SWING_RIGHT = 2

# Confirmed swing requires 2 candles on both sides.
# No valid confirmed swing = no signal.

# -------------------- RISK MANAGEMENT ------------------------

RISK_REWARD_RATIO = 3.0

SL_BUFFER = 0.0

ENABLE_TP1 = True
ENABLE_TP2 = False

TRADE_OUTPUT_FIELDS = [
    "entry",
    "sl",
    "tp1",
]

# -------------------- DUPLICATE CONTROL ---------------------

DUPLICATE_KEY_FIELDS = [
    "symbol",
    "timeframe",
    "signal_time",
    "direction",
    "crossover_event",
]

ALLOW_NEW_CROSSOVER_SAME_ZONE = True

# -------------------- CHART SETTINGS -------------------------

ENABLE_CHARTS = True

CHART_CANDLE_COUNT = 75
CHART_CANDLES = 75

CHART_BACKGROUND = "white"

DRAW_HEIKEN_ASHI = True

DRAW_EMA = True
DRAW_EMA_LENGTH = 51

DRAW_SUPPORT_RESISTANCE = True
DRAW_TRENDLINES = True

# Visual-only chart settings.
# These MUST NOT affect trading decisions.

DRAW_RVI = False
DRAW_RSI = False
DRAW_RSI_LENGTH = 14
DRAW_MACD = False
DRAW_TBS = False

DRAW_ORDER_BLOCKS = False
DRAW_SHADOW_OB = False
DRAW_EQH_EQL = False
DRAW_LIQUIDITY_SWEEP = False

SUPPORT_RESISTANCE_MIN_TOUCHES = 3

# -------------------- REPORT SETTINGS ------------------------

ENABLE_DAILY_REPORT = True

DAILY_REPORT_TIME = time(0, 0)

DAILY_REPORT_TIMEZONE = "Asia/Dhaka"

# -------------------- TELEGRAM SETTINGS ----------------------

ENABLE_TELEGRAM = True

TELEGRAM_BOT_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID_ENV = "TELEGRAM_CHAT_ID"

# -------------------- STATE SETTINGS -------------------------

STATE_FILE = "pk_v9_state.json"

STATE_BACKUP_ENABLED = True

# -------------------- DATA SETTINGS --------------------------

DATA_PERIOD = "60d"
DATA_PERIOD_DAILY = "2y"

REQUIRED_CLOSED_CANDLES = 100

MAX_DATA_AGE_MINUTES = {
    "15m": 30,
    "30m": 60,
    "1h": 120,
    "2h": 240,
    "4h": 480,
    "1d": 2880,
}

# -------------------- MARKET FILTERS ------------------------

ALLOW_CRYPTO_WEEKEND = True
ALLOW_FX_WEEKEND = False
ALLOW_TRADITIONAL_MARKET_WEEKEND = False

# -------------------- VALIDATION -----------------------------

assert len(MARKETS) == 20

assert len(TIMEFRAME_PRIORITY) == 6
assert TIMEFRAME_PRIORITY[0] == "1d"

assert RVI_LENGTH == 8
assert RVI_SIGNAL_LENGTH == 4

assert BUY_RVI_MIN == -0.700
assert BUY_RVI_MAX == -0.350

assert SELL_RVI_MIN == 0.350
assert SELL_RVI_MAX == 0.700

assert SWING_LEFT == 2
assert SWING_RIGHT == 2

assert RISK_REWARD_RATIO == 3.0

assert ENABLE_TP1 is True
assert ENABLE_TP2 is False

assert CHART_CANDLE_COUNT == 75
assert DRAW_EMA_LENGTH == 51

assert DRAW_HEIKEN_ASHI is True

assert DRAW_MACD is False
assert DRAW_RSI is False

assert TIMEZONE == "Asia/Dhaka"

# ============================================================
# END OF CONFIGURATION
# ============================================================
