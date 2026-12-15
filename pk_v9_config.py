
# ============================================================
# PK BOT V9 — CONFIGURATION
# ============================================================

from datetime import time

# -------------------- BOT SETTINGS --------------------------

BOT_NAME = "PK BOT V9"
BOT_VERSION = "9.0"

TIMEZONE = "Asia/Dhaka"
SCAN_INTERVAL_MINUTES = 5

USE_CLOSED_CANDLE = True
PREVENT_DUPLICATE_SIGNALS = True
MONITOR_ACTIVE_TRADES = True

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

# -------------------- RVI SETTINGS ---------------------------

RVI_LENGTH = 8
RVI_SIGNAL_LENGTH = 4

BUY_RVI_MIN = -0.700
BUY_RVI_MAX = -0.350

SELL_RVI_MIN = 0.350
SELL_RVI_MAX = 0.700

# BUY: Main crosses above Signal.
# SELL: Main crosses below Signal.
# Qualification uses the closed candle's RVI Main value.

# -------------------- SWING SETTINGS -------------------------

SWING_LEFT = 2
SWING_RIGHT = 2

# -------------------- RISK MANAGEMENT ------------------------

RISK_REWARD_RATIO = 3.0

SL_BUFFER = 0.0

ENABLE_TP1 = True
ENABLE_TP2 = False

# Only Entry, Stop Loss and TP1.
TRADE_OUTPUT_FIELDS = [
    "entry",
    "sl",
    "tp1",
]

# -------------------- CHART SETTINGS -------------------------

ENABLE_CHARTS = True

CHART_CANDLE_COUNT = 100

# Drawing-only indicators.
# These MUST NOT affect entry selection.

DRAW_HEIKEN_ASHI = True
DRAW_EMA = True
DRAW_EMA_LENGTH = 21

DRAW_RVI = True
DRAW_RSI = True
DRAW_RSI_LENGTH = 14

DRAW_MACD = True

DRAW_SUPPORT_RESISTANCE = True
DRAW_TRENDLINES = True

DRAW_TBS = False

# -------------------- REPORT SETTINGS ------------------------

ENABLE_DAILY_REPORT = True
DAILY_REPORT_TIME = time(0, 0)

# -------------------- TELEGRAM SETTINGS ----------------------

ENABLE_TELEGRAM = True

# Use existing GitHub Secrets.
TELEGRAM_BOT_TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID_ENV = "TELEGRAM_CHAT_ID"

# -------------------- STATE SETTINGS -------------------------

STATE_FILE = "pk_v9_state.json"

# -------------------- DATA SETTINGS --------------------------

DATA_PERIOD = "60d"

REQUIRED_CLOSED_CANDLES = 100

# -------------------- VALIDATION -----------------------------

assert len(MARKETS) == 20
assert SWING_LEFT == 2
assert SWING_RIGHT == 2

assert RVI_LENGTH == 8
assert RVI_SIGNAL_LENGTH == 4

assert BUY_RVI_MIN == -0.700
assert BUY_RVI_MAX == -0.350

assert SELL_RVI_MIN == 0.350
assert SELL_RVI_MAX == 0.700

assert RISK_REWARD_RATIO == 3.0
assert ENABLE_TP2 is False
