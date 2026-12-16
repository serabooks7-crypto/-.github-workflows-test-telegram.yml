
# ============================================================
# PK BOT V9 — INTEGRATED MAIN SCANNER
# 20 MARKETS | 6 TIMEFRAMES
# RVI MAIN LINE ZONES | SWING 2+2
# TP1 ONLY | RR 1:3
# TRADE MONITOR + DAILY REPORT
# TIMEZONE: ASIA/DHAKA
# ============================================================

import os
import json
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from pk_v9_indicators import calculate_rvi
from pk_v9_telegram import (
    send_signal,
    send_signal_with_chart,
)
from pk_v9_chart import create_chart
from pk_v9_monitor import close_trade
from pk_v9_report import run_daily_report

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

BOT_NAME = "PK BOT V9"
STATE_FILE = "pk_v9_state.json"
BD_TZ = ZoneInfo("Asia/Dhaka")

RVI_LENGTH = 8
SIGNAL_LENGTH = 4

BUY_LOW = -0.700
BUY_HIGH = -0.350

SELL_LOW = 0.350
SELL_HIGH = 0.700

SWING_LEFT = 2
SWING_RIGHT = 2
SWING_LOOKBACK = 100

RISK_REWARD = 3.0

TIMEFRAMES = (
    "1d",
    "4h",
    "2h",
    "1h",
    "30m",
    "15m",
)

TICKERS = {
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

CRYPTO_MARKETS = {"BTCUSD", "ETHUSD"}

RESAMPLE_RULES = {
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "1d": "1D",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# TIME
# ------------------------------------------------------------

def bd_now():
    return datetime.now(timezone.utc).astimezone(BD_TZ)


def normalize_timezone(data):

    if data is None or data.empty:
        return data

    result = data.copy()

    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)

    if result.index.tz is None:
        result.index = result.index.tz_localize("UTC")

    result.index = result.index.tz_convert(BD_TZ)

    result = result[
        ~result.index.duplicated(keep="last")
    ]

    return result.sort_index()


def market_is_available(symbol):

    now = bd_now()

    if symbol in CRYPTO_MARKETS:
        return True

    # Traditional markets and FX:
    # No new weekend signals.
    return now.weekday() < 5


# ------------------------------------------------------------
# STATE MANAGEMENT
# ------------------------------------------------------------

def load_state():

    try:
        with open(STATE_FILE, "r", encoding="utf-8") as file:
            state = json.load(file)

        if not isinstance(state, dict):
            state = {}

    except (FileNotFoundError, json.JSONDecodeError, OSError):
        state = {}

    if not isinstance(state.get("seen"), list):
        state["seen"] = []

    if not isinstance(state.get("trades"), list):
        state["trades"] = []

    if not isinstance(state.get("monitor_candles"), dict):
        state["monitor_candles"] = {}

    return state


def save_state(state):

    temp_file = STATE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(
            state,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    os.replace(temp_file, STATE_FILE)


# ------------------------------------------------------------
# DATA DOWNLOAD
# ------------------------------------------------------------

def download_data(ticker, interval="15m", period="60d"):

    try:

        data = yf.download(
            ticker,
            interval=interval,
            period=period,
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if data is None or data.empty:
            logger.warning("NO DATA: %s", ticker)
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data.columns = [
            str(column).lower()
            for column in data.columns
        ]

        required = ["open", "high", "low", "close"]

        if not all(column in data.columns for column in required):
            logger.error("MISSING OHLC: %s", ticker)
            return None

        data = data[required].dropna()

        data = normalize_timezone(data)

        if data.empty:
            return None

        return data

    except Exception:

        logger.exception("DOWNLOAD ERROR: %s", ticker)

        return None


# ------------------------------------------------------------
# TIMEFRAME BUILDING
# ------------------------------------------------------------

def build_timeframes(ticker):

    base = download_data(
        ticker,
        interval="15m",
        period="60d"
    )

    if base is None or len(base) < 100:
        return {}

    frames = {
        "15m": base
    }

    for timeframe, rule in RESAMPLE_RULES.items():

        try:

            aggregated = base.resample(
                rule,
                origin="start_day",
                label="right",
                closed="left"
            ).agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last"
            }).dropna()

            frames[timeframe] = aggregated

        except Exception:

            logger.exception(
                "TIMEFRAME ERROR: %s %s",
                ticker,
                timeframe
            )

    return frames


# ------------------------------------------------------------
# CLOSED CANDLE
# ------------------------------------------------------------

def get_closed_frame(frame):

    if frame is None or len(frame) < 2:
        return None

    # Exclude latest potentially unfinished candle.
    closed = frame.iloc[:-1].copy()

    if len(closed) < 30:
        return None

    return closed


# ------------------------------------------------------------
# CONFIRMED SWING DETECTION — 2+2
# ------------------------------------------------------------

def find_latest_swing(frame, direction, entry=None):

    if frame is None:
        return None

    history = frame.tail(SWING_LOOKBACK)

    if len(history) < SWING_LEFT + SWING_RIGHT + 1:
        return None

    highs = history["high"].astype(float).tolist()
    lows = history["low"].astype(float).tolist()

    total = len(history)

    start = total - SWING_RIGHT - 1

    for i in range(start, SWING_LEFT - 1, -1):

        left_highs = highs[i-SWING_LEFT:i]
        right_highs = highs[i+1:i+SWING_RIGHT+1]

        left_lows = lows[i-SWING_LEFT:i]
        right_lows = lows[i+1:i+SWING_RIGHT+1]

        if direction == "BUY":

            pivot = lows[i]

            confirmed = (
                pivot <= min(left_lows)
                and pivot <= min(right_lows)
                and (
                    pivot < min(left_lows)
                    or pivot < min(right_lows)
                )
            )

            if confirmed and (entry is None or pivot < entry):
                return float(pivot)

        elif direction == "SELL":

            pivot = highs[i]

            confirmed = (
                pivot >= max(left_highs)
                and pivot >= max(right_highs)
                and (
                    pivot > max(left_highs)
                    or pivot > max(right_highs)
                )
            )

            if confirmed and (entry is None or pivot > entry):
                return float(pivot)

    return None


# ------------------------------------------------------------
# TRADE LEVELS — TP1 ONLY
# ------------------------------------------------------------

def calculate_trade_levels(frame, direction):

    if frame is None or len(frame) < 10:
        return None

    entry = float(frame["close"].iloc[-1])

    swing = find_latest_swing(
        frame,
        direction,
        entry
    )

    if swing is None:
        return None

    if direction == "BUY":

        sl = swing

        if sl >= entry:
            return None

        risk = entry - sl

        tp1 = entry + risk * RISK_REWARD

    elif direction == "SELL":

        sl = swing

        if sl <= entry:
            return None

        risk = sl - entry

        tp1 = entry - risk * RISK_REWARD

    else:
        return None

    if risk <= 0 or tp1 <= 0:
        return None

    return {
        "entry": entry,
        "sl": float(sl),
        "tp1": float(tp1),
        "risk": float(risk),
        "rr": "1:3"
    }


# ------------------------------------------------------------
# RVI SIGNAL SCANNER
# ------------------------------------------------------------

def scan_signal(frame, symbol, timeframe):

    closed = get_closed_frame(frame)

    if closed is None:
        return None

    candles = [
        {
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
        }
        for row in closed.itertuples()
    ]

    try:

        rvi = calculate_rvi(
            candles,
            length=RVI_LENGTH,
            signal_length=SIGNAL_LENGTH
        )

    except Exception:

        logger.exception(
            "RVI ERROR: %s %s",
            symbol,
            timeframe
        )

        return None

    main = rvi["main"]
    signal = rvi["signal"]

    if len(main) < 2 or len(signal) < 2:
        return None

    values = [
        main[-2],
        main[-1],
        signal[-2],
        signal[-1]
    ]

    if any(value is None for value in values):
        return None

    previous_main = float(main[-2])
    current_main = float(main[-1])

    previous_signal = float(signal[-2])
    current_signal = float(signal[-1])

    # ZONES APPLY TO RVI MAIN LINE ONLY.

    buy_zone = (
        BUY_LOW <= current_main <= BUY_HIGH
    )

    sell_zone = (
        SELL_LOW <= current_main <= SELL_HIGH
    )

    # MAIN / SIGNAL CROSSOVER.

    buy_cross = (
        previous_main <= previous_signal
        and current_main > current_signal
    )

    sell_cross = (
        previous_main >= previous_signal
        and current_main < current_signal
    )

    direction = None

    if buy_zone and buy_cross:
        direction = "BUY"

    elif sell_zone and sell_cross:
        direction = "SELL"

    logger.info(
        "%s %s MAIN=%s SIGNAL=%s BUY=%s SELL=%s",
        symbol,
        timeframe,
        round(current_main, 5),
        round(current_signal, 5),
        bool(buy_zone and buy_cross),
        bool(sell_zone and sell_cross)
    )

    if direction is None:
        return None

    levels = calculate_trade_levels(
        closed,
        direction
    )

    if levels is None:
        logger.warning(
            "SIGNAL REJECTED: INVALID SWING %s %s",
            symbol,
            timeframe
        )
        return None

    signal_time = closed.index[-1].isoformat()

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "rvi_main": current_main,
        "rvi_signal": current_signal,
        "signal_time": signal_time,
        "entry_reference": levels["entry"],
        **levels
    }


# ------------------------------------------------------------
# SIGNAL DUPLICATE PROTECTION
# ------------------------------------------------------------

def make_signal_key(signal):

    return "|".join([
        signal["symbol"],
        signal["timeframe"],
        signal["signal_time"],
        signal["direction"],
        "RVI_CROSS"
    ])


# ------------------------------------------------------------
# ACTIVE TRADE MONITOR
# ------------------------------------------------------------

def monitor_trades(state, frames_by_symbol):

    trades = state["trades"]

    updated = []

    for trade in trades:

        if not isinstance(trade, dict):
            continue

        if trade.get("status") != "ACTIVE":
            updated.append(trade)
            continue

        symbol = trade.get("symbol")
        timeframe = trade.get("timeframe")

        frame = frames_by_symbol.get(
            (symbol, timeframe)
        )

        closed = get_closed_frame(frame)

        if closed is None:
            updated.append(trade)
            continue

        candle = closed.iloc[-1]

        candle_time = closed.index[-1].isoformat()

        monitor_key = (
            f"{symbol}|{timeframe}|{trade.get('signal_time')}"
        )

        if state["monitor_candles"].get(monitor_key) == candle_time:
            updated.append(trade)
            continue

        state["monitor_candles"][monitor_key] = candle_time

        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])

        entry = float(
            trade.get(
                "entry",
                trade.get("entry_reference")
            )
        )

        sl = float(trade["sl"])
        tp1 = float(trade["tp1"])

        direction = trade["direction"].upper()

        if direction == "BUY":

            sl_hit = low <= sl
            tp1_hit = high >= tp1

        else:

            sl_hit = high >= sl
            tp1_hit = low <= tp1

        # If both levels were touched in the same candle,
        # OHLC data cannot establish their intrabar order.
        # Do not invent a result.

        if sl_hit and tp1_hit:

            result = trade.copy()

            result["monitor_ambiguous"] = True
            result["ambiguous_candle"] = candle_time

            updated.append(result)

            logger.warning(
                "AMBIGUOUS CANDLE: %s %s",
                symbol,
                timeframe
            )

            continue

        if sl_hit or tp1_hit:

            status = (
                "SL_HIT"
                if sl_hit
                else "TP1_HIT"
            )

            exit_price = sl if sl_hit else tp1

            result = close_trade(
                trade,
                status,
                exit_price
            )

            result["closed_at"] = bd_now().isoformat()

            pnl = (
                exit_price - entry
                if direction == "BUY"
                else entry - exit_price
            )

            result["realized_pnl"] = pnl
            result["monitor_candle"] = candle_time

            updated.append(result)

            logger.info(
                "TRADE CLOSED: %s %s %s PNL=%s",
                symbol,
                timeframe,
                status,
                pnl
            )

            continue

        # No exit: update floating PNL from candle close.

        result = trade.copy()

        floating = (
            close - entry
            if direction == "BUY"
            else entry - close
        )

        result["current_price"] = close
        result["unrealized_pnl"] = floating
        result["floating_pnl"] = floating

        result["unrealized_pnl_percent"] = (
            floating / entry * 100
        )

        result["last_monitored_candle"] = candle_time

        updated.append(result)

    state["trades"] = updated

    return state


# ------------------------------------------------------------
# NEW SIGNAL PROCESSING
# ------------------------------------------------------------

def process_signal(signal, frame, state):

    key = make_signal_key(signal)

    if key in state["seen"]:
        logger.info("DUPLICATE SIGNAL: %s", key)
        return False

    chart_buffer = None

    try:

        closed = get_closed_frame(frame)

        if closed is not None:
            chart_buffer = create_chart(
                closed,
                signal
            )

    except Exception:

        logger.exception("CHART GENERATION ERROR")

    # Correct Telegram contract:
    # send_signal() accepts ONE argument.
    # Chart delivery uses send_signal_with_chart().

    try:

        if chart_buffer is not None:

            sent = send_signal_with_chart(
                signal,
                chart_buffer
            )

        else:

            sent = send_signal(signal)

    except Exception:

        logger.exception("SIGNAL DELIVERY ERROR")
        sent = False

    # Only confirmed Telegram delivery is persisted.

    if not sent:
        logger.error(
            "SIGNAL NOT DELIVERED: %s",
            key
        )
        return False

    state["seen"].append(key)

    state["seen"] = state["seen"][-2000:]

    trade = signal.copy()

    trade.update({
        "status": "ACTIVE",
        "created_at": bd_now().isoformat(),
        "entry": float(signal["entry"]),
        "entry_reference": float(signal["entry"]),
        "sl": float(signal["sl"]),
        "tp1": float(signal["tp1"]),
        "floating_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "result_notification_sent": None,
    })

    # TP2 and old TP field are not retained.

    trade.pop("tp2", None)
    trade.pop("tp", None)

    state["trades"].append(trade)

    save_state(state)

    logger.info(
        "NEW TRADE CREATED: %s %s %s",
        signal["symbol"],
        signal["timeframe"],
        signal["direction"]
    )

    return True


# ------------------------------------------------------------
# MAIN SCANNER
# ------------------------------------------------------------

def main():

    logger.info("=" * 55)
    logger.info("%s STARTED", BOT_NAME)

    logger.info("TIMEZONE: ASIA/DHAKA")
    logger.info("MARKETS: %s", len(TICKERS))
    logger.info("TIMEFRAMES: %s", TIMEFRAMES)

    logger.info(
        "BUY MAIN ZONE: %s TO %s",
        BUY_LOW,
        BUY_HIGH
    )

    logger.info(
        "SELL MAIN ZONE: %s TO %s",
        SELL_LOW,
        SELL_HIGH
    )

    logger.info("RVI: 8 / SIGNAL: 4")
    logger.info("SWING: 2+2")
    logger.info("RISK REWARD: 1:3")
    logger.info("TARGET: TP1 ONLY")

    state = load_state()

    frames_by_symbol = {}

    signals_sent = 0
    errors = 0

    # --------------------------------------------------------
    # STEP 1 — DOWNLOAD EACH MARKET ONCE
    # --------------------------------------------------------

    for symbol, ticker in TICKERS.items():

        logger.info("SCANNING MARKET: %s", symbol)

        try:

            frames = build_timeframes(ticker)

            if not frames:
                continue

            for timeframe, frame in frames.items():

                frames_by_symbol[
                    (symbol, timeframe)
                ] = frame

        except Exception:

            errors += 1

            logger.exception(
                "MARKET DATA ERROR: %s",
                symbol
            )

    # --------------------------------------------------------
    # STEP 2 — MONITOR EXISTING TRADES FIRST
    # --------------------------------------------------------

    try:

        state = monitor_trades(
            state,
            frames_by_symbol
        )

        save_state(state)

    except Exception:

        errors += 1
        logger.exception("TRADE MONITOR ERROR")

    # --------------------------------------------------------
    # STEP 3 — DAILY REPORT
    # --------------------------------------------------------

    try:

        report_result = run_daily_report(
            state=state
        )

        if report_result.get("sent"):

            save_state(state)

            logger.info("DAILY REPORT SENT")

        elif report_result.get("reason"):

            logger.info(
                "DAILY REPORT: %s",
                report_result["reason"]
            )

        else:

            logger.warning(
                "DAILY REPORT DELIVERY FAILED: %s",
                report_result.get("telegram", {}).get("error")
            )

    except Exception:

        errors += 1
        logger.exception("DAILY REPORT ERROR")

    # --------------------------------------------------------
    # STEP 4 — SCAN NEW SIGNALS
    # --------------------------------------------------------

    for symbol, ticker in TICKERS.items():

        if not market_is_available(symbol):
            logger.info(
                "WEEKEND SCAN SKIPPED: %s",
                symbol
            )
            continue

        found_signal = False

        for timeframe in TIMEFRAMES:

            frame = frames_by_symbol.get(
                (symbol, timeframe)
            )

            if frame is None:
                continue

            try:

                result = scan_signal(
                    frame,
                    symbol,
                    timeframe
                )

                if result is None:
                    continue

                sent = process_signal(
                    result,
                    frame,
                    state
                )

                if sent:

                    signals_sent += 1
                    found_signal = True

                    # Higher timeframe wins.
                    # One new signal per market per scan.

                    break

            except Exception:

                errors += 1

                logger.exception(
                    "SIGNAL SCAN ERROR: %s %s",
                    symbol,
                    timeframe
                )

        if found_signal:

            save_state(state)

    # --------------------------------------------------------
    # STEP 5 — FINAL STATE
    # --------------------------------------------------------

    save_state(state)

    active_count = sum(
        1
        for trade in state["trades"]
        if trade.get("status") == "ACTIVE"
    )

    logger.info("=" * 55)
    logger.info("FINAL SUMMARY")
    logger.info("Markets: %s", len(TICKERS))
    logger.info("Signals sent: %s", signals_sent)
    logger.info("Active trades: %s", active_count)
    logger.info("Errors: %s", errors)
    logger.info("%s FINISHED", BOT_NAME)
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
