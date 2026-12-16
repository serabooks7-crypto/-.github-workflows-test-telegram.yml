
# ============================================================
# PK BOT V9 — FINAL INTEGRATED MAIN
# 20 MARKETS | 6 TIMEFRAMES
# RVI MAIN LINE | 8 / 4
# SWING 2+2 | RR 1:3 | TP1 ONLY
# ACTIVE TRADE MONITOR | DAILY REPORT
# BANGLADESH TIME
# ============================================================

import os
import json
import logging

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from pk_v9_indicators import calculate_rvi
from pk_v9_chart import generate_chart_buffer
from pk_v9_telegram import send_signal, send_signal_with_chart
from pk_v9_monitor import (
    close_trade,
    retry_pending_notifications,
)
from pk_v9_report import run_daily_report


# ============================================================
# CONFIG
# ============================================================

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

TIMEFRAMES = [
    "1d",
    "4h",
    "2h",
    "1h",
    "30m",
    "15m",
]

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


# ============================================================
# TIME
# ============================================================

def bd_now():
    return datetime.now(timezone.utc).astimezone(BD_TZ)


def normalize_timezone(data):

    if data is None or data.empty:
        return data

    data = data.copy()

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(BD_TZ)

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    return data.sort_index()


def market_is_available(symbol):

    if symbol in CRYPTO_MARKETS:
        return True

    return bd_now().weekday() < 5


# ============================================================
# STATE
# ============================================================

def load_state():

    try:

        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)

        if not isinstance(state, dict):
            state = {}

    except (OSError, json.JSONDecodeError):
        state = {}

    if not isinstance(state.get("seen"), list):
        state["seen"] = []

    if not isinstance(state.get("trades"), list):
        state["trades"] = []

    if not isinstance(state.get("monitor_candles"), dict):
        state["monitor_candles"] = {}

    return state


def save_state(state):

    temp = STATE_FILE + ".tmp"

    with open(temp, "w", encoding="utf-8") as f:

        json.dump(
            state,
            f,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    os.replace(temp, STATE_FILE)


# ============================================================
# DATA DOWNLOAD
# ============================================================

def download_data(ticker):

    try:

        data = yf.download(
            ticker,
            interval="15m",
            period="60d",
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if data is None or data.empty:
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data.columns = [
            str(c).lower()
            for c in data.columns
        ]

        required = [
            "open",
            "high",
            "low",
            "close"
        ]

        if not all(c in data.columns for c in required):
            return None

        data = data[required].dropna()

        data = normalize_timezone(data)

        return data if not data.empty else None

    except Exception:

        logger.exception("DOWNLOAD ERROR: %s", ticker)

        return None


# ============================================================
# TIMEFRAME BUILDING
# ============================================================

def build_timeframes(ticker):

    base = download_data(ticker)

    if base is None or len(base) < 100:
        return {}

    frames = {
        "15m": base
    }

    for timeframe, rule in RESAMPLE_RULES.items():

        try:

            frame = base.resample(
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

            frames[timeframe] = frame

        except Exception:

            logger.exception(
                "RESAMPLE ERROR: %s %s",
                ticker,
                timeframe
            )

    return frames


# ============================================================
# CLOSED CANDLES
# ============================================================

def get_closed_frame(frame):

    if frame is None or len(frame) < 30:
        return None

    # Latest candle is excluded conservatively.
    return frame.iloc[:-1].copy()


# ============================================================
# SWING DETECTION — 2+2
# ============================================================

def find_latest_swing(frame, direction, entry):

    history = frame.tail(SWING_LOOKBACK)

    if len(history) < 5:
        return None

    highs = history["high"].astype(float).tolist()
    lows = history["low"].astype(float).tolist()

    start = len(history) - SWING_RIGHT - 1

    for i in range(start, SWING_LEFT - 1, -1):

        left_high = highs[i-SWING_LEFT:i]
        right_high = highs[i+1:i+SWING_RIGHT+1]

        left_low = lows[i-SWING_LEFT:i]
        right_low = lows[i+1:i+SWING_RIGHT+1]

        if direction == "BUY":

            pivot = lows[i]

            confirmed = (
                pivot <= min(left_low)
                and pivot <= min(right_low)
                and (
                    pivot < min(left_low)
                    or pivot < min(right_low)
                )
            )

            if confirmed and pivot < entry:
                return float(pivot)

        if direction == "SELL":

            pivot = highs[i]

            confirmed = (
                pivot >= max(left_high)
                and pivot >= max(right_high)
                and (
                    pivot > max(left_high)
                    or pivot > max(right_high)
                )
            )

            if confirmed and pivot > entry:
                return float(pivot)

    return None


# ============================================================
# TRADE LEVELS — TP1 ONLY
# ============================================================

def calculate_trade_levels(frame, direction):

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

    else:

        sl = swing

        if sl <= entry:
            return None

        risk = sl - entry

        tp1 = entry - risk * RISK_REWARD

    if risk <= 0 or tp1 <= 0:
        return None

    return {
        "entry": entry,
        "entry_reference": entry,
        "sl": float(sl),
        "tp1": float(tp1),
        "risk": float(risk),
        "rr": "1:3"
    }


# ============================================================
# RVI SIGNAL SCANNER
# ============================================================

def scan_signal(frame, symbol, timeframe):

    closed = get_closed_frame(frame)

    if closed is None:
        return None

    # Existing indicator module expects capitalized OHLC
    # DataFrame and returns (main_series, signal_series).

    indicator_frame = closed.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close"
        }
    )

    try:

        main, signal = calculate_rvi(
            indicator_frame,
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

    if len(main) < 2 or len(signal) < 2:
        return None

    values = [
        main.iloc[-2],
        main.iloc[-1],
        signal.iloc[-2],
        signal.iloc[-1]
    ]

    if any(pd.isna(v) for v in values):
        return None

    previous_main = float(main.iloc[-2])
    current_main = float(main.iloc[-1])

    previous_signal = float(signal.iloc[-2])
    current_signal = float(signal.iloc[-1])

    # MAIN LINE ZONES ONLY.

    buy_zone = (
        BUY_LOW <= current_main <= BUY_HIGH
    )

    sell_zone = (
        SELL_LOW <= current_main <= SELL_HIGH
    )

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
        "%s %s | MAIN %.5f | SIGNAL %.5f | BUY %s | SELL %s",
        symbol,
        timeframe,
        current_main,
        current_signal,
        buy_zone and buy_cross,
        sell_zone and sell_cross
    )

    if direction is None:
        return None

    levels = calculate_trade_levels(
        closed,
        direction
    )

    if levels is None:
        return None

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "rvi_main": current_main,
        "rvi_signal": current_signal,
        "signal_time": closed.index[-1].isoformat(),
        **levels
    }


# ============================================================
# DUPLICATE PROTECTION
# ============================================================

def signal_key(signal):

    return "|".join([
        signal["symbol"],
        signal["timeframe"],
        signal["signal_time"],
        signal["direction"],
        "RVI_CROSS"
    ])


# ============================================================
# TRADE MONITOR — CLOSED OHLC CANDLES
# ============================================================

def monitor_active_trades(state, frames):

    updated = []

    for trade in state["trades"]:

        if not isinstance(trade, dict):
            continue

        if trade.get("status") != "ACTIVE":
            updated.append(trade)
            continue

        symbol = trade.get("symbol")
        timeframe = trade.get("timeframe")

        frame = frames.get((symbol, timeframe))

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

        direction = trade["direction"].upper()

        entry = float(
            trade.get("entry", trade["entry_reference"])
        )

        sl = float(trade["sl"])
        tp1 = float(trade["tp1"])

        if direction == "BUY":

            sl_hit = low <= sl
            tp1_hit = high >= tp1

        else:

            sl_hit = high >= sl
            tp1_hit = low <= tp1

        # OHLC cannot establish which level was hit first.
        # Keep the trade active and mark this candle ambiguous.

        if sl_hit and tp1_hit:

            result = trade.copy()

            result["monitor_ambiguous"] = True
            result["ambiguous_candle"] = candle_time
            result["last_monitored_candle"] = candle_time

            updated.append(result)

            logger.warning(
                "AMBIGUOUS SL/TP1: %s %s",
                symbol,
                timeframe
            )

            continue

        if sl_hit:

            result = close_trade(
                trade,
                "SL_HIT",
                sl
            )

            result["monitor_candle"] = candle_time

            updated.append(result)

            continue

        if tp1_hit:

            result = close_trade(
                trade,
                "TP1_HIT",
                tp1
            )

            result["monitor_candle"] = candle_time

            updated.append(result)

            continue

        result = trade.copy()

        floating = (
            close - entry
            if direction == "BUY"
            else entry - close
        )

        quantity = float(result.get("quantity", 1))

        floating *= quantity

        result.update({
            "current_price": close,
            "floating_pnl": floating,
            "unrealized_pnl": floating,
            "unrealized_pnl_percent": (
                floating / entry * 100
                if entry else 0
            ),
            "last_monitored_candle": candle_time
        })

        updated.append(result)

    state["trades"] = updated

    return state


# ============================================================
# RESULT NOTIFICATION RETRY
# ============================================================

def retry_results(state):

    state["trades"] = retry_pending_notifications(
        state["trades"]
    )

    return state


# ============================================================
# CHART + SIGNAL DELIVERY
# ============================================================

def process_signal(signal, frame, state):

    key = signal_key(signal)

    if key in state["seen"]:
        return False

    chart_buffer = None

    try:

        closed = get_closed_frame(frame)

        chart_frame = closed.rename(
            columns={
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close"
            }
        )

        chart_buffer = generate_chart_buffer(
            df=chart_frame,
            symbol=signal["symbol"],
            timeframe=signal["timeframe"],
            signal=signal
        )

    except Exception:

        logger.exception("CHART ERROR")

    try:

        if chart_buffer is not None:

            sent = send_signal_with_chart(
                signal,
                chart_buffer
            )

        else:

            sent = send_signal(signal)

    except Exception:

        logger.exception("TELEGRAM SIGNAL ERROR")
        sent = False

    if sent is not True:
        return False

    state["seen"].append(key)

    state["seen"] = state["seen"][-2000:]

    trade = signal.copy()

    trade.update({
        "status": "ACTIVE",
        "created_at": bd_now().isoformat(),
        "floating_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "result_notification_sent": None
    })

    trade.pop("tp2", None)
    trade.pop("tp", None)

    state["trades"].append(trade)

    save_state(state)

    return True


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    logger.info("=" * 55)
    logger.info("%s STARTED", BOT_NAME)

    logger.info("BANGLADESH TIME: %s", bd_now())
    logger.info("MARKETS: %s", len(TICKERS))
    logger.info("TIMEFRAMES: %s", TIMEFRAMES)

    logger.info("RVI LENGTH: 8")
    logger.info("SIGNAL LENGTH: 4")

    logger.info("BUY MAIN ZONE: -0.700 TO -0.350")
    logger.info("SELL MAIN ZONE: +0.350 TO +0.700")

    logger.info("SWING: 2+2")
    logger.info("RISK REWARD: 1:3")
    logger.info("TARGET: TP1 ONLY")

    state = load_state()

    frames = {}

    errors = 0
    signals_sent = 0

    # --------------------------------------------------------
    # STEP 1 — DOWNLOAD MARKET DATA
    # --------------------------------------------------------

    for symbol, ticker in TICKERS.items():

        try:

            market_frames = build_timeframes(ticker)

            for timeframe, frame in market_frames.items():

                frames[(symbol, timeframe)] = frame

        except Exception:

            errors += 1

            logger.exception(
                "MARKET ERROR: %s",
                symbol
            )

    # --------------------------------------------------------
    # STEP 2 — MONITOR ACTIVE TRADES
    # --------------------------------------------------------

    try:

        monitor_active_trades(
            state,
            frames
        )

        retry_results(state)

        save_state(state)

    except Exception:

        errors += 1
        logger.exception("MONITOR ERROR")

    # --------------------------------------------------------
    # STEP 3 — DAILY REPORT
    # --------------------------------------------------------

    try:

        report_result = run_daily_report(
            state=state
        )

        if report_result.get("sent") is True:

            save_state(state)

            logger.info("DAILY REPORT SENT")

        else:

            logger.info(
                "DAILY REPORT: %s",
                report_result.get("reason", "Not scheduled")
            )

    except Exception:

        errors += 1
        logger.exception("DAILY REPORT ERROR")

    # --------------------------------------------------------
    # STEP 4 — NEW SIGNAL SCAN
    # --------------------------------------------------------

    for symbol in TICKERS:

        if not market_is_available(symbol):

            logger.info(
                "WEEKEND SIGNAL SCAN SKIPPED: %s",
                symbol
            )

            continue

        for timeframe in TIMEFRAMES:

            frame = frames.get(
                (symbol, timeframe)
            )

            if frame is None:
                continue

            try:

                signal = scan_signal(
                    frame,
                    symbol,
                    timeframe
                )

                if signal is None:
                    continue

                delivered = process_signal(
                    signal,
                    frame,
                    state
                )

                if delivered:

                    signals_sent += 1

                    # Higher timeframe wins.
                    # Maximum one new signal per market.

                    break

            except Exception:

                errors += 1

                logger.exception(
                    "SCAN ERROR: %s %s",
                    symbol,
                    timeframe
                )

    # --------------------------------------------------------
    # STEP 5 — FINAL SAVE
    # --------------------------------------------------------

    save_state(state)

    active = sum(
        1 for t in state["trades"]
        if t.get("status") == "ACTIVE"
    )

    logger.info("=" * 55)
    logger.info("FINAL SUMMARY")
    logger.info("Markets: %s", len(TICKERS))
    logger.info("Signals sent: %s", signals_sent)
    logger.info("Active trades: %s", active)
    logger.info("Errors: %s", errors)
    logger.info("%s FINISHED", BOT_NAME)
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
