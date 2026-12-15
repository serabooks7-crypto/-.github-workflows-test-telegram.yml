
import os
import json
import hashlib
import traceback
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from pk_v9_chart import generate_signal_chart
from pk_v9_telegram import (
    create_delivery_event,
    deliver_event,
    should_retry,
    update_trade_delivery
)


# =========================================================
# PK BOT V9 - MASTER ENGINE
# =========================================================

BOT_NAME = "PK BOT V9"
STATE_FILE = "pk_v9_state.json"
TZ = ZoneInfo("Asia/Dhaka")

RVI_LENGTH = 8
SIGNAL_LENGTH = 4

BUY_LOW = -0.750
BUY_HIGH = -0.350

SELL_LOW = 0.350
SELL_HIGH = 0.750

RISK_REWARD = 3.0

SWING_LEFT = 3
SWING_RIGHT = 3

TIMEFRAMES = [
    "4h",
    "2h",
    "1h",
    "30m",
    "15m",
    "1d"
]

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
    "AUDJPY": "AUDJPY=X"
}

CRYPTO = {"BTCUSD", "ETHUSD"}

FX_MARKETS = {
    "EURUSD", "GBPUSD", "USDJPY",
    "USDCHF", "USDCAD", "AUDUSD",
    "NZDUSD", "EURGBP", "EURJPY",
    "GBPJPY", "AUDJPY"
}

# =========================================================
# STATE MANAGEMENT
# =========================================================

def default_state():
    return {
        "trades": [],
        "seen": [],
        "outbox": [],
        "last_report_date": "",
        "daily_stats": {},
        "scan_count": 0,
        "data_failures": 0,
        "telegram_failures": 0
    }


def load_state():

    if not os.path.exists(STATE_FILE):
        return default_state()

    try:
        with open(STATE_FILE, "r") as file:
            state = json.load(file)

        base = default_state()
        base.update(state)

        return base

    except Exception as error:
        print("STATE LOAD ERROR:", error)
        return default_state()


def save_state(state):

    temp = STATE_FILE + ".tmp"

    with open(temp, "w") as file:
        json.dump(
            state,
            file,
            indent=2,
            default=str
        )

    os.replace(temp, STATE_FILE)


# =========================================================
# TIME AND IDENTIFIERS
# =========================================================

def now_bangladesh():
    return datetime.now(TZ)


def utc_now():
    return datetime.now(timezone.utc)


def make_trade_id(symbol, timeframe, signal_time, direction):

    raw = (
        f"{symbol}|{timeframe}|"
        f"{signal_time}|{direction}"
    )

    return hashlib.sha256(
        raw.encode()
    ).hexdigest()[:16].upper()


def make_event_id(trade_id, event_type):

    raw = f"{trade_id}|{event_type}"

    return hashlib.sha256(
        raw.encode()
    ).hexdigest()[:20]


# =========================================================
# MARKET SESSION FILTER
# Approximate session filter.
# =========================================================

def market_allowed(symbol):

    now = utc_now()

    weekday = now.weekday()

    if symbol in CRYPTO:
        return True

    # FX: approximate Sunday 22:00 UTC to Friday 22:00 UTC
    if symbol in FX_MARKETS:

        if weekday == 5:
            return False

        if weekday == 6 and now.hour < 22:
            return False

        if weekday == 4 and now.hour >= 22:
            return False

        return True

    # Traditional markets: weekday only
    return weekday < 5


# =========================================================
# DATA DOWNLOAD
# =========================================================

def download_data(ticker, period="60d", interval="15m"):

    try:

        data = yf.download(
            ticker,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=False
        )

        if data is None or data.empty:
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close"
            }
        )

        required = [
            "open", "high", "low", "close"
        ]

        if not all(c in data.columns for c in required):
            return None

        data = data[required].copy()

        for col in required:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        data = data.dropna()

        if data.empty:
            return None

        data = data.sort_index()

        if data.index.tz is None:
            data.index = data.index.tz_localize("UTC")

        else:
            data.index = data.index.tz_convert("UTC")

        data = data[
            ~data.index.duplicated(keep="last")
        ]

        return data

    except Exception as error:

        print("DOWNLOAD ERROR:", ticker, error)
        return None


# =========================================================
# CLOSED CANDLES ONLY
# =========================================================

def keep_closed_candles(data, minutes):

    if data is None or data.empty:
        return None

    now = pd.Timestamp.now(tz="UTC")

    close_time = (
        data.index +
        pd.Timedelta(minutes=minutes)
    )

    result = data.loc[
        close_time <= now
    ].copy()

    return result


def build_timeframes(data, ticker):

    frames = {}

    if data is None or data.empty:
        return frames

    closed_15m = keep_closed_candles(data, 15)

    if closed_15m is None or closed_15m.empty:
        return frames

    frames["15m"] = closed_15m

    rules = {
        "30m": ("30min", 30),
        "1h": ("1h", 60),
        "2h": ("2h", 120),
        "4h": ("4h", 240)
    }

    for tf, (rule, minutes) in rules.items():

        resampled = closed_15m.resample(
            rule,
            label="left",
            closed="left",
            origin="start_day"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna()

        frames[tf] = keep_closed_candles(
            resampled,
            minutes
        )

    daily = download_data(
        ticker,
        period="2y",
        interval="1d"
    )

    if daily is not None and not daily.empty:

        now = pd.Timestamp.now(tz="UTC")

        # Exclude current unfinished daily candle
        if daily.index[-1].date() >= now.date():
            daily = daily.iloc[:-1]

        frames["1d"] = daily

    return frames


# =========================================================
# DATA FRESHNESS
# =========================================================

def data_is_fresh(data, timeframe, symbol):

    if data is None or data.empty:
        return False

    last_time = data.index[-1]

    if last_time.tz is None:
        last_time = last_time.tz_localize("UTC")

    age_hours = (
        pd.Timestamp.now(tz="UTC") - last_time
    ).total_seconds() / 3600

    limits = {
        "15m": 1.0,
        "30m": 1.5,
        "1h": 2.5,
        "2h": 4.5,
        "4h": 8.5,
        "1d": 48.0
    }

    limit = limits.get(timeframe, 3.0)

    if symbol in CRYPTO:
        limit = max(limit, 1.0)

    return age_hours <= limit


# =========================================================
# CANDLE CONVERSION
# =========================================================

def convert_candles(data):

    result = []

    for timestamp, row in data.iterrows():

        result.append({
            "time": timestamp.isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"])
        })

    return result


# =========================================================
# RVI CALCULATION
# Main Length 8 / Signal Length 4
# =========================================================

def weighted_4(values):

    result = [None] * len(values)

    for i in range(3, len(values)):

        window = values[i - 3:i + 1]

        if any(v is None for v in window):
            continue

        result[i] = (
            values[i]
            + 2 * values[i - 1]
            + 2 * values[i - 2]
            + values[i - 3]
        ) / 6.0

    return result


def calculate_rvi(candles):

    numerator = [
        c["close"] - c["open"]
        for c in candles
    ]

    denominator = [
        c["high"] - c["low"]
        for c in candles
    ]

    smooth_num = weighted_4(numerator)
    smooth_den = weighted_4(denominator)

    main = [None] * len(candles)

    for i in range(len(candles)):

        start = i - RVI_LENGTH + 1

        if start < 0:
            continue

        n = smooth_num[start:i + 1]
        d = smooth_den[start:i + 1]

        if any(v is None for v in n + d):
            continue

        denominator_sum = sum(d)

        if denominator_sum == 0:
            continue

        main[i] = sum(n) / denominator_sum

    signal = weighted_4(main)

    return main, signal


# =========================================================
# RVI SIGNAL
# Signal LINE determines the zone.
# Last fully closed candle only.
# =========================================================

def detect_signal(candles, symbol, timeframe):

    if len(candles) < 25:
        return None

    main, signal = calculate_rvi(candles)

    if len(main) < 2:
        return None

    pm = main[-2]
    cm = main[-1]

    ps = signal[-2]
    cs = signal[-1]

    if None in (pm, cm, ps, cs):
        return None

    direction = None

    if pm <= ps and cm > cs:

        if BUY_LOW <= cs <= BUY_HIGH:
            direction = "BUY"

    elif pm >= ps and cm < cs:

        if SELL_LOW <= cs <= SELL_HIGH:
            direction = "SELL"

    if direction is None:
        return None

    candle = candles[-1]

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "entry_reference": float(candle["close"]),
        "rvi_main": float(cm),
        "rvi_signal": float(cs),
        "signal_time": candle["time"],
        "status": "PENDING"
    }


# =========================================================
# CONFIRMED SWINGS - 3 LEFT + 3 RIGHT
# =========================================================

def find_confirmed_swings(candles):

    highs = []
    lows = []

    for i in range(
        SWING_LEFT,
        len(candles) - SWING_RIGHT
    ):

        high = float(candles[i]["high"])
        low = float(candles[i]["low"])

        left_highs = [
            float(candles[j]["high"])
            for j in range(i - SWING_LEFT, i)
        ]

        right_highs = [
            float(candles[j]["high"])
            for j in range(i + 1, i + SWING_RIGHT + 1)
        ]

        left_lows = [
            float(candles[j]["low"])
            for j in range(i - SWING_LEFT, i)
        ]

        right_lows = [
            float(candles[j]["low"])
            for j in range(i + 1, i + SWING_RIGHT + 1)
        ]

        if high > max(left_highs) and high > max(right_highs):
            highs.append(high)

        if low < min(left_lows) and low < min(right_lows):
            lows.append(low)

    return highs, lows


# =========================================================
# TRADE LEVELS - 1:3 RR
# =========================================================

def calculate_levels(signal, candles):

    highs, lows = find_confirmed_swings(candles)

    entry = float(signal["entry_reference"])

    if signal["direction"] == "BUY":

        if not lows:
            return None

        sl = lows[-1]

        if sl >= entry:
            return None

        risk = entry - sl
        tp = entry + risk * RISK_REWARD

    else:

        if not highs:
            return None

        sl = highs[-1]

        if sl <= entry:
            return None

        risk = sl - entry
        tp = entry - risk * RISK_REWARD

    trade = dict(signal)

    trade.update({
        "trade_id": make_trade_id(
            signal["symbol"],
            signal["timeframe"],
            signal["signal_time"],
            signal["direction"]
        ),
        "entry": round(entry, 8),
        "sl": round(sl, 8),
        "tp": round(tp, 8),
        "stop_loss": round(sl, 8),
        "take_profit": round(tp, 8),
        "risk_distance": round(risk, 8),
        "risk_reward": RISK_REWARD,
        "status": "ACTIVE",
        "entry_time": now_bangladesh().isoformat(),
        "telegram_delivery_status": "PENDING",
        "result_delivery_status": "NOT_REQUIRED"
    })

    return trade


# =========================================================
# TELEGRAM MESSAGE FORMAT
# =========================================================

def signal_message(trade):

    return (
        "<b>PK BOT V9 - NEW SIGNAL</b>\n\n"
        f"Trade ID: <code>{trade['trade_id']}</code>\n"
        f"Market: {trade['symbol']}\n"
        f"Direction: {trade['direction']}\n"
        f"Timeframe: {trade['timeframe']}\n\n"
        f"Entry: <code>{trade['entry']}</code>\n"
        f"SL: <code>{trade['sl']}</code>\n"
        f"TP: <code>{trade['tp']}</code>\n"
        "Risk Reward: 1:3\n\n"
        f"RVI Main: {trade['rvi_main']:.4f}\n"
        f"RVI Signal: {trade['rvi_signal']:.4f}\n"
        f"Signal Time: {trade['signal_time']}\n"
        f"Bangladesh Time: {now_bangladesh().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        "SL: Confirmed Swing (3L + 3R)\n"
        "Chart: Heiken Ashi / Visual Drawings"
    )


def result_message(trade):

    return (
        "<b>PK BOT V9 - TRADE RESULT</b>\n\n"
        f"Trade ID: <code>{trade['trade_id']}</code>\n"
        f"Market: {trade['symbol']}\n"
        f"Direction: {trade['direction']}\n"
        f"Timeframe: {trade['timeframe']}\n\n"
        f"Entry: {trade['entry']}\n"
        f"SL: {trade['sl']}\n"
        f"TP: {trade['tp']}\n"
        f"Result: {trade['result']}\n"
        f"Realized R: {trade['realized_r']:+.1f}R\n"
        f"Entry Time: {trade['entry_time']}\n"
        f"Exit Time: {trade['exit_time']}\n"
        f"Runtime: {trade['runtime']}"
    )


# =========================================================
# OUTBOX QUEUE
# =========================================================

def queue_event(
    state,
    trade_id,
    event_type,
    message,
    chart_path=None
):

    event_id = make_event_id(
        trade_id,
        event_type
    )

    existing = [
        item["event_id"]
        for item in state["outbox"]
    ]

    if event_id in existing:
        return

    event = create_delivery_event(
        event_id=event_id,
        trade_id=trade_id,
        event_type=event_type,
        message=message,
        chart_path=chart_path
    )

    state["outbox"].append(event)

    save_state(state)


def process_outbox(state):

    for event in state["outbox"]:

        if event.get("status") == "SENT":
            continue

        if not should_retry(event):
            continue

        # Persist before attempting delivery
        event["status"] = "SENDING"
        save_state(state)

        try:

            updated = deliver_event(event)

            event.update(updated)

            trade = next(
                (
                    t for t in state["trades"]
                    if t.get("trade_id") == event.get("trade_id")
                ),
                None
            )

            if trade is not None:

                update_trade_delivery(
                    trade,
                    event
                )

            if event.get("status") == "FAILED":

                state["telegram_failures"] += 1

                print(
                    "TELEGRAM DELIVERY FAILED:",
                    event["event_id"],
                    event.get("last_error")
                )

            else:

                print(
                    "TELEGRAM DELIVERY SUCCESS:",
                    event["event_id"],
                    event.get("message_id")
                )

        except Exception as error:

            event["status"] = "FAILED"
            event["last_error"] = str(error)

            print(
                "OUTBOX ERROR:",
                event["event_id"],
                error
            )

        save_state(state)


# =========================================================
# TRADE MONITOR
# =========================================================

def runtime_text(start, end):

    try:

        a = datetime.fromisoformat(start)
        b = datetime.fromisoformat(end)

        seconds = max(
            0,
            int((b - a).total_seconds())
        )

        days, seconds = divmod(seconds, 86400)
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)

        return (
            f"{days}d {hours}h "
            f"{minutes}m {seconds}s"
        )

    except Exception:
        return "Unavailable"


def monitor_trade(trade, candle):

    if trade.get("status") != "ACTIVE":
        return False

    high = float(candle["high"])
    low = float(candle["low"])

    if trade["direction"] == "BUY":

        sl_hit = low <= trade["sl"]
        tp_hit = high >= trade["tp"]

    else:

        sl_hit = high >= trade["sl"]
        tp_hit = low <= trade["tp"]

    if not sl_hit and not tp_hit:
        return False

    now = now_bangladesh()

    trade["exit_time"] = now.isoformat()

    if sl_hit and tp_hit:

        trade["status"] = "AMBIGUOUS"
        trade["result"] = "AMBIGUOUS"
        trade["realized_r"] = 0.0

    elif sl_hit:

        trade["status"] = "SL_HIT"
        trade["result"] = "LOSS"
        trade["realized_r"] = -1.0

    else:

        trade["status"] = "TP_HIT"
        trade["result"] = "WIN"
        trade["realized_r"] = 3.0

    trade["runtime"] = runtime_text(
        trade["entry_time"],
        trade["exit_time"]
    )

    trade["result_delivery_status"] = "PENDING"

    return True


# =========================================================
# PROCESS ONE MARKET
# =========================================================

def process_market(symbol, ticker, state):

    print("SCANNING:", symbol)

    if not market_allowed(symbol):

        print("MARKET CLOSED:", symbol)
        return

    data = download_data(
        ticker,
        "60d",
        "15m"
    )

    if data is None:

        state["data_failures"] += 1

        print("NO DATA:", symbol)
        return

    frames = build_timeframes(
        data,
        ticker
    )

    state["scan_count"] += 1

    # Monitor active trades on their own timeframe
    for trade in state["trades"]:

        if (
            trade.get("status") != "ACTIVE"
            or trade.get("symbol") != symbol
        ):
            continue

        tf = trade.get("timeframe")
        frame = frames.get(tf)

        if frame is None or frame.empty:
            continue

        candle_time = frame.index[-1].isoformat()

        if trade.get("last_monitor_candle") == candle_time:
            continue

        candle = convert_candles(frame.tail(1))[0]

        changed = monitor_trade(
            trade,
            candle
        )

        trade["last_monitor_candle"] = candle_time

        if changed:

            queue_event(
                state,
                trade["trade_id"],
                "RESULT",
                result_message(trade)
            )

    # Higher timeframe priority
    for timeframe in TIMEFRAMES:

        frame = frames.get(timeframe)

        if frame is None or frame.empty:
            continue

        if not data_is_fresh(
            frame,
            timeframe,
            symbol
        ):
            print("STALE DATA:", symbol, timeframe)
            continue

        minimum = 25 if timeframe != "1d" else 25

        if len(frame) < minimum:
            continue

        candles = convert_candles(frame)

        signal = detect_signal(
            candles,
            symbol,
            timeframe
        )

        if signal is None:
            continue

        signal_key = (
            f"{symbol}|{timeframe}|"
            f"{signal['signal_time']}|"
            f"{signal['direction']}"
        )

        if signal_key in state["seen"]:
            continue

        trade = calculate_levels(
            signal,
            candles
        )

        if trade is None:

            print(
                "NO VALID CONFIRMED SWING:",
                signal_key
            )
            continue

        trade["signal_key"] = signal_key

        chart_path = None

        try:

            chart_path = generate_signal_chart(
                frame,
                trade
            )

        except Exception as error:

            print("CHART ERROR:", error)

        # Record trade and event before delivery
        state["trades"].append(trade)
        state["seen"].append(signal_key)

        queue_event(
            state,
            trade["trade_id"],
            "SIGNAL",
            signal_message(trade),
            chart_path
        )

        save_state(state)

        print(
            "NEW SIGNAL QUEUED:",
            trade["trade_id"],
            symbol,
            timeframe,
            signal["direction"]
        )

        # One highest-priority signal per market per scan
        break


# =========================================================
# DAILY REPORT
# =========================================================

def daily_report(state):

    now = now_bangladesh()

    today = now.strftime("%Y-%m-%d")

    if state.get("last_report_date") == today:
        return

    # Run once during the first available scan after midnight
    if now.hour != 0:
        return

    trades = state["trades"]

    today_trades = [
        t for t in trades
        if (
            str(t.get("entry_time", "")).startswith(today)
            or str(t.get("exit_time", "")).startswith(today)
            or t.get("status") == "ACTIVE"
        )
    ]

    wins = sum(
        t.get("status") == "TP_HIT"
        for t in today_trades
    )

    losses = sum(
        t.get("status") == "SL_HIT"
        for t in today_trades
    )

    ambiguous = sum(
        t.get("status") == "AMBIGUOUS"
        for t in today_trades
    )

    active = sum(
        t.get("status") == "ACTIVE"
        for t in today_trades
    )

    completed = wins + losses

    win_rate = (
        wins / completed * 100
        if completed else 0
    )

    net_r = sum(
        float(t.get("realized_r", 0))
        for t in today_trades
        if t.get("status") in ("TP_HIT", "SL_HIT")
    )

    details = []

    for trade in today_trades[-25:]:

        details.append(
            f"{trade['symbol']} "
            f"{trade['timeframe']} "
            f"{trade['direction']} "
            f"{trade['status']} "
            f"({trade.get('realized_r', 0):+.1f}R)"
        )

    detail_text = (
        "\n".join(details)
        if details else "No trades"
    )

    message = (
        "<b>PK BOT V9 - DAILY REPORT</b>\n\n"
        f"Date: {today}\n"
        f"Scans: {state['scan_count']}\n"
        f"Trades: {len(today_trades)}\n"
        f"WIN: {wins} | LOSS: {losses}\n"
        f"AMBIGUOUS: {ambiguous}\n"
        f"ACTIVE: {active}\n"
        f"Win Rate: {win_rate:.2f}%\n"
        f"Net R: {net_r:+.1f}R\n"
        f"Data Failures: {state['data_failures']}\n"
        f"Telegram Failures: {state['telegram_failures']}\n\n"
        f"<b>Trade Details</b>\n{detail_text}"
    )

    report_id = "DAILY-" + today

    queue_event(
        state,
        report_id,
        "DAILY_REPORT",
        message
    )

    state["last_report_date"] = today

    save_state(state)


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 50)
    print(BOT_NAME, "STARTED")
    print("Time:", now_bangladesh().isoformat())
    print("Markets:", len(MARKETS))
    print("Timeframe Priority:", TIMEFRAMES)
    print("RVI: 8 / Signal: 4")
    print("RR: 1:3")
    print("Swing: 3 Left + 3 Right")
    print("=" * 50)

    state = load_state()

    # Recover and retry pending Telegram deliveries
    process_outbox(state)

    for symbol, ticker in MARKETS.items():

        try:

            process_market(
                symbol,
                ticker,
                state
            )

            save_state(state)

        except Exception as error:

            print(
                "MARKET PROCESS ERROR:",
                symbol,
                str(error)
            )

            traceback.print_exc()

            save_state(state)

    try:

        daily_report(state)

    except Exception as error:

        print("DAILY REPORT ERROR:", error)

    # Deliver newly queued signals/results/reports
    process_outbox(state)

    save_state(state)

    print("=" * 50)
    print("SCAN COUNT:", state["scan_count"])
    print("TOTAL TRADES:", len(state["trades"]))
    print("PENDING OUTBOX:", sum(
        item.get("status") != "SENT"
        for item in state["outbox"]
    ))
    print(BOT_NAME, "FINISHED")
    print("=" * 50)


if __name__ == "__main__":
    main()
