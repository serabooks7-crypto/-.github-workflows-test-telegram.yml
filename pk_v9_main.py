
import os
import json
import hashlib
import traceback
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from pk_v9_chart import generate_signal_chart

from pk_v9_telegram import (
    create_delivery_event,
    deliver_event,
    should_retry,
    update_trade_delivery
)

from pk_v9_report import build_daily_report


# =========================================================
# PK BOT V9 - MASTER ENGINE
# SECTION A: RVI + EMA 70 PRICE FILTER
# SECTION B: EMA 70/220 CROSSOVER
# =========================================================

BOT_NAME = "PK BOT V9"
STATE_FILE = "pk_v9_state.json"
TZ = ZoneInfo("Asia/Dhaka")

RVI_LENGTH = 8
SIGNAL_LENGTH = 4

BUY_LOW = -0.700
BUY_HIGH = -0.350
SELL_LOW = 0.350
SELL_HIGH = 0.700

RVI_PRICE_EMA = 70

EMA_FAST = 70
EMA_SLOW = 220

RISK_REWARD = 3.0

SWING_LEFT = 2
SWING_RIGHT = 2

TIMEFRAMES = ["1d", "4h", "2h", "1h", "30m", "15m"]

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
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)

        base = default_state()

        if isinstance(state, dict):
            base.update(state)

        for key in ("trades", "seen", "outbox"):
            if not isinstance(base.get(key), list):
                base[key] = []

        return base

    except Exception as error:
        print("STATE LOAD ERROR:", error)

        # Do not overwrite a damaged state file automatically.
        raise RuntimeError(
            "State file could not be loaded. "
            "Original state has been preserved."
        ) from error


def save_state(state):

    temp = STATE_FILE + ".tmp"

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(
            state,
            f,
            indent=2,
            default=str,
            ensure_ascii=False
        )

    os.replace(temp, STATE_FILE)


# =========================================================
# TIME AND IDENTIFIERS
# =========================================================

def now_bangladesh():
    return datetime.now(TZ)


def utc_now():
    return datetime.now(timezone.utc)


def make_trade_id(
    symbol,
    timeframe,
    signal_time,
    direction,
    strategy="RVI"
):

    raw = (
        f"{strategy}|{symbol}|{timeframe}|"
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
# =========================================================

def market_allowed(symbol):

    now = utc_now()
    weekday = now.weekday()

    if symbol in CRYPTO:
        return True

    if symbol in FX_MARKETS:

        if weekday == 5:
            return False

        if weekday == 6 and now.hour < 22:
            return False

        if weekday == 4 and now.hour >= 22:
            return False

        return True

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

        data = data.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close"
        })

        required = ["open", "high", "low", "close"]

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

        return data[
            ~data.index.duplicated(keep="last")
        ]

    except Exception as error:

        print(
            "DOWNLOAD ERROR:",
            ticker,
            interval,
            repr(error)
        )

        return None


# =========================================================
# CLOSED CANDLES ONLY
# =========================================================

def keep_closed_candles(data, minutes):

    if data is None or data.empty:
        return None

    now = pd.Timestamp.now(tz="UTC")

    close_time = (
        data.index + pd.Timedelta(minutes=minutes)
    )

    return data.loc[close_time <= now].copy()


def resample_complete_candles(data, rule, source_minutes, target_minutes):

    if data is None or data.empty:
        return None

    # Only source candles that have completely closed.
    data = keep_closed_candles(data, source_minutes)

    if data is None or data.empty:
        return None

    expected_bars = target_minutes // source_minutes

    grouped = data.resample(
        rule,
        label="left",
        closed="left",
        origin="start_day"
    )

    result = grouped.agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last"
    })

    counts = grouped["close"].count()

    # Reject incomplete buckets. This prevents partial
    # candles from being treated as complete timeframes.
    result = result.loc[counts == expected_bars]

    result = result.dropna()

    return keep_closed_candles(
        result,
        target_minutes
    )


def build_timeframes(data_15m, data_1h, ticker):

    frames = {}

    # -----------------------------------------------------
    # 15M AND 30M FROM 15M SOURCE
    # -----------------------------------------------------

    closed_15m = keep_closed_candles(
        data_15m,
        15
    )

    if closed_15m is not None and not closed_15m.empty:

        frames["15m"] = closed_15m

        frames["30m"] = resample_complete_candles(
            closed_15m,
            "30min",
            15,
            30
        )

    # -----------------------------------------------------
    # 1H, 2H AND 4H FROM LONGER 1H HISTORY
    # -----------------------------------------------------

    closed_1h = keep_closed_candles(
        data_1h,
        60
    )

    if closed_1h is not None and not closed_1h.empty:

        frames["1h"] = closed_1h

        frames["2h"] = resample_complete_candles(
            closed_1h,
            "2h",
            60,
            120
        )

        frames["4h"] = resample_complete_candles(
            closed_1h,
            "4h",
            60,
            240
        )

    # -----------------------------------------------------
    # DAILY DATA
    # -----------------------------------------------------

    daily = download_data(
        ticker,
        period="2y",
        interval="1d"
    )

    if daily is not None and not daily.empty:

        frames["1d"] = keep_closed_candles(
            daily,
            1440
        )

    return frames


# =========================================================
# DATA FRESHNESS
# =========================================================

def data_is_fresh(data, timeframe, symbol):

    if data is None or data.empty:
        return False

    last_time = data.index[-1]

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
# EMA CALCULATION
# =========================================================

def calculate_ema(candles, length):

    if candles is None or len(candles) < length:
        return None

    closes = pd.Series(
        [float(c["close"]) for c in candles],
        dtype="float64"
    )

    values = closes.ewm(
        span=length,
        adjust=False,
        min_periods=length
    ).mean()

    return values.tolist()


# =========================================================
# RVI CALCULATION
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
# SECTION A - RVI + EMA 70 PRICE FILTER
# =========================================================

def detect_rvi_signal(candles, symbol, timeframe):

    main, signal = calculate_rvi(candles)

    if len(main) < 2:
        return None, "INSUFFICIENT_RVI_DATA"

    pm, cm = main[-2], main[-1]
    ps, cs = signal[-2], signal[-1]

    if any(v is None for v in (pm, cm, ps, cs)):
        return None, "RVI_VALUES_UNAVAILABLE"

    direction = None

    # BUY: Main crosses upward through Signal.
    if (
        pm < ps
        and cm > cs
        and BUY_LOW <= cm <= BUY_HIGH
    ):
        direction = "BUY"

    # SELL: Main crosses downward through Signal.
    elif (
        pm > ps
        and cm < cs
        and SELL_LOW <= cm <= SELL_HIGH
    ):
        direction = "SELL"

    if direction is None:
        return None, "NO_RVI_CROSSOVER_OR_ZONE"

    ema70_values = calculate_ema(
        candles,
        RVI_PRICE_EMA
    )

    if ema70_values is None:
        return None, "INSUFFICIENT_EMA70_FILTER_DATA"

    current_ema70 = ema70_values[-1]

    if pd.isna(current_ema70):
        return None, "EMA70_FILTER_VALUE_UNAVAILABLE"

    candle = candles[-1]
    current_close = float(candle["close"])

    if direction == "BUY":

        if not current_close > current_ema70:
            return None, "BUY_BLOCKED_CLOSE_NOT_ABOVE_EMA70"

    elif direction == "SELL":

        if not current_close < current_ema70:
            return None, "SELL_BLOCKED_CLOSE_NOT_BELOW_EMA70"

    return {
        "strategy": "RVI",
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "entry_reference": current_close,
        "rvi_main": float(cm),
        "rvi_signal": float(cs),
        "ema70": float(current_ema70),
        "filter_close": current_close,
        "signal_time": candle["time"],
        "crossover_event": "RVI_MAIN_SIGNAL_CROSS",
        "status": "PENDING"
    }, "SIGNAL_FOUND"


# =========================================================
# SECTION B - EMA 70/220 CROSSOVER
# =========================================================

def detect_ema_signal(candles, symbol, timeframe):

    if len(candles) < EMA_SLOW + 1:
        return None, "INSUFFICIENT_EMA_CANDLES"

    ema70 = calculate_ema(candles, EMA_FAST)
    ema220 = calculate_ema(candles, EMA_SLOW)

    if ema70 is None or ema220 is None:
        return None, "EMA_CALCULATION_FAILED"

    previous_fast = ema70[-2]
    current_fast = ema70[-1]

    previous_slow = ema220[-2]
    current_slow = ema220[-1]

    if any(
        pd.isna(v)
        for v in (
            previous_fast,
            current_fast,
            previous_slow,
            current_slow
        )
    ):
        return None, "EMA_VALUES_UNAVAILABLE"

    direction = None

    if (
        previous_fast <= previous_slow
        and current_fast > current_slow
    ):
        direction = "BUY"

    elif (
        previous_fast >= previous_slow
        and current_fast < current_slow
    ):
        direction = "SELL"

    if direction is None:
        return None, "NO_EMA_CROSSOVER"

    candle = candles[-1]

    return {
        "strategy": "EMA",
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "entry_reference": float(candle["close"]),
        "ema70": float(current_fast),
        "ema220": float(current_slow),
        "signal_time": candle["time"],
        "crossover_event": "EMA_70_220_CROSS",
        "status": "PENDING"
    }, "SIGNAL_FOUND"


# =========================================================
# CONFIRMED SWINGS - 2 LEFT + 2 RIGHT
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

        left = candles[i - SWING_LEFT:i]
        right = candles[i + 1:i + SWING_RIGHT + 1]

        if all(
            high > float(c["high"])
            for c in left + right
        ):
            highs.append((i, high))

        if all(
            low < float(c["low"])
            for c in left + right
        ):
            lows.append((i, low))

    return highs, lows


# =========================================================
# TRADE LEVELS - RR 1:3 - TP1 ONLY
# =========================================================

def calculate_levels(signal, candles):

    highs, lows = find_confirmed_swings(candles)

    entry = float(signal["entry_reference"])

    if signal["direction"] == "BUY":

        valid_lows = [
            price for index, price in lows
            if price < entry
        ]

        if not valid_lows:
            return None

        sl = float(valid_lows[-1])

        risk = entry - sl
        tp1 = entry + risk * RISK_REWARD

    elif signal["direction"] == "SELL":

        valid_highs = [
            price for index, price in highs
            if price > entry
        ]

        if not valid_highs:
            return None

        sl = float(valid_highs[-1])

        risk = sl - entry
        tp1 = entry - risk * RISK_REWARD

    else:
        return None

    if risk <= 0:
        return None

    trade = dict(signal)

    trade["trade_id"] = make_trade_id(
        signal["symbol"],
        signal["timeframe"],
        signal["signal_time"],
        signal["direction"],
        signal["strategy"]
    )

    trade.update({
        "entry": round(entry, 8),
        "entry_reference": round(entry, 8),
        "sl": round(sl, 8),
        "stop_loss": round(sl, 8),
        "tp1": round(tp1, 8),
        "tp": round(tp1, 8),
        "take_profit": round(tp1, 8),
        "risk_distance": round(risk, 8),
        "risk_reward": RISK_REWARD,
        "swing_left": SWING_LEFT,
        "swing_right": SWING_RIGHT,
        "status": "ACTIVE",
        "entry_time": now_bangladesh().isoformat(),

        # Critical: do not monitor the signal candle.
        "last_monitor_candle": signal["signal_time"],

        "telegram_delivery_status": "PENDING",
        "result_delivery_status": "NOT_REQUIRED"
    })

    trade.pop("tp2", None)

    return trade


# =========================================================
# TELEGRAM SIGNAL MESSAGE
# =========================================================

def signal_message(trade):

    strategy = trade.get("strategy", "RVI")

    if strategy == "RVI":
        section_name = "SECTION A | RVI"

    elif strategy == "EMA":
        section_name = "SECTION B | EMA 70/220"

    else:
        section_name = strategy

    lines = [
        "<b>PK BOT V9 - NEW SIGNAL</b>",
        "",
        f"<b>{section_name}</b>",
        f"Trade ID: <code>{trade['trade_id']}</code>",
        f"Market: {trade['symbol']}",
        f"Direction: {trade['direction']}",
        f"Timeframe: {trade['timeframe']}",
        "",
        f"Entry: <code>{trade['entry']}</code>",
        f"SL: <code>{trade['sl']}</code>",
        f"TP1: <code>{trade['tp1']}</code>",
        "Risk Reward: 1:3",
        ""
    ]

    if strategy == "RVI":

        lines.extend([
            f"RVI Main: {trade['rvi_main']:.6f}",
            f"RVI Signal: {trade['rvi_signal']:.6f}",
            f"EMA 70: {trade['ema70']:.8f}",
            f"Close: {trade['filter_close']:.8f}",
            "Price Filter: Close above/below EMA 70",
            "Strategy: RVI Main/Signal Crossover",
            ""
        ])

    elif strategy == "EMA":

        lines.extend([
            f"EMA 70: {trade['ema70']:.8f}",
            f"EMA 220: {trade['ema220']:.8f}",
            "Strategy: EMA 70/220 Crossover",
            ""
        ])

    lines.extend([
        f"Signal Time: {trade['signal_time']}",
        (
            "Bangladesh Time: "
            f"{now_bangladesh().strftime('%Y-%m-%d %H:%M:%S')}"
        ),
        "",
        "SL: Confirmed Swing (2L + 2R)",
        "Target: TP1 Only"
    ])

    return "\n".join(lines)


# =========================================================
# TRADE RESULT MESSAGE
# =========================================================

def result_message(trade):

    tp1 = trade.get(
        "tp1",
        trade.get("tp")
    )

    return (
        "<b>PK BOT V9 - TRADE RESULT</b>\n\n"
        f"Strategy: {trade.get('strategy', 'RVI')}\n"
        f"Trade ID: <code>{trade['trade_id']}</code>\n"
        f"Market: {trade['symbol']}\n"
        f"Direction: {trade['direction']}\n"
        f"Timeframe: {trade['timeframe']}\n\n"
        f"Entry: {trade['entry']}\n"
        f"SL: {trade['sl']}\n"
        f"TP1: {tp1}\n"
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

    for item in state["outbox"]:

        if item.get("event_id") == event_id:
            return item

    event = create_delivery_event(
        event_id=event_id,
        trade_id=trade_id,
        event_type=event_type,
        message=message,
        chart_path=chart_path
    )

    state["outbox"].append(event)

    save_state(state)

    return event


def queue_signal_trade(state, trade, chart_path):

    """
    Save the trade, duplicate key and signal event together.
    Prevents a saved trade/seen key without a corresponding
    Telegram event.
    """

    trade_id = trade["trade_id"]

    event_id = make_event_id(
        trade_id,
        "SIGNAL"
    )

    existing = next(
        (
            item for item in state["outbox"]
            if item.get("event_id") == event_id
        ),
        None
    )

    if existing is None:

        event = create_delivery_event(
            event_id=event_id,
            trade_id=trade_id,
            event_type="SIGNAL",
            message=signal_message(trade),
            chart_path=chart_path
        )

    else:
        event = existing

    # Prepare all changes before saving.
    if not any(
        t.get("trade_id") == trade_id
        for t in state["trades"]
    ):
        state["trades"].append(trade)

    signal_key = trade["signal_key"]

    if signal_key not in state["seen"]:
        state["seen"].append(signal_key)

    if existing is None:
        state["outbox"].append(event)

    save_state(state)

    return event


# =========================================================
# OUTBOX RECOVERY
# =========================================================

def recover_outbox(state):

    recovered = 0

    for event in state.get("outbox", []):

        status = str(
            event.get("status", "")
        ).upper()

        # A previous run may have stopped after saving SENDING.
        # It was not confirmed, so it must be retried.
        if status == "SENDING":

            event["status"] = "RETRY"
            event["last_error"] = (
                "Recovered unconfirmed SENDING event."
            )
            event["next_retry_at"] = utc_now().isoformat()

            recovered += 1

    if recovered:
        save_state(state)

        print(
            "OUTBOX RECOVERY:",
            recovered,
            "events moved to RETRY"
        )


# =========================================================
# OUTBOX DELIVERY
# =========================================================

def process_outbox(state):

    for event in state.get("outbox", []):

        status = str(
            event.get("status", "")
        ).upper()

        if (
            status == "SENT"
            and event.get("message_id") is not None
        ):
            continue

        try:
            retry_allowed = should_retry(event)

        except Exception as error:

            print(
                "RETRY CHECK ERROR:",
                event.get("event_id"),
                repr(error)
            )

            retry_allowed = status in (
                "PENDING",
                "RETRY",
                "FAILED"
            )

        if not retry_allowed:
            continue

        event["status"] = "SENDING"
        event["last_attempt_at"] = (
            now_bangladesh().isoformat()
        )

        save_state(state)

        try:

            updated = deliver_event(event)

            # deliver_event may mutate event and return None.
            # If it returns a dictionary, merge its fields.
            if isinstance(updated, dict):

                event.update({
                    key: value
                    for key, value in updated.items()
                    if key not in ("success", "error")
                })

                if updated.get("error"):
                    event["last_error"] = str(
                        updated["error"]
                    )

            confirmed = (
                str(event.get("status", "")).upper() == "SENT"
                and event.get("message_id") is not None
            )

            if not confirmed:

                # Never leave an unconfirmed event as SENT
                # or SENDING.
                event["status"] = "RETRY"

                if not event.get("last_error"):
                    event["last_error"] = (
                        "Telegram delivery not confirmed: "
                        "SENT status and message_id required."
                    )

                event["next_retry_at"] = utc_now().isoformat()

                state["telegram_failures"] += 1

            trade = next(
                (
                    t for t in state["trades"]
                    if t.get("trade_id") == event.get("trade_id")
                ),
                None
            )

            if trade is not None:

                try:
                    update_trade_delivery(trade, event)

                except Exception as error:
                    print(
                        "TRADE DELIVERY UPDATE ERROR:",
                        repr(error)
                    )

            if confirmed:

                print(
                    "TELEGRAM DELIVERY CONFIRMED:",
                    event.get("event_id"),
                    "MESSAGE ID:",
                    event.get("message_id")
                )

            else:

                print(
                    "TELEGRAM DELIVERY NOT CONFIRMED:",
                    event.get("event_id"),
                    "STATUS:",
                    event.get("status"),
                    "ERROR:",
                    event.get("last_error")
                )

        except Exception as error:

            event["status"] = "RETRY"
            event["last_error"] = str(error)
            event["next_retry_at"] = utc_now().isoformat()

            state["telegram_failures"] += 1

            print(
                "TELEGRAM DELIVERY ERROR:",
                event.get("event_id"),
                repr(error)
            )

            traceback.print_exc()

        save_state(state)


# =========================================================
# DAILY REPORT
# =========================================================

def daily_report_event_id(report_date):

    return make_event_id(
        "DAILY-" + report_date,
        "DAILY_REPORT"
    )


def find_daily_report_event(state, report_date):

    event_id = daily_report_event_id(report_date)

    return next(
        (
            event for event in state.get("outbox", [])
            if event.get("event_id") == event_id
        ),
        None
    )


def finalize_daily_report(state):

    sent_dates = []

    for event in state.get("outbox", []):

        if str(
            event.get("event_type", "")
        ).upper() != "DAILY_REPORT":
            continue

        if (
            str(event.get("status", "")).upper() == "SENT"
            and event.get("message_id") is not None
        ):

            report_date = str(
                event.get("trade_id", "")
            ).replace("DAILY-", "", 1)

            if report_date:
                sent_dates.append(report_date)

    if sent_dates:

        latest_date = max(sent_dates)

        if latest_date > str(
            state.get("last_report_date", "")
        ):
            state["last_report_date"] = latest_date


def build_report_message(state, now):

    report_trades = []

    for original in state.get("trades", []):

        trade = dict(original)

        status = str(
            trade.get("status", "")
        ).upper()

        if status == "ACTIVE":
            trade["status"] = "ACTIVE"

        elif status == "TP_HIT":

            trade["status"] = "TP1"

            trade["realized_pnl"] = float(
                trade.get("realized_r", 0)
            )

            trade["tp1"] = trade.get(
                "tp1",
                trade.get("tp")
            )

        elif status == "SL_HIT":

            trade["status"] = "SL"

            trade["realized_pnl"] = float(
                trade.get("realized_r", 0)
            )

        elif status == "AMBIGUOUS":
            trade["status"] = "CLOSED"

        else:
            continue

        report_trades.append(trade)

    report_state = dict(state)
    report_state["trades"] = report_trades

    return build_daily_report(
        report_state,
        now=now
    )


def daily_report(state):

    now = now_bangladesh()
    today = now.strftime("%Y-%m-%d")

    existing = find_daily_report_event(
        state,
        today
    )

    if existing:

        if (
            str(existing.get("status", "")).upper() == "SENT"
            and existing.get("message_id") is not None
        ):

            state["last_report_date"] = today
            save_state(state)

            print(
                "DAILY REPORT ALREADY CONFIRMED:",
                today,
                "MESSAGE ID:",
                existing.get("message_id")
            )

        else:

            print(
                "DAILY REPORT ALREADY QUEUED:",
                today,
                "STATUS:",
                existing.get("status")
            )

        return

    message = build_report_message(
        state,
        now
    )

    report_id = "DAILY-" + today

    queue_event(
        state,
        report_id,
        "DAILY_REPORT",
        message
    )

    print("DAILY REPORT QUEUED:", today)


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

    # Strictly reject the entry/signal candle and older candles.
    signal_time = pd.Timestamp(
        trade["signal_time"]
    )

    candle_time = pd.Timestamp(
        candle["time"]
    )

    if candle_time <= signal_time:
        return False

    high = float(candle["high"])
    low = float(candle["low"])

    tp1 = float(
        trade.get("tp1", trade.get("tp"))
    )

    if trade["direction"] == "BUY":

        sl_hit = low <= float(trade["sl"])
        tp_hit = high >= tp1

    else:

        sl_hit = high >= float(trade["sl"])
        tp_hit = low <= tp1

    if not sl_hit and not tp_hit:
        return False

    now = now_bangladesh()

    trade["exit_time"] = now.isoformat()
    trade["exit_candle_time"] = candle["time"]

    if sl_hit and tp_hit:

        trade["status"] = "AMBIGUOUS"
        trade["result"] = "AMBIGUOUS"
        trade["realized_r"] = 0.0
        trade["exit_price"] = None

    elif sl_hit:

        trade["status"] = "SL_HIT"
        trade["result"] = "LOSS"
        trade["realized_r"] = -1.0
        trade["exit_price"] = trade["sl"]

    else:

        trade["status"] = "TP_HIT"
        trade["result"] = "WIN"
        trade["realized_r"] = RISK_REWARD
        trade["exit_price"] = tp1

    trade["runtime"] = runtime_text(
        trade["entry_time"],
        trade["exit_time"]
    )

    trade["result_delivery_status"] = "PENDING"

    return True


def monitor_existing_trades(symbol, frames, state):

    for trade in state["trades"]:

        if (
            trade.get("status") != "ACTIVE"
            or trade.get("symbol") != symbol
        ):
            continue

        timeframe = trade.get("timeframe")
        frame = frames.get(timeframe)

        if frame is None or frame.empty:
            continue

        signal_time = pd.Timestamp(
            trade["signal_time"]
        )

        last_monitor = trade.get(
            "last_monitor_candle"
        )

        if last_monitor:
            last_monitor_time = pd.Timestamp(last_monitor)
        else:
            # Backward compatibility for existing trades:
            # never evaluate their entry candle.
            last_monitor_time = signal_time
            trade["last_monitor_candle"] = (
                trade["signal_time"]
            )

        new_candles = frame.loc[
            frame.index > last_monitor_time
        ]

        if new_candles.empty:
            continue

        # Process every new closed candle chronologically.
        for timestamp, row in new_candles.iterrows():

            candle = {
                "time": timestamp.isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"])
            }

            changed = monitor_trade(
                trade,
                candle
            )

            trade["last_monitor_candle"] = candle["time"]

            if changed:

                queue_event(
                    state,
                    trade["trade_id"],
                    "RESULT",
                    result_message(trade)
                )

                print(
                    "TRADE RESULT:",
                    trade["trade_id"],
                    trade["result"],
                    "CANDLE:",
                    candle["time"]
                )

                break

        save_state(state)


# =========================================================
# SIGNAL PROCESSING
# =========================================================

def process_strategy_signal(
    strategy,
    signal,
    candles,
    frame,
    symbol,
    timeframe,
    state
):

    signal_key = (
        f"{strategy}|{symbol}|{timeframe}|"
        f"{signal['signal_time']}|"
        f"{signal['direction']}|"
        f"{signal['crossover_event']}"
    )

    if signal_key in state["seen"]:

        print(
            "DUPLICATE BLOCKED:",
            signal_key
        )

        return False

    trade = calculate_levels(
        signal,
        candles
    )

    if trade is None:

        print(
            "NO VALID CONFIRMED SWING:",
            signal_key
        )

        return False

    trade["signal_key"] = signal_key

    chart_path = None

    try:

        chart_path = generate_signal_chart(
            frame,
            trade
        )

    except Exception as error:

        print("CHART ERROR:", repr(error))

    # Save trade, duplicate key and event together.
    queue_signal_trade(
        state,
        trade,
        chart_path
    )

    print(
        "NEW SIGNAL QUEUED:",
        strategy,
        trade["trade_id"],
        symbol,
        timeframe,
        signal["direction"]
    )

    return True


# =========================================================
# PROCESS ONE MARKET
# =========================================================

def process_market(symbol, ticker, state):

    print("SCANNING:", symbol)

    if not market_allowed(symbol):

        print("MARKET CLOSED:", symbol)
        return

    # 15m data: short-term timeframes.
    data_15m = download_data(
        ticker,
        period="60d",
        interval="15m"
    )

    if data_15m is None:

        state["data_failures"] += 1

        print("NO 15M DATA:", symbol)
        return

    # 1h data: longer history for EMA220 and higher TFs.
    data_1h = download_data(
        ticker,
        period="730d",
        interval="1h"
    )

    if data_1h is None:
        print(
            "WARNING: LONG 1H HISTORY UNAVAILABLE:",
            symbol
        )

    frames = build_timeframes(
        data_15m,
        data_1h,
        ticker
    )

    state["scan_count"] += 1

    # -----------------------------------------------------
    # MONITOR EXISTING TRADES FIRST
    # -----------------------------------------------------

    monitor_existing_trades(
        symbol,
        frames,
        state
    )

    # -----------------------------------------------------
    # INDEPENDENT STRATEGY SCANNING
    # -----------------------------------------------------

    completed_strategies = set()

    for timeframe in TIMEFRAMES:

        if len(completed_strategies) == 2:
            break

        frame = frames.get(timeframe)

        if frame is None or frame.empty:
            continue

        if not data_is_fresh(
            frame,
            timeframe,
            symbol
        ):

            print(
                "STALE DATA:",
                symbol,
                timeframe
            )

            continue

        candles = convert_candles(frame)

        # ---------------------------------------------
        # SECTION A - RVI
        # ---------------------------------------------

        if "RVI" not in completed_strategies:

            rvi_signal, rvi_reason = detect_rvi_signal(
                candles,
                symbol,
                timeframe
            )

            print(
                "SECTION A CHECK:",
                symbol,
                timeframe,
                "RVI:",
                rvi_reason
            )

            if rvi_signal is not None:

                created = process_strategy_signal(
                    "RVI",
                    rvi_signal,
                    candles,
                    frame,
                    symbol,
                    timeframe,
                    state
                )

                if created:
                    completed_strategies.add("RVI")

        # ---------------------------------------------
        # SECTION B - EMA 70/220
        # ---------------------------------------------

        if "EMA" not in completed_strategies:

            ema_signal, ema_reason = detect_ema_signal(
                candles,
                symbol,
                timeframe
            )

            print(
                "SECTION B CHECK:",
                symbol,
                timeframe,
                "EMA:",
                ema_reason
            )

            if ema_signal is not None:

                created = process_strategy_signal(
                    "EMA",
                    ema_signal,
                    candles,
                    frame,
                    symbol,
                    timeframe,
                    state
                )

                if created:
                    completed_strategies.add("EMA")

    save_state(state)


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 60)

    print(BOT_NAME, "STARTED")
    print("Time:", now_bangladesh().isoformat())

    print("Markets:", len(MARKETS))
    print("Timeframe Priority:", TIMEFRAMES)

    print("")
    print("SECTION A: RVI STRATEGY")
    print("RVI Length:", RVI_LENGTH)
    print("Signal Length:", SIGNAL_LENGTH)
    print("BUY Zone:", BUY_LOW, "to", BUY_HIGH)
    print("SELL Zone:", SELL_LOW, "to", SELL_HIGH)
    print("PRICE FILTER: CLOSE vs EMA", RVI_PRICE_EMA)
    print("BUY FILTER: CLOSE > EMA 70")
    print("SELL FILTER: CLOSE < EMA 70")
    print("CLOSE = EMA 70: NO SIGNAL")

    print("")
    print("SECTION B: EMA CROSSOVER")
    print("EMA Fast:", EMA_FAST)
    print("EMA Slow:", EMA_SLOW)
    print("BUY: EMA 70 crosses ABOVE EMA 220")
    print("SELL: EMA 70 crosses BELOW EMA 220")
    print("SECTION B FILTER: NONE")

    print("")
    print("STRATEGY INDEPENDENCE: ENABLED")
    print("MAX SIGNALS: ONE PER STRATEGY PER MARKET PER SCAN")

    print("")
    print("RR: 1:3")
    print("Swing: 2 Left + 2 Right")
    print("TP1 Only: ENABLED")

    print("Closed Candles Only: ENABLED")
    print("Complete Resampled Candles Only: ENABLED")
    print("Duplicate Protection: ENABLED")
    print("Entry Candle Monitoring: DISABLED")

    print("Daily Report: AUTO QUEUE ENABLED")
    print("Report Timezone: Asia/Dhaka")

    print("=" * 60)

    state = load_state()

    # Recover interrupted Telegram deliveries.
    recover_outbox(state)

    # Recover previous report confirmation.
    finalize_daily_report(state)
    save_state(state)

    # Queue daily report.
    try:

        daily_report(state)

    except Exception as error:

        print("DAILY REPORT QUEUE ERROR:", repr(error))
        traceback.print_exc()

    # Deliver existing pending events.
    process_outbox(state)

    finalize_daily_report(state)
    save_state(state)

    # Scan all 20 markets.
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
                repr(error)
            )

            traceback.print_exc()
            save_state(state)

    # Deliver new signals and trade results.
    process_outbox(state)

    finalize_daily_report(state)
    save_state(state)

    # Final report.
    print("=" * 60)

    print("SCAN COUNT:", state["scan_count"])
    print("TOTAL TRADES:", len(state["trades"]))

    print(
        "RVI TRADES:",
        sum(
            1 for t in state["trades"]
            if t.get("strategy", "RVI") == "RVI"
        )
    )

    print(
        "EMA TRADES:",
        sum(
            1 for t in state["trades"]
            if t.get("strategy") == "EMA"
        )
    )

    print(
        "ACTIVE TRADES:",
        sum(
            1 for t in state["trades"]
            if t.get("status") == "ACTIVE"
        )
    )

    print(
        "PENDING OUTBOX:",
        sum(
            1 for item in state["outbox"]
            if not (
                str(item.get("status", "")).upper() == "SENT"
                and item.get("message_id") is not None
            )
        )
    )

    print(
        "LAST REPORT DATE:",
        state.get("last_report_date", "")
    )

    print(
        "DATA FAILURES:",
        state["data_failures"]
    )

    print(
        "TELEGRAM FAILURES:",
        state["telegram_failures"]
    )

    print(BOT_NAME, "FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    main()
