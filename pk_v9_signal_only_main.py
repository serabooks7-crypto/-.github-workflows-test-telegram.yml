
import json
import os
import pandas as pd
import yfinance as yf

from pk_v9_indicators import calculate_rvi
from pk_v9_telegram import send_signal
from pk_v9_chart import create_chart
from pk_v9_config import TIMEFRAMES


BOT_NAME = "PK BOT V9"
STATE_FILE = "pk_v9_state.json"
BD_TZ = "Asia/Dhaka"

# RVI SIGNAL LINE ZONES
BUY_LOW = -0.750
BUY_HIGH = -0.350
SELL_LOW = 0.350
SELL_HIGH = 0.750

# SWING SETTINGS
SWING_LEFT = 3
SWING_RIGHT = 3
SWING_LOOKBACK = 100

# RISK REWARD
RISK_REWARD = 3.0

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
}


# =====================================================
# TIMEZONE
# =====================================================

def normalize_timezone(data):
    if data is None or data.empty:
        return data

    result = data.copy()

    if not isinstance(result.index, pd.DatetimeIndex):
        result.index = pd.to_datetime(result.index)

    if result.index.tz is None:
        # Yahoo intraday data normally carries timezone.
        # Naive timestamps are treated as UTC.
        result.index = result.index.tz_localize("UTC")

    result.index = result.index.tz_convert(BD_TZ)

    result = result[~result.index.duplicated(keep="last")]
    result = result.sort_index()

    return result


# =====================================================
# STATE MANAGEMENT
# =====================================================

def load_state():
    try:
        with open(STATE_FILE, "r") as file:
            state = json.load(file)

            if not isinstance(state, dict):
                state = {}

    except (FileNotFoundError, json.JSONDecodeError):
        state = {}

    if not isinstance(state.get("seen"), list):
        state["seen"] = []

    if not isinstance(state.get("trades"), list):
        state["trades"] = []

    return state


def save_state(state):
    temp_file = STATE_FILE + ".tmp"

    with open(temp_file, "w") as file:
        json.dump(state, file, indent=2)

    os.replace(temp_file, STATE_FILE)


# =====================================================
# DATA DOWNLOAD
# =====================================================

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
            print("NO DATA:", ticker, interval)
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data.columns = [
            str(column).lower()
            for column in data.columns
        ]

        required = ["open", "high", "low", "close"]

        if not all(column in data.columns for column in required):
            print("MISSING COLUMNS:", ticker, data.columns)
            return None

        result = data[required].dropna()
        result = normalize_timezone(result)

        print(
            "DATA OK:",
            ticker,
            interval,
            "Candles:",
            len(result),
            "| TIMEZONE: Asia/Dhaka"
        )

        return result

    except Exception as error:
        print("DOWNLOAD ERROR:", ticker, error)
        return None


# =====================================================
# TIMEFRAME BUILDING - BANGLADESH TIME
# =====================================================

def build_timeframes(ticker):
    base = download_data(ticker, "15m", "60d")

    if base is None or len(base) < 100:
        print("INSUFFICIENT BASE DATA:", ticker)
        return {}

    frames = {"15m": base}

    # Yahoo 15m timestamps are treated as candle opening times.
    # All resampling boundaries use Bangladesh local midnight.
    resample_rules = {
        "30m": "30min",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
        "1d": "1D"
    }

    for timeframe, rule in resample_rules.items():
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

            print(
                "TIMEFRAME BUILT:",
                ticker,
                timeframe,
                "| Candles:",
                len(aggregated),
                "| TZ: BST"
            )

        except Exception as error:
            print(
                "RESAMPLE ERROR:",
                ticker,
                timeframe,
                str(error)
            )

    return frames


# =====================================================
# CONFIRMED SWING DETECTION
# =====================================================

def find_latest_swing(frame, direction, entry=None):
    if frame is None:
        return None

    if len(frame) < SWING_LEFT + SWING_RIGHT + 1:
        return None

    history = frame.tail(SWING_LOOKBACK)

    highs = history["high"].astype(float).tolist()
    lows = history["low"].astype(float).tolist()

    total = len(history)
    start = total - SWING_RIGHT - 1

    for i in range(start, SWING_LEFT - 1, -1):
        left_start = i - SWING_LEFT
        left_end = i

        right_start = i + 1
        right_end = i + SWING_RIGHT + 1

        left_highs = highs[left_start:left_end]
        right_highs = highs[right_start:right_end]

        left_lows = lows[left_start:left_end]
        right_lows = lows[right_start:right_end]

        if direction == "BUY":
            pivot = lows[i]

            is_swing_low = (
                pivot <= min(left_lows)
                and pivot <= min(right_lows)
                and (
                    pivot < min(left_lows)
                    or pivot < min(right_lows)
                )
            )

            if not is_swing_low:
                continue

            if entry is not None and pivot >= entry:
                continue

            print("CONFIRMED SWING LOW:", pivot)
            return float(pivot)

        elif direction == "SELL":
            pivot = highs[i]

            is_swing_high = (
                pivot >= max(left_highs)
                and pivot >= max(right_highs)
                and (
                    pivot > max(left_highs)
                    or pivot > max(right_highs)
                )
            )

            if not is_swing_high:
                continue

            if entry is not None and pivot <= entry:
                continue

            print("CONFIRMED SWING HIGH:", pivot)
            return float(pivot)

    print("NO VALID CONFIRMED SWING:", direction, "| Entry:", entry)
    return None


# =====================================================
# TRADE LEVEL CALCULATION
# =====================================================

def calculate_trade_levels(frame, direction):
    if frame is None or len(frame) < 10:
        return None

    entry = float(frame["close"].iloc[-1])

    swing = find_latest_swing(frame, direction, entry)

    if swing is None:
        print("SL REJECTED: NO VALID SWING", direction, "| Entry:", entry)
        return None

    if direction == "BUY":
        stop_loss = swing

        if stop_loss >= entry:
            return None

        risk = entry - stop_loss
        take_profit = entry + risk * RISK_REWARD

    elif direction == "SELL":
        stop_loss = swing

        if stop_loss <= entry:
            return None

        risk = stop_loss - entry
        take_profit = entry - risk * RISK_REWARD

    else:
        return None

    if risk <= 0:
        return None

    print(
        "TRADE LEVELS CONFIRMED:",
        direction,
        "| Entry:", entry,
        "| SL:", stop_loss,
        "| TP:", take_profit,
        "| RR: 1:3"
    )

    return {
        "entry": entry,
        "sl": stop_loss,
        "tp": take_profit,
        "risk": risk,
        "rr": "1:3"
    }


# =====================================================
# RVI SIGNAL SCANNER
# =====================================================

def scan_signal(frame, symbol, timeframe):
    if frame is None or len(frame) < 30:
        print("INSUFFICIENT CANDLES:", symbol, timeframe)
        return None

    # Exclude latest potentially unfinished candle.
    closed = frame.iloc[:-1].copy()

    if len(closed) < 30:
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
            length=8,
            signal_length=4
        )

    except Exception as error:
        print("RVI CALCULATION ERROR:", symbol, timeframe, error)
        return None

    main = rvi["main"]
    signal = rvi["signal"]

    if len(main) < 2 or len(signal) < 2:
        return None

    previous_main = main[-2]
    current_main = main[-1]

    previous_signal = signal[-2]
    current_signal = signal[-1]

    if any(
        value is None
        for value in (
            previous_main,
            current_main,
            previous_signal,
            current_signal
        )
    ):
        return None

    previous_main = float(previous_main)
    current_main = float(current_main)

    previous_signal = float(previous_signal)
    current_signal = float(current_signal)

    # ZONE CHECK: SIGNAL LINE
    buy_zone = BUY_LOW <= current_signal <= BUY_HIGH
    sell_zone = SELL_LOW <= current_signal <= SELL_HIGH

    # CROSSOVER: MAIN AND SIGNAL
    buy_cross = (
        previous_main <= previous_signal
        and current_main > current_signal
    )

    sell_cross = (
        previous_main >= previous_signal
        and current_main < current_signal
    )

    buy_setup = buy_zone and buy_cross
    sell_setup = sell_zone and sell_cross

    print(
        "DIAGNOSTIC:",
        symbol,
        timeframe,
        "| Main:", round(current_main, 5),
        "| Signal:", round(current_signal, 5),
        "| BUY Zone:", buy_zone,
        "| BUY Cross:", buy_cross,
        "| SELL Zone:", sell_zone,
        "| SELL Cross:", sell_cross
    )

    direction = None

    if buy_setup:
        direction = "BUY"
    elif sell_setup:
        direction = "SELL"

    if direction is None:
        return None

    levels = calculate_trade_levels(closed, direction)

    if levels is None:
        print("SIGNAL REJECTED: INVALID SWING SL", symbol, timeframe, direction)
        return None

    signal_time = closed.index[-1].strftime("%Y-%m-%d %H:%M:%S %Z")

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "rvi_main": current_main,
        "rvi_signal": current_signal,
        "signal_time": signal_time,
        **levels
    }


# =====================================================
# MAIN BOT
# =====================================================

def main():
    print(BOT_NAME, "STARTED")
    print("TIMEZONE: BANGLADESH STANDARD TIME (UTC+6)")
    print("TIMEFRAMES:", TIMEFRAMES)

    print("RVI BUY ZONE:", BUY_LOW, "TO", BUY_HIGH)
    print("RVI SELL ZONE:", SELL_LOW, "TO", SELL_HIGH)

    print("RVI ZONE SOURCE: SIGNAL LINE")
    print("CROSSOVER SOURCE: MAIN / SIGNAL")
    print("SWING: CONFIRMED 3 LEFT / 3 RIGHT")
    print("RISK REWARD: 1:3")
    print("DRAWING ENGINE: VISUAL ONLY")

    state = load_state()
    seen = set(state["seen"])

    total = 0
    errors = 0

    for symbol, ticker in TICKERS.items():
        print("\n========== SCANNING:", symbol, "==========")

        try:
            frames = build_timeframes(ticker)

            if not frames:
                continue

            for timeframe in TIMEFRAMES:
                frame = frames.get(timeframe)

                if frame is None:
                    continue

                result = scan_signal(frame, symbol, timeframe)

                if result is None:
                    continue

                key = "|".join([
                    result["symbol"],
                    result["timeframe"],
                    result["direction"],
                    result["signal_time"]
                ])

                if key in seen:
                    print("DUPLICATE SKIPPED:", key)
                    continue

                # Drawing uses the same closed candles,
                # but cannot modify the signal result.
                closed_for_chart = frame.iloc[:-1].copy()

                chart_path = None

                try:
                    chart_path = create_chart(
                        closed_for_chart,
                        result
                    )

                    if chart_path:
                        print("CHART CREATED:", chart_path)
                    else:
                        print("CHART NOT CREATED: TEXT FALLBACK")

                except Exception as chart_error:
                    print("DRAWING ENGINE ERROR:", str(chart_error))

                try:
                    sent = send_signal(result, chart_path)

                except Exception as telegram_error:
                    sent = False
                    print("TELEGRAM ERROR:", str(telegram_error))

                if sent:
                    seen.add(key)
                    state["seen"] = sorted(seen)[-2000:]
                    save_state(state)

                    total += 1

                    print(
                        "TELEGRAM SENT:",
                        symbol,
                        timeframe,
                        result["direction"]
                    )

                else:
                    print(
                        "TELEGRAM NOT CONFIRMED:",
                        symbol,
                        timeframe
                    )

        except Exception as error:
            errors += 1
            print("ERROR:", symbol, str(error))

    print("\n========== FINAL SUMMARY ==========")
    print("Signals sent:", total)
    print("Errors:", errors)
    print(BOT_NAME, "FINISHED")


if __name__ == "__main__":
    main()
