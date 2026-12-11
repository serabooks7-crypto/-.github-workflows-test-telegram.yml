
import json
import os
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from pk_v9_config import MARKETS, TIMEFRAMES
from pk_v9_indicators import calculate_rvi, check_rvi_crossover
from pk_v9_telegram import send_message

TZ = ZoneInfo("Asia/Dhaka")

BUY_ZONE_LOW = -0.600
BUY_ZONE_HIGH = -0.400
SELL_ZONE_LOW = 0.400
SELL_ZONE_HIGH = 0.600

STATE_FILE = "pk_v9_state.json"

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


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as file:
                state = json.load(file)
                if "seen" not in state:
                    state["seen"] = []
                return state
        except Exception:
            pass

    return {"seen": []}


def save_state(state):
    with open(STATE_FILE, "w") as file:
        json.dump(state, file, indent=2, default=str)


def download_data(ticker, interval="15m", period="60d"):
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False
    )

    if df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close"
    })

    required = ["open", "high", "low", "close"]

    if not all(column in df.columns for column in required):
        return None

    return df[required].dropna()


def build_timeframes(ticker):
    base = download_data(ticker, "15m", "60d")

    if base is None or len(base) < 100:
        return {}

    # Exclude the latest potentially incomplete 15m candle.
    base = base.iloc[:-1]

    frames = {"15m": base.copy()}

    rules = {
        "30m": "30min",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h"
    }

    for timeframe, rule in rules.items():
        frame = base.resample(
            rule,
            label="right",
            closed="right"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna()

        # Exclude the latest resampled bucket conservatively.
        if len(frame) > 1:
            frame = frame.iloc[:-1]

        frames[timeframe] = frame

    daily = download_data(ticker, "1d", "2y")

    if daily is not None and len(daily) > 1:
        # Exclude the latest potentially incomplete daily candle.
        frames["1d"] = daily.iloc[:-1]

    return frames


def scan_signal(frame, symbol, timeframe):
    if frame is None or len(frame) < 30:
        return None

    candles = []

    for timestamp, row in frame.iterrows():
        candles.append({
            "time": str(timestamp),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"])
        })

    rvi = calculate_rvi(candles)
    main = rvi["main"]
    signal = rvi["signal"]

    crossover = check_rvi_crossover(main, signal)

    if crossover is None:
        return None

    current_main = main[-1]
    current_signal = signal[-1]

    if current_main is None or current_signal is None:
        return None

    if crossover == "BUY":
        if not (BUY_ZONE_LOW <= current_main <= BUY_ZONE_HIGH):
            return None

    elif crossover == "SELL":
        if not (SELL_ZONE_LOW <= current_main <= SELL_ZONE_HIGH):
            return None

    else:
        return None

    candle = candles[-1]

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": crossover,
        "rvi_main": current_main,
        "rvi_signal": current_signal,
        "signal_time": candle["time"]
    }


def send_trade_signal(signal):
    direction = signal["direction"]

    message = (
        "PK BOT V9 - RVI CROSSOVER\n\n"
        f"Signal: {direction}\n"
        f"Market: {signal['symbol']}\n"
        f"Timeframe: {signal['timeframe']}\n"
        f"RVI Main: {signal['rvi_main']:.4f}\n"
        f"RVI Signal: {signal['rvi_signal']:.4f}\n"
        f"Signal Candle: {signal['signal_time']}\n\n"
        "Condition: Zone + Closed Candle Crossover"
    )

    return send_message(message)


def main():
    print("PK BOT V9 SIGNAL-ONLY STARTED")

    state = load_state()
    sent_count = 0

    for symbol, ticker in TICKERS.items():
        print("Scanning:", symbol)

        try:
            frames = build_timeframes(ticker)

            for timeframe in TIMEFRAMES:
                frame = frames.get(timeframe)

                if frame is None:
                    continue

                signal = scan_signal(frame, symbol, timeframe)

                if not signal:
                    continue

                signal_key = (
                    f"{symbol}_{timeframe}_"
                    f"{signal['signal_time']}_{signal['direction']}"
                )

                if signal_key in state["seen"]:
                    continue

                send_trade_signal(signal)

                state["seen"].append(signal_key)
                state["seen"] = state["seen"][-5000:]
                save_state(state)

                sent_count += 1
                print("SIGNAL SENT:", signal_key)

        except Exception as error:
            print("ERROR:", symbol, str(error))
            traceback.print_exc()

    save_state(state)

    print("Signals sent:", sent_count)
    print("PK BOT V9 SIGNAL-ONLY FINISHED")


if __name__ == "__main__":
    main()
