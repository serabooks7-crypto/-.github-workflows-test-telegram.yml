
import json
import os
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from pk_v9_config import MARKETS, TIMEFRAMES, STATE_FILE
from pk_v9_signal_engine import generate_signal
from pk_v9_swing import calculate_trade_levels
from pk_v9_monitor import monitor_trade
from pk_v9_chart import generate_signal_chart
from pk_v9_telegram import send_message, send_signal, send_result

TZ = ZoneInfo("Asia/Dhaka")

# Yahoo Finance ticker mapping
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
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "trades": [],
        "seen": [],
        "last_report_date": ""
    }

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)

def download_candles(ticker):
    df = yf.download(
        ticker,
        period="60d",
        interval="15m",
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
        "Close": "close",
        "Volume": "volume"
    })

    required = ["open", "high", "low", "close"]
    df = df[required].dropna()

    if len(df) < 100:
        return None

    # Exclude the latest potentially incomplete candle
    df = df.iloc[:-1]

    return df

def make_timeframes(df):
    result = {}

    result["15m"] = df.copy()

    for tf, rule in {
        "30m": "30min",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h"
    }.items():
        candles = df.resample(
            rule,
            label="right",
            closed="right"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna()

        # Exclude potentially incomplete last bucket
        if len(candles) > 1:
            candles = candles.iloc[:-1]

        result[tf] = candles

    daily = yf.download(
        TICKERS_CURRENT,
        period="2y",
        interval="1d",
        progress=False,
        auto_adjust=False
    )

    if not daily.empty:
        if isinstance(daily.columns, pd.MultiIndex):
            daily.columns = daily.columns.get_level_values(0)

        daily = daily.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close"
        })

        daily = daily[["open", "high", "low", "close"]].dropna()

        if len(daily) > 1:
            daily = daily.iloc[:-1]

        result["1d"] = daily

    return result

def convert_candles(df):
    candles = []

    for timestamp, row in df.iterrows():
        candles.append({
            "time": str(timestamp),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"])
        })

    return candles

def process_market(symbol, ticker, state):
    global TICKERS_CURRENT
    TICKERS_CURRENT = ticker

    print("Scanning:", symbol)

    df = download_candles(ticker)

    if df is None:
        print("No intraday data:", symbol)
        return

    frames = make_timeframes(df)

    for timeframe in TIMEFRAMES:
        if timeframe not in frames:
            continue

        frame = frames[timeframe]

        if len(frame) < 30:
            continue

        candles = convert_candles(frame)

        # Signal engine expects the last item to be unfinished.
        # Duplicate placeholder preserves the latest closed candle.
        signal = generate_signal(
            candles + [candles[-1]],
            symbol,
            timeframe
        )

        # Monitor existing trades
        for trade in state["trades"]:
            if (
                trade.get("status") == "ACTIVE"
                and trade.get("symbol") == symbol
                and trade.get("timeframe") == timeframe
            ):
                updated = monitor_trade(trade, candles[-1])

                if updated["status"] != trade["status"]:
                    updated["result_time"] = datetime.now(TZ).isoformat()
                    send_result(updated)
                    trade.update(updated)

        if not signal:
            continue

        signal_key = (
            f"{symbol}_{timeframe}_"
            f"{signal.get('signal_time')}_{signal['direction']}"
        )

        if signal_key in state["seen"]:
            continue

        trade = calculate_trade_levels(signal, candles)

        if not trade:
            continue

        trade["signal_id"] = signal_key

        chart = generate_signal_chart(candles, trade)

        send_signal(trade, chart)

        state["trades"].append(trade)
        state["seen"].append(signal_key)

        print("SIGNAL SENT:", signal_key)

def daily_report(state):
    now = datetime.now(TZ)
    today = now.strftime("%Y-%m-%d")

    if now.hour != 0 or state.get("last_report_date") == today:
        return

    trades = state["trades"]

    wins = sum(t.get("status") == "TP_HIT" for t in trades)
    losses = sum(t.get("status") == "SL_HIT" for t in trades)
    active = sum(t.get("status") == "ACTIVE" for t in trades)
    ambiguous = sum(t.get("status") == "AMBIGUOUS" for t in trades)

    completed = wins + losses
    win_rate = wins / completed * 100 if completed else 0

    message = (
        "PK BOT V9 - DAILY REPORT\n"
        f"Date: {today}\n"
        f"Total trades: {len(trades)}\n"
        f"TP: {wins} | SL: {losses}\n"
        f"Active: {active} | Ambiguous: {ambiguous}\n"
        f"Win rate: {win_rate:.2f}%\n"
        f"Net R: {(wins * 4) - losses:+.1f}R"
    )

    send_message(message)
    state["last_report_date"] = today

def main():
    print("PK BOT V9 STARTED")

    state = load_state()

    for symbol in MARKETS:
        ticker = TICKERS.get(symbol)

        if not ticker:
            continue

        try:
            process_market(symbol, ticker, state)
            save_state(state)

        except Exception as error:
            print("ERROR:", symbol, str(error))
            traceback.print_exc()

    daily_report(state)
    save_state(state)

    print("PK BOT V9 FINISHED")

if __name__ == "__main__":
    main()
