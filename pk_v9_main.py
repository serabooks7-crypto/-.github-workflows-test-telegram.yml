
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
    temp_file = STATE_FILE + ".tmp"

    with open(temp_file, "w") as f:
        json.dump(state, f, indent=2, default=str)

    os.replace(temp_file, STATE_FILE)


def download_data(ticker, period, interval):
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False,
        threads=False
    )

    if df is None or df.empty:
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

    if not all(col in df.columns for col in required):
        return None

    df = df[required].dropna()
    df = df.sort_index()

    return df if not df.empty else None


def keep_closed_candles(df, minutes):
    if df is None or df.empty:
        return df

    now = (
        pd.Timestamp.now(tz=df.index.tz)
        if df.index.tz is not None
        else pd.Timestamp.now()
    )

    candle_close_time = (
        df.index + pd.Timedelta(minutes=minutes)
    )

    return df.loc[candle_close_time <= now].copy()


def make_timeframes(df, ticker):
    result = {}

    # 15-minute closed candles
    closed_15m = keep_closed_candles(df, 15)

    if closed_15m is not None and not closed_15m.empty:
        result["15m"] = closed_15m

        # Higher timeframes from 15m data
        intervals = {
            "30m": (30, "30min"),
            "1h": (60, "1h"),
            "2h": (120, "2h"),
            "4h": (240, "4h")
        }

        for timeframe, (minutes, rule) in intervals.items():

            candles = closed_15m.resample(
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

            result[timeframe] = keep_closed_candles(
                candles, minutes
            )

    # Daily data: exclude today's unfinished daily candle
    daily = download_data(ticker, "2y", "1d")

    if daily is not None and not daily.empty:

        now = (
            pd.Timestamp.now(tz=daily.index.tz)
            if daily.index.tz is not None
            else pd.Timestamp.now()
        )

        if daily.index[-1].date() >= now.date():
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
    print(f"Scanning: {symbol}")

    df = download_data(ticker, "60d", "15m")

    if df is None:
        print(f"NO DATA: {symbol}")
        return

    frames = make_timeframes(df, ticker)

    for timeframe in TIMEFRAMES:

        frame = frames.get(timeframe)

        if frame is None or frame.empty:
            print(f"NO CLOSED DATA: {symbol} {timeframe}")
            continue

        candles = convert_candles(frame)

        # Monitor existing trades first
        for trade in state["trades"]:

            if (
                trade.get("status") == "ACTIVE"
                and trade.get("symbol") == symbol
                and trade.get("timeframe") == timeframe
            ):
                updated = monitor_trade(
                    trade,
                    candles[-1]
                )

                if updated["status"] != trade["status"]:
                    updated["result_time"] = (
                        datetime.now(TZ).isoformat()
                    )

                    send_result(updated)
                    trade.update(updated)

                    print(
                        "TRADE RESULT:",
                        symbol,
                        timeframe,
                        updated["status"]
                    )

        if len(candles) < 30:
            print(f"INSUFFICIENT CANDLES: {symbol} {timeframe}")
            continue

        # Signal engine excludes the final placeholder.
        # Therefore the latest confirmed closed candle is used.
        signal = generate_signal(
            candles + [candles[-1]],
            symbol,
            timeframe
        )

        if not signal:
            continue

        signal_key = (
            f"{symbol}_{timeframe}_"
            f"{signal.get('signal_time')}_"
            f"{signal['direction']}"
        )

        if signal_key in state["seen"]:
            continue

        trade = calculate_trade_levels(
            signal,
            candles
        )

        if not trade:
            print("NO VALID SWING:", signal_key)
            continue

        trade["signal_id"] = signal_key

        try:
            chart = generate_signal_chart(
                candles,
                trade
            )
        except Exception as error:
            print("CHART ERROR:", str(error))
            chart = None

        # Send Telegram signal before recording it as sent
        send_signal(trade, chart)

        state["trades"].append(trade)
        state["seen"].append(signal_key)

        print("SIGNAL SENT:", signal_key)


def daily_report(state):
    now = datetime.now(TZ)
    today = now.strftime("%Y-%m-%d")

    if now.hour != 0:
        return

    if state.get("last_report_date") == today:
        return

    trades = state["trades"]

    wins = sum(
        t.get("status") == "TP_HIT"
        for t in trades
    )

    losses = sum(
        t.get("status") == "SL_HIT"
        for t in trades
    )

    active = sum(
        t.get("status") == "ACTIVE"
        for t in trades
    )

    ambiguous = sum(
        t.get("status") == "AMBIGUOUS"
        for t in trades
    )

    completed = wins + losses

    win_rate = (
        wins / completed * 100
        if completed else 0
    )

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
    print("Scan interval: 5 minutes")
    print("Candle rule: CLOSED CANDLES ONLY")

    state = load_state()

    for symbol, ticker in TICKERS.items():

        if symbol not in MARKETS:
            continue

        try:
            process_market(
                symbol,
                ticker,
                state
            )

            save_state(state)

        except Exception as error:
            print(
                f"ERROR: {symbol}: {str(error)}"
            )
            traceback.print_exc()

    try:
        daily_report(state)
    except Exception as error:
        print("DAILY REPORT ERROR:", str(error))

    save_state(state)

    print("PK BOT V9 FINISHED")


if __name__ == "__main__":
    main()
