
import time
import pandas as pd
import yfinance as yf

from pk_v9_indicators import calculate_rvi
from pk_v9_telegram import send_message
from pk_v9_config import TIMEFRAMES

BOT_NAME = "PK BOT V9 SIGNAL ONLY"

BUY_LOW = -0.600
BUY_HIGH = -0.400
SELL_LOW = 0.400
SELL_HIGH = 0.600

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

INTERVALS = {
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "2h": "60m",
    "4h": "60m",
    "1d": "1d",
}

sent_signals = set()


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
            return None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data.columns = [str(c).lower() for c in data.columns]

        required = ["open", "high", "low", "close"]
        if not all(c in data.columns for c in required):
            return None

        data = data[required].dropna()
        return data

    except Exception as error:
        print("DOWNLOAD ERROR:", ticker, error)
        return None


def build_timeframes(ticker):
    base = download_data(ticker, "15m", "60d")

    if base is None or len(base) < 100:
        return {}

    frames = {"15m": base}

    for tf, rule in {
        "30m": "30min",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
    }.items():
        frames[tf] = base.resample(
            rule, label="right", closed="right"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        }).dropna()

    daily = download_data(ticker, "1d", "2y")
    if daily is not None:
        frames["1d"] = daily

    return frames


def scan_signal(frame, symbol, timeframe):
    if frame is None or len(frame) < 30:
        return None

    # Ignore the currently forming candle.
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

    rvi = calculate_rvi(candles)

    main = rvi["main"]
    signal = rvi["signal"]

    if len(main) < 2 or len(signal) < 2:
        return None

    previous_main = float(main[-2])
    current_main = float(main[-1])
    previous_signal = float(signal[-2])
    current_signal = float(signal[-1])

    direction = None

    if (
        BUY_LOW <= current_main <= BUY_HIGH
        and previous_main <= previous_signal
        and current_main > current_signal
    ):
        direction = "BUY"

    elif (
        SELL_LOW <= current_main <= SELL_HIGH
        and previous_main >= previous_signal
        and current_main < current_signal
    ):
        direction = "SELL"

    if direction is None:
        return None

    signal_time = str(closed.index[-1])

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "rvi_main": current_main,
        "rvi_signal": current_signal,
        "signal_time": signal_time,
    }


def main():
    print(BOT_NAME, "STARTED")

    total = 0

    for symbol, ticker in TICKERS.items():
        print("Scanning:", symbol)

        frames = build_timeframes(ticker)

        for timeframe in TIMEFRAMES:
            frame = frames.get(timeframe)

            if frame is None:
                continue

            result = scan_signal(frame, symbol, timeframe)

            if result is None:
                continue

            key = (
                result["symbol"],
                result["timeframe"],
                result["direction"],
                result["signal_time"]
            )

            if key in sent_signals:
                continue

            message = (
                f"PK BOT V9\n\n"
                f"Market: {result['symbol']}\n"
                f"Timeframe: {result['timeframe']}\n"
                f"Signal: {result['direction']}\n"
                f"RVI Main: {result['rvi_main']:.4f}\n"
                f"RVI Signal: {result['rvi_signal']:.4f}\n"
                f"Candle: {result['signal_time']}"
            )

            send_message(message)
            sent_signals.add(key)
            total += 1

    print("Signals sent:", total)
    print(BOT_NAME, "FINISHED")


if __name__ == "__main__":
    main()
