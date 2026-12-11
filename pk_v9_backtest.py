
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

from pk_v9_signal_engine import generate_signal
from pk_v9_swing import calculate_trade_levels
from pk_v9_monitor import monitor_trade

TEST_DAYS = 7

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

TIMEFRAMES = {
    "15m": ("15m", 1),
    "30m": ("30min", 2),
    "1h": ("1h", 4),
    "2h": ("2h", 8),
    "4h": ("4h", 16),
}


def download(ticker, interval, period):
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower)

    required = ["open", "high", "low", "close"]
    if not all(col in df.columns for col in required):
        return None

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    return df.dropna(subset=required).sort_index()


def closed_15m(df, now):
    if df is None:
        return None

    return df[df.index + pd.Timedelta(minutes=15) <= now]


def make_frames(df, daily, now):
    frames = {}

    if df is not None:
        frames["15m"] = df

        for tf, (rule, expected) in TIMEFRAMES.items():
            if tf == "15m":
                continue

            grouped = df.resample(
                rule, label="left", closed="left"
            ).agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum"
                if "volume" in df.columns else "last"
            })

            counts = df["close"].resample(
                rule, label="left", closed="left"
            ).count()

            grouped = grouped[counts == expected]
            grouped = grouped[
                grouped.index + pd.Timedelta(rule) <= now
            ]

            frames[tf] = grouped.dropna(
                subset=["open", "high", "low", "close"]
            )

    if daily is not None and len(daily) > 1:
        # Conservative: exclude the latest daily candle.
        frames["1d"] = daily.iloc[:-1]

    return frames


def convert_candles(df):
    candles = []

    for timestamp, row in df.iterrows():
        candles.append({
            "time": timestamp.isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        })

    return candles


def test_timeframe(symbol, timeframe, candles, cutoff):
    results = []

    if len(candles) < 30:
        return results

    for i in range(20, len(candles) - 1):

        signal_time = pd.Timestamp(candles[i]["time"])

        if signal_time < cutoff:
            continue

        # Engine removes the last candle.
        # Therefore the next candle is supplied as a placeholder.
        signal = generate_signal(
            candles[:i + 2],
            symbol,
            timeframe
        )

        if signal is None:
            continue

        levels = calculate_trade_levels(
            signal,
            candles[:i + 1]
        )

        if levels is None:
            continue

        trade = levels.copy()

        # Entry is at signal candle close.
        # Outcome checking starts from the next candle.
        for future_candle in candles[i + 1:]:
            trade = monitor_trade(trade, future_candle)

            if trade["status"] != "ACTIVE":
                break

        results.append({
            "market": symbol,
            "timeframe": timeframe,
            "direction": trade["direction"],
            "signal_time": signal_time.isoformat(),
            "entry": trade["entry"],
            "stop_loss": trade["stop_loss"],
            "take_profit": trade["take_profit"],
            "status": trade["status"],
            "R": trade.get("realized_r", 0),
        })

    return results


def main():
    now = pd.Timestamp(datetime.now(timezone.utc))
    cutoff = now - pd.Timedelta(days=TEST_DAYS)

    all_results = []

    print("PK BOT V9 BACKTEST STARTED")
    print("Test period:", TEST_DAYS, "days")

    for symbol, ticker in TICKERS.items():
        print("Testing:", symbol)

        try:
            raw = download(ticker, "15m", "60d")
            daily = download(ticker, "1d", "2y")

            if raw is None:
                print("No intraday data:", symbol)
                continue

            raw = closed_15m(raw, now)
            frames = make_frames(raw, daily, now)

            for timeframe, frame in frames.items():
                candles = convert_candles(frame)

                results = test_timeframe(
                    symbol,
                    timeframe,
                    candles,
                    cutoff
                )

                all_results.extend(results)

        except Exception as error:
            print("ERROR:", symbol, str(error))

    columns = [
        "market", "timeframe", "direction", "signal_time",
        "entry", "stop_loss", "take_profit", "status", "R"
    ]

    result_df = pd.DataFrame(all_results, columns=columns)
    result_df.to_csv("pk_v9_backtest_results.csv", index=False)

    print("\n========== BACKTEST SUMMARY ==========")
    print("Total trades:", len(result_df))

    if not result_df.empty:
        wins = (result_df["status"] == "TP_HIT").sum()
        losses = (result_df["status"] == "SL_HIT").sum()
        ambiguous = (result_df["status"] == "AMBIGUOUS").sum()
        active = (result_df["status"] == "ACTIVE").sum()

        decided = wins + losses
        win_rate = (wins / decided * 100) if decided else 0

        gross_profit = result_df.loc[
            result_df["R"] > 0, "R"
        ].sum()

        gross_loss = abs(result_df.loc[
            result_df["R"] < 0, "R"
        ].sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss else 0
        )

        print("BUY:", (result_df["direction"] == "BUY").sum())
        print("SELL:", (result_df["direction"] == "SELL").sum())
        print("TP:", wins)
        print("SL:", losses)
        print("AMBIGUOUS:", ambiguous)
        print("ACTIVE:", active)
        print("Win Rate:", round(win_rate, 2), "%")
        print("Profit Factor:", round(profit_factor, 2))
        print("Net R:", round(result_df["R"].sum(), 2))

        print("\n--- MARKET / TIMEFRAME BREAKDOWN ---")

        summary = result_df.groupby(
            ["market", "timeframe"]
        ).agg(
            trades=("status", "count"),
            wins=("status", lambda x: (x == "TP_HIT").sum()),
            losses=("status", lambda x: (x == "SL_HIT").sum()),
            net_R=("R", "sum")
        )

        print(summary.to_string())

    print("\nCSV SAVED: pk_v9_backtest_results.csv")
    print("PK BOT V9 BACKTEST FINISHED")


if __name__ == "__main__":
    main()
