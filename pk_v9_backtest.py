
import pandas as pd

from pk_v9_config import TIMEFRAMES
from pk_v9_signal_only_main import (
    TICKERS,
    build_timeframes,
    scan_signal
)

TEST_DAYS = 7
OUTPUT_FILE = "pk_v9_backtest_results.csv"


def main():
    print("PK BOT V9 SIGNAL-ONLY BACKTEST STARTED")

    results = []

    for symbol, ticker in TICKERS.items():
        print("Testing:", symbol)

        try:
            frames = build_timeframes(ticker)

            for timeframe in TIMEFRAMES:
                frame = frames.get(timeframe)

                if frame is None or len(frame) < 30:
                    continue

                frame = frame.copy()

                if frame.index.tz is None:
                    frame.index = frame.index.tz_localize("UTC")
                else:
                    frame.index = frame.index.tz_convert("UTC")

                cutoff = (
                    pd.Timestamp.now(tz="UTC")
                    - pd.Timedelta(days=TEST_DAYS)
                )

                start = max(30, len(frame) - 500)

                for i in range(start, len(frame)):
                    historical = frame.iloc[:i + 2]

                    signal = scan_signal(
                        historical,
                        symbol,
                        timeframe
                    )

                    if signal is None:
                        continue

                    signal_time = pd.Timestamp(
                        signal["signal_time"]
                    )

                    if signal_time < cutoff:
                        continue

                    results.append({
                        "market": symbol,
                        "timeframe": timeframe,
                        "direction": signal["direction"],
                        "signal_time": signal["signal_time"],
                        "rvi_main": signal["rvi_main"],
                        "rvi_signal": signal["rvi_signal"]
                    })

        except Exception as error:
            print("ERROR:", symbol, str(error))

    columns = [
        "market",
        "timeframe",
        "direction",
        "signal_time",
        "rvi_main",
        "rvi_signal"
    ]

    df = pd.DataFrame(results, columns=columns)
    df = df.drop_duplicates()

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nBACKTEST SUMMARY")
    print("Total signals:", len(df))

    if not df.empty:
        print("BUY:", (df["direction"] == "BUY").sum())
        print("SELL:", (df["direction"] == "SELL").sum())

    print("CSV SAVED:", OUTPUT_FILE)
    print("BACKTEST FINISHED")


if __name__ == "__main__":
    main()
