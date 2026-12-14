
import pandas as pd
import yfinance as yf

TEST_DAYS = 180
TICKER = "GC=F"
MARKET = "XAUUSD"

TIMEFRAMES = {
    "1h": "1h",
    "2h": "2h",
    "4h": "4h"
}

BUY_LOW = -0.750
BUY_HIGH = -0.350
SELL_LOW = 0.350
SELL_HIGH = 0.750

RVI_LENGTH = 8
RR = 3.0
SWING_LEFT = 3
SWING_RIGHT = 3

TRADE_FILE = "pk_v9_backtest_trades.csv"
SUMMARY_FILE = "pk_v9_backtest_summary.csv"


def weighted_4(values):
    result = [None] * len(values)

    for i in range(3, len(values)):
        window = values[i-3:i+1]

        if any(v is None for v in window):
            continue

        result[i] = (
            values[i] +
            2 * values[i-1] +
            2 * values[i-2] +
            values[i-3]
        ) / 6.0

    return result


def calculate_rvi(candles):
    numerator = [
        c["close"] - c["open"] for c in candles
    ]

    denominator = [
        c["high"] - c["low"] for c in candles
    ]

    smooth_num = weighted_4(numerator)
    smooth_den = weighted_4(denominator)

    main = [None] * len(candles)

    for i in range(len(candles)):
        start = i - RVI_LENGTH + 1

        if start < 0:
            continue

        n = smooth_num[start:i+1]
        d = smooth_den[start:i+1]

        if any(v is None for v in n + d):
            continue

        total = sum(d)

        if total == 0:
            continue

        main[i] = sum(n) / total

    return main, weighted_4(main)


def download_data():
    print("Downloading XAUUSD proxy:", TICKER)

    data = yf.download(
        TICKER,
        period="1y",
        interval="1h",
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if data is None or data.empty:
        raise RuntimeError("No historical data received")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [str(c).lower() for c in data.columns]

    data = data[["open", "high", "low", "close"]].dropna()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert("UTC")

    cutoff = (
        pd.Timestamp.now(tz="UTC") -
        pd.Timedelta(days=TEST_DAYS)
    )

    data = data[data.index >= cutoff].copy()

    if len(data) > 1:
        data = data.iloc[:-1]

    if len(data) < 100:
        raise RuntimeError("Insufficient historical data")

    print("Candles:", len(data))
    print("From:", data.index[0])
    print("To:", data.index[-1])

    return data


def build_frames(base):
    frames = {"1h": base.copy()}

    for tf, rule in [("2h", "2h"), ("4h", "4h")]:
        frames[tf] = base.resample(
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

        if len(frames[tf]) > 1:
            frames[tf] = frames[tf].iloc[:-1]

    return frames


def find_swing(frame, direction, entry, index):
    start = max(0, index - 100)
    history = frame.iloc[start:index+1]

    highs = history["high"].tolist()
    lows = history["low"].tolist()

    total = len(history)

    for i in range(
        total - SWING_RIGHT - 1,
        SWING_LEFT - 1,
        -1
    ):
        left_low = lows[i-SWING_LEFT:i]
        right_low = lows[i+1:i+SWING_RIGHT+1]

        left_high = highs[i-SWING_LEFT:i]
        right_high = highs[i+1:i+SWING_RIGHT+1]

        if direction == "BUY":
            pivot = lows[i]

            valid = (
                pivot <= min(left_low) and
                pivot <= min(right_low) and
                (
                    pivot < min(left_low) or
                    pivot < min(right_low)
                )
            )

            if valid and pivot < entry:
                return float(pivot)

        else:
            pivot = highs[i]

            valid = (
                pivot >= max(left_high) and
                pivot >= max(right_high) and
                (
                    pivot > max(left_high) or
                    pivot > max(right_high)
                )
            )

            if valid and pivot > entry:
                return float(pivot)

    return None


def simulate(frame, entry_index, direction, entry, sl):
    if direction == "BUY":
        risk = entry - sl
        tp = entry + RR * risk
    else:
        risk = sl - entry
        tp = entry - RR * risk

    if risk <= 0:
        return None

    for j in range(entry_index, len(frame)):
        candle = frame.iloc[j]

        o = float(candle["open"])
        h = float(candle["high"])
        l = float(candle["low"])

        if direction == "BUY":
            if o <= sl:
                return "LOSS", -1.0, o, frame.index[j]

            if o >= tp:
                return "WIN", RR, tp, frame.index[j]

            hit_sl = l <= sl
            hit_tp = h >= tp

        else:
            if o >= sl:
                return "LOSS", -1.0, o, frame.index[j]

            if o <= tp:
                return "WIN", RR, tp, frame.index[j]

            hit_sl = h >= sl
            hit_tp = l <= tp

        if hit_sl:
            return "LOSS", -1.0, sl, frame.index[j]

        if hit_tp:
            return "WIN", RR, tp, frame.index[j]

    return "OPEN", 0.0, None, None


def backtest(frame, timeframe):
    candles = [
        {
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close)
        }
        for r in frame.itertuples()
    ]

    main, signal = calculate_rvi(candles)

    trades = []

    for i in range(1, len(frame)-1):
        pm, cm = main[i-1], main[i]
        ps, cs = signal[i-1], signal[i]

        if None in (pm, cm, ps, cs):
            continue

        direction = None

        if (
            BUY_LOW <= cs <= BUY_HIGH and
            pm <= ps and cm > cs
        ):
            direction = "BUY"

        elif (
            SELL_LOW <= cs <= SELL_HIGH and
            pm >= ps and cm < cs
        ):
            direction = "SELL"

        if direction is None:
            continue

        entry_index = i + 1
        entry = float(frame["open"].iloc[entry_index])

        sl = find_swing(frame, direction, entry, i)

        if sl is None:
            continue

        outcome = simulate(
            frame,
            entry_index,
            direction,
            entry,
            sl
        )

        if outcome is None:
            continue

        result, r_value, exit_price, exit_time = outcome

        risk = abs(entry - sl)

        tp = (
            entry + RR * risk
            if direction == "BUY"
            else entry - RR * risk
        )

        trades.append({
            "market": MARKET,
            "ticker": TICKER,
            "timeframe": timeframe,
            "direction": direction,
            "signal_time": str(frame.index[i]),
            "entry_time": str(frame.index[entry_index]),
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rvi_main": cm,
            "rvi_signal": cs,
            "result": result,
            "exit": exit_price,
            "exit_time": str(exit_time) if exit_time is not None else "",
            "R": r_value
        })

    return trades


def statistics(trades, timeframe):
    df = pd.DataFrame(trades)

    if df.empty:
        return {
            "timeframe": timeframe,
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "open": 0,
            "win_rate": 0,
            "profit_factor": 0,
            "net_R": 0,
            "max_drawdown_R": 0,
            "max_consecutive_losses": 0
        }

    closed = df[df["result"].isin(["WIN", "LOSS"])]

    wins = int((closed["result"] == "WIN").sum())
    losses = int((closed["result"] == "LOSS").sum())
    total = len(closed)

    profit = float(closed.loc[closed["R"] > 0, "R"].sum())
    loss = abs(float(closed.loc[closed["R"] < 0, "R"].sum()))

    pf = profit / loss if loss else (float("inf") if profit else 0)

    equity = closed["R"].cumsum()
    drawdown = equity.cummax() - equity

    streak = 0
    max_streak = 0

    for result in closed["result"]:
        if result == "LOSS":
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    return {
        "timeframe": timeframe,
        "trades": total,
        "wins": wins,
        "losses": losses,
        "open": int((df["result"] == "OPEN").sum()),
        "win_rate": round(wins / total * 100, 2) if total else 0,
        "profit_factor": round(pf, 3) if pf != float("inf") else "INF",
        "net_R": round(float(closed["R"].sum()), 2),
        "max_drawdown_R": round(float(drawdown.max()), 2),
        "max_consecutive_losses": max_streak
    }


def main():
    print("PK BOT V9 SMART BACKTEST STARTED")

    base = download_data()
    frames = build_frames(base)

    all_trades = []
    summaries = []

    for timeframe in TIMEFRAMES:
        print("\nTESTING:", timeframe)

        trades = backtest(frames[timeframe], timeframe)
        all_trades.extend(trades)

        summary = statistics(trades, timeframe)
        summaries.append(summary)

        print(summary)

    pd.DataFrame(all_trades).to_csv(TRADE_FILE, index=False)
    pd.DataFrame(summaries).to_csv(SUMMARY_FILE, index=False)

    print("\nTRADES:", len(all_trades))
    print("SAVED:", TRADE_FILE)
    print("SAVED:", SUMMARY_FILE)
    print("BACKTEST FINISHED")


if __name__ == "__main__":
    main()
