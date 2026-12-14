
import pandas as pd
import yfinance as yf

from datetime import datetime, timedelta, timezone

# =====================================================
# PK BOT V9 - INDEPENDENT SMART BACKTEST
# =====================================================

MARKET = "XAUUSD"
TICKER = "GC=F"  # Gold Futures proxy
TEST_DAYS = 180

RVI_LENGTH = 8
SIGNAL_LENGTH = 4

BUY_LOW = -0.750
BUY_HIGH = -0.350
SELL_LOW = 0.350
SELL_HIGH = 0.750

SWING_LEFT = 3
SWING_RIGHT = 3
SWING_LOOKBACK = 100

RR = 3.0
TIMEFRAMES = ["1h", "2h", "4h"]

TRADE_FILE = "pk_v9_backtest_trades.csv"
SUMMARY_FILE = "pk_v9_backtest_summary.csv"

BD_TZ = "Asia/Dhaka"


# =====================================================
# RVI CALCULATION - SAME AS LIVE INDICATOR FILE
# =====================================================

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
        float(c["close"]) - float(c["open"])
        for c in candles
    ]

    denominator = [
        float(c["high"]) - float(c["low"])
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

        den_sum = sum(d)

        if den_sum == 0:
            continue

        main[i] = sum(n) / den_sum

    signal = weighted_4(main)

    return main, signal


# =====================================================
# DATA DOWNLOAD
# =====================================================

def download_data():
    print("DOWNLOADING:", TICKER)
    print("HISTORICAL PERIOD:", TEST_DAYS, "DAYS")

    data = yf.download(
        TICKER,
        period="1y",
        interval="1h",
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if data is None or data.empty:
        raise RuntimeError("Yahoo Finance returned no data.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.columns = [str(c).lower() for c in data.columns]

    required = ["open", "high", "low", "close"]

    if not all(c in data.columns for c in required):
        raise RuntimeError("Required OHLC columns are missing.")

    data = data[required].dropna()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(BD_TZ)
    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    cutoff = (
        pd.Timestamp.now(tz=BD_TZ)
        - pd.Timedelta(days=TEST_DAYS)
    )

    data = data[data.index >= cutoff].copy()

    # Exclude latest potentially unfinished candle.
    if len(data) > 1:
        data = data.iloc[:-1].copy()

    if len(data) < 100:
        raise RuntimeError(
            "Insufficient historical candles: " + str(len(data))
        )

    print("1H CANDLES:", len(data))
    print("DATA START:", data.index[0])
    print("DATA END:", data.index[-1])

    return data


# =====================================================
# BUILD TIMEFRAMES
# =====================================================

def build_timeframes(base):
    frames = {"1h": base.copy()}

    for timeframe, rule in {
        "2h": "2h",
        "4h": "4h"
    }.items():

        frame = base.resample(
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

        # Remove the last potentially incomplete aggregate.
        if len(frame) > 1:
            frame = frame.iloc[:-1].copy()

        frames[timeframe] = frame

    return frames


# =====================================================
# CONFIRMED SWING - SAME LIVE BOT RULE
# =====================================================

def find_latest_swing(frame, direction, entry):
    if frame is None:
        return None

    history = frame.tail(SWING_LOOKBACK)

    highs = history["high"].astype(float).tolist()
    lows = history["low"].astype(float).tolist()

    total = len(history)

    if total < SWING_LEFT + SWING_RIGHT + 1:
        return None

    start = total - SWING_RIGHT - 1

    for i in range(start, SWING_LEFT - 1, -1):

        left_highs = highs[i - SWING_LEFT:i]
        right_highs = highs[i + 1:i + SWING_RIGHT + 1]

        left_lows = lows[i - SWING_LEFT:i]
        right_lows = lows[i + 1:i + SWING_RIGHT + 1]

        if direction == "BUY":
            pivot = lows[i]

            valid = (
                pivot <= min(left_lows)
                and pivot <= min(right_lows)
                and (
                    pivot < min(left_lows)
                    or pivot < min(right_lows)
                )
            )

            if valid and pivot < entry:
                return float(pivot)

        else:
            pivot = highs[i]

            valid = (
                pivot >= max(left_highs)
                and pivot >= max(right_highs)
                and (
                    pivot > max(left_highs)
                    or pivot > max(right_highs)
                )
            )

            if valid and pivot > entry:
                return float(pivot)

    return None


# =====================================================
# SIGNAL DETECTION
# =====================================================

def detect_signal(frame, index, main, signal):
    pm = main[index - 1]
    cm = main[index]

    ps = signal[index - 1]
    cs = signal[index]

    if any(v is None for v in (pm, cm, ps, cs)):
        return None

    buy_zone = BUY_LOW <= cs <= BUY_HIGH
    sell_zone = SELL_LOW <= cs <= SELL_HIGH

    buy_cross = pm <= ps and cm > cs
    sell_cross = pm >= ps and cm < cs

    if buy_zone and buy_cross:
        return "BUY"

    if sell_zone and sell_cross:
        return "SELL"

    return None


# =====================================================
# TRADE OUTCOME SIMULATION
# =====================================================

def simulate_trade(frame, signal_index, direction, swing):
    entry_index = signal_index + 1

    if entry_index >= len(frame):
        return None

    entry = float(frame["open"].iloc[entry_index])

    if direction == "BUY":
        sl = float(swing)

        if sl >= entry:
            return None

        risk = entry - sl
        tp = entry + RR * risk

    else:
        sl = float(swing)

        if sl <= entry:
            return None

        risk = sl - entry
        tp = entry - RR * risk

    for j in range(entry_index, len(frame)):
        candle = frame.iloc[j]

        o = float(candle["open"])
        h = float(candle["high"])
        l = float(candle["low"])

        if direction == "BUY":

            # Stop gap: fill at opening price.
            if o <= sl:
                return {
                    "result": "LOSS",
                    "exit": o,
                    "exit_time": str(frame.index[j]),
                    "R": -1.0
                }

            # Target gap: target is filled at target price.
            if o >= tp:
                return {
                    "result": "WIN",
                    "exit": tp,
                    "exit_time": str(frame.index[j]),
                    "R": RR
                }

            hit_sl = l <= sl
            hit_tp = h >= tp

        else:

            if o >= sl:
                return {
                    "result": "LOSS",
                    "exit": o,
                    "exit_time": str(frame.index[j]),
                    "R": -1.0
                }

            if o <= tp:
                return {
                    "result": "WIN",
                    "exit": tp,
                    "exit_time": str(frame.index[j]),
                    "R": RR
                }

            hit_sl = h >= sl
            hit_tp = l <= tp

        # Conservative rule: SL first if both hit.
        if hit_sl:
            return {
                "result": "LOSS",
                "exit": sl,
                "exit_time": str(frame.index[j]),
                "R": -1.0
            }

        if hit_tp:
            return {
                "result": "WIN",
                "exit": tp,
                "exit_time": str(frame.index[j]),
                "R": RR
            }

    return {
        "result": "OPEN",
        "exit": None,
        "exit_time": None,
        "R": 0.0
    }


# =====================================================
# BACKTEST ONE TIMEFRAME
# =====================================================

def backtest_timeframe(frame, timeframe):
    if frame is None or len(frame) < 50:
        print("INSUFFICIENT:", timeframe)
        return []

    candles = [
        {
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close)
        }
        for row in frame.itertuples()
    ]

    main, signal = calculate_rvi(candles)

    trades = []

    for i in range(1, len(frame) - 1):
        direction = detect_signal(frame, i, main, signal)

        if direction is None:
            continue

        signal_frame = frame.iloc[:i + 1].copy()

        # Entry is the next candle open.
        next_entry = float(frame["open"].iloc[i + 1])

        swing = find_latest_swing(
            signal_frame,
            direction,
            next_entry
        )

        if swing is None:
            continue

        outcome = simulate_trade(
            frame,
            i,
            direction,
            swing
        )

        if outcome is None:
            continue

        entry = float(frame["open"].iloc[i + 1])

        if direction == "BUY":
            sl = swing
            tp = entry + RR * (entry - sl)
        else:
            sl = swing
            tp = entry - RR * (sl - entry)

        trades.append({
            "market": MARKET,
            "ticker": TICKER,
            "timeframe": timeframe,
            "direction": direction,
            "signal_time": str(frame.index[i]),
            "entry_time": str(frame.index[i + 1]),
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "swing": swing,
            "rvi_main": main[i],
            "rvi_signal": signal[i],
            "result": outcome["result"],
            "exit": outcome["exit"],
            "exit_time": outcome["exit_time"],
            "R": outcome["R"]
        })

    return trades


# =====================================================
# PERFORMANCE STATISTICS
# =====================================================

def calculate_stats(trades, timeframe):
    df = pd.DataFrame(trades)

    if df.empty:
        return {
            "timeframe": timeframe,
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "open": 0,
            "win_rate_pct": 0,
            "profit_factor": 0,
            "net_R": 0,
            "max_drawdown_R": 0,
            "max_consecutive_losses": 0
        }

    closed = df[df["result"].isin(["WIN", "LOSS"])].copy()

    wins = int((closed["result"] == "WIN").sum())
    losses = int((closed["result"] == "LOSS").sum())
    open_trades = int((df["result"] == "OPEN").sum())

    total = len(closed)

    gross_profit = float(
        closed.loc[closed["R"] > 0, "R"].sum()
    )

    gross_loss = abs(float(
        closed.loc[closed["R"] < 0, "R"].sum()
    ))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    net_r = float(closed["R"].sum())

    equity = closed["R"].cumsum()
    peak = equity.cummax()
    drawdown = peak - equity

    max_drawdown = float(drawdown.max()) if len(drawdown) else 0.0

    consecutive = 0
    max_consecutive = 0

    for result in closed["result"]:
        if result == "LOSS":
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0

    win_rate = (wins / total * 100) if total else 0.0

    return {
        "timeframe": timeframe,
        "trades": total,
        "wins": wins,
        "losses": losses,
        "open": open_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": (
            round(profit_factor, 3)
            if profit_factor != float("inf")
            else "INF"
        ),
        "net_R": round(net_r, 2),
        "max_drawdown_R": round(max_drawdown, 2),
        "max_consecutive_losses": max_consecutive
    }


# =====================================================
# MAIN
# =====================================================

def main():
    print("=" * 55)
    print("PK BOT V9 SMART BACKTEST")
    print("MARKET:", MARKET)
    print("PERIOD:", TEST_DAYS, "DAYS")
    print("RVI:", RVI_LENGTH, "| SIGNAL:", SIGNAL_LENGTH)
    print("SWING:", SWING_LEFT, "LEFT /", SWING_RIGHT, "RIGHT")
    print("RISK REWARD: 1:3")
    print("=" * 55)

    base = download_data()
    frames = build_timeframes(base)

    all_trades = []
    summaries = []

    for timeframe in TIMEFRAMES:
        print("\nBACKTESTING:", timeframe)

        trades = backtest_timeframe(
            frames[timeframe],
            timeframe
        )

        all_trades.extend(trades)

        summary = calculate_stats(trades, timeframe)
        summaries.append(summary)

        print("RESULT:", summary)

    trade_df = pd.DataFrame(all_trades)
    summary_df = pd.DataFrame(summaries)

    trade_df.to_csv(TRADE_FILE, index=False)
    summary_df.to_csv(SUMMARY_FILE, index=False)

    print("\n========== FINAL SUMMARY ==========")
    print(summary_df.to_string(index=False))

    print("\nTRADE CSV:", TRADE_FILE)
    print("SUMMARY CSV:", SUMMARY_FILE)
    print("BACKTEST FINISHED")


if __name__ == "__main__":
    main()
