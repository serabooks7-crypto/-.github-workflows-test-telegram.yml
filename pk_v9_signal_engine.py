
# ============================================================
# PK BOT V9 — SIGNAL ENGINE
# Version 9.1
# Strategy: RVI Main Line Crossover + Main Line Zone
# Swing: Confirmed 2+2
# Risk Reward: 1:3
# Target: TP1 ONLY
# ============================================================

import hashlib
import math

import numpy as np
import pandas as pd

from pk_v9_config import (
    BUY_RVI_MIN,
    BUY_RVI_MAX,
    SELL_RVI_MIN,
    SELL_RVI_MAX,
    RISK_REWARD_RATIO,
    SWING_LEFT,
    SWING_RIGHT,
    SL_BUFFER,
)

from pk_v9_swing import (
    detect_swing_points,
    get_latest_confirmed_swing,
    calculate_swing_stop_loss,
)

# ============================================================
# DATA VALIDATION
# ============================================================

def validate_signal_data(df):

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "RVI_MAIN",
        "RVI_SIGNAL",
    ]

    if df is None or not isinstance(df, pd.DataFrame):
        return False

    if df.empty or len(df) < 30:
        return False

    if not all(col in df.columns for col in required):
        return False

    if df.index.has_duplicates:
        return False

    if not df.index.is_monotonic_increasing:
        return False

    for col in required:
        values = pd.to_numeric(df[col], errors="coerce")

        if values.isna().any():
            return False

        if not np.isfinite(values.to_numpy(dtype=float)).all():
            return False

    if (df["High"] < df["Low"]).any():
        return False

    if (df["High"] < df[["Open", "Close"]].max(axis=1)).any():
        return False

    if (df["Low"] > df[["Open", "Close"]].min(axis=1)).any():
        return False

    return True


# ============================================================
# SWING DATA NORMALIZATION
# ============================================================

def _swing_candles(df):

    return [
        {
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "time": str(timestamp),
        }
        for timestamp, row in df.iterrows()
    ]


# ============================================================
# RVI CROSSOVER DETECTION
# ============================================================

def check_rvi_buy(df):

    if not validate_signal_data(df):
        return False

    previous = df.iloc[-2]
    current = df.iloc[-1]

    crossed_up = (
        float(previous["RVI_MAIN"])
        < float(previous["RVI_SIGNAL"])
        and
        float(current["RVI_MAIN"])
        > float(current["RVI_SIGNAL"])
    )

    inside_zone = (
        BUY_RVI_MIN
        <= float(current["RVI_MAIN"])
        <= BUY_RVI_MAX
    )

    return bool(crossed_up and inside_zone)


def check_rvi_sell(df):

    if not validate_signal_data(df):
        return False

    previous = df.iloc[-2]
    current = df.iloc[-1]

    crossed_down = (
        float(previous["RVI_MAIN"])
        > float(previous["RVI_SIGNAL"])
        and
        float(current["RVI_MAIN"])
        < float(current["RVI_SIGNAL"])
    )

    inside_zone = (
        SELL_RVI_MIN
        <= float(current["RVI_MAIN"])
        <= SELL_RVI_MAX
    )

    return bool(crossed_down and inside_zone)


# ============================================================
# CROSSOVER EVENT ID
# ============================================================

def create_crossover_event_id(
    symbol,
    timeframe,
    signal_time,
    direction,
):

    raw = "|".join([
        str(symbol),
        str(timeframe),
        str(signal_time),
        str(direction),
        "RVI_MAIN_SIGNAL_CROSS",
    ])

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


# ============================================================
# STOP LOSS CALCULATION
# ============================================================

def calculate_stop_loss(df, direction, entry=None):

    if not validate_signal_data(df):
        return None

    if direction not in ("BUY", "SELL"):
        return None

    if entry is None:
        entry = float(df["Close"].iloc[-1])

    candles = _swing_candles(df)

    sl = calculate_swing_stop_loss(
        candles=candles,
        direction=direction,
        entry_price=float(entry),
        buffer=SL_BUFFER,
    )

    if sl is None:
        return None

    sl = float(sl)

    if not math.isfinite(sl):
        return None

    if direction == "BUY" and sl >= entry:
        return None

    if direction == "SELL" and sl <= entry:
        return None

    return sl


# ============================================================
# TP1 CALCULATION — R:R 1:3
# ============================================================

def calculate_tp1(entry, sl, direction):

    entry = float(entry)
    sl = float(sl)

    if not math.isfinite(entry) or not math.isfinite(sl):
        return None

    risk = abs(entry - sl)

    if risk <= 0:
        return None

    reward = risk * float(RISK_REWARD_RATIO)

    if direction == "BUY":
        tp1 = entry + reward

    elif direction == "SELL":
        tp1 = entry - reward

    else:
        return None

    if not math.isfinite(tp1):
        return None

    return float(tp1)


# ============================================================
# SIGNAL GENERATION
# ============================================================

def generate_signal(
    df,
    symbol=None,
    timeframe=None,
):

    if not validate_signal_data(df):
        return None

    df = df.copy()

    # Data layer MUST supply fully closed candles only.
    # This engine never uses an unfinished candle intentionally.

    current = df.iloc[-1]

    entry = float(current["Close"])

    if not math.isfinite(entry) or entry <= 0:
        return None

    direction = None

    if check_rvi_buy(df):
        direction = "BUY"

    elif check_rvi_sell(df):
        direction = "SELL"

    if direction is None:
        return None

    # Confirmed 2+2 swing stop loss.
    sl = calculate_stop_loss(
        df=df,
        direction=direction,
        entry=entry,
    )

    if sl is None:
        return None

    # TP1 only.
    tp1 = calculate_tp1(
        entry=entry,
        sl=sl,
        direction=direction,
    )

    if tp1 is None:
        return None

    signal_time = df.index[-1]

    event_id = create_crossover_event_id(
        symbol=symbol,
        timeframe=timeframe,
        signal_time=signal_time,
        direction=direction,
    )

    previous = df.iloc[-2]

    signal = {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,

        "entry": entry,
        "entry_reference": entry,

        "sl": float(sl),
        "tp1": float(tp1),

        "rvi_main": float(current["RVI_MAIN"]),
        "rvi_signal": float(current["RVI_SIGNAL"]),

        "previous_rvi_main": float(previous["RVI_MAIN"]),
        "previous_rvi_signal": float(previous["RVI_SIGNAL"]),

        "signal_time": str(signal_time),
        "candle_timestamp": str(signal_time),

        "crossover_event": "RVI_MAIN_SIGNAL_CROSS",
        "crossover_event_id": event_id,

        "risk_reward": float(RISK_REWARD_RATIO),

        "swing_left": SWING_LEFT,
        "swing_right": SWING_RIGHT,

        "status": "ACTIVE",
        "target_type": "TP1_ONLY",
    }

    return signal


# ============================================================
# MARKET SIGNAL PROCESSING
# ============================================================

def process_market_signal(
    df,
    symbol,
    timeframe,
):

    return generate_signal(
        df=df,
        symbol=symbol,
        timeframe=timeframe,
    )


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================

get_signal = generate_signal
check_signal = generate_signal

# ============================================================
# END OF PK BOT V9 SIGNAL ENGINE
# ============================================================
