
# ============================================================
# PK BOT V9 — SIGNAL ENGINE
# ============================================================

import pandas as pd
import numpy as np

from pk_v9_config import (
    BUY_RVI_MIN,
    BUY_RVI_MAX,
    SELL_RVI_MIN,
    SELL_RVI_MAX,
    RISK_REWARD_RATIO,
    SWING_LEFT,
    SWING_RIGHT,
)

from pk_v9_swing import (
    detect_swings,
    get_latest_swings,
)


# ------------------------------------------------------------
# DATA VALIDATION
# ------------------------------------------------------------

def validate_signal_data(df):

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "RVI_MAIN",
        "RVI_SIGNAL",
    ]

    if df is None or df.empty:
        return False

    return all(col in df.columns for col in required)


# ------------------------------------------------------------
# RVI CROSSOVER
# ------------------------------------------------------------

def check_rvi_buy(df):

    if len(df) < 2:
        return False

    previous = df.iloc[-2]
    current = df.iloc[-1]

    values = [
        previous["RVI_MAIN"],
        previous["RVI_SIGNAL"],
        current["RVI_MAIN"],
        current["RVI_SIGNAL"],
    ]

    if not all(np.isfinite(v) for v in values):
        return False

    crossed_up = (
        previous["RVI_MAIN"] <= previous["RVI_SIGNAL"]
        and current["RVI_MAIN"] > current["RVI_SIGNAL"]
    )

    inside_zone = (
        BUY_RVI_MIN
        <= current["RVI_MAIN"]
        <= BUY_RVI_MAX
    )

    return crossed_up and inside_zone


def check_rvi_sell(df):

    if len(df) < 2:
        return False

    previous = df.iloc[-2]
    current = df.iloc[-1]

    values = [
        previous["RVI_MAIN"],
        previous["RVI_SIGNAL"],
        current["RVI_MAIN"],
        current["RVI_SIGNAL"],
    ]

    if not all(np.isfinite(v) for v in values):
        return False

    crossed_down = (
        previous["RVI_MAIN"] >= previous["RVI_SIGNAL"]
        and current["RVI_MAIN"] < current["RVI_SIGNAL"]
    )

    inside_zone = (
        SELL_RVI_MIN
        <= current["RVI_MAIN"]
        <= SELL_RVI_MAX
    )

    return crossed_down and inside_zone


# ------------------------------------------------------------
# STOP LOSS CALCULATION
# ------------------------------------------------------------

def calculate_stop_loss(df, direction):

    swing_data = detect_swings(
        df,
        left=SWING_LEFT,
        right=SWING_RIGHT
    )

    latest = get_latest_swings(swing_data)

    if direction == "BUY":

        sl = latest["swing_low"]

        if sl is None:
            return None

        if sl >= float(df["Close"].iloc[-1]):
            return None

        return float(sl)

    if direction == "SELL":

        sl = latest["swing_high"]

        if sl is None:
            return None

        if sl <= float(df["Close"].iloc[-1]):
            return None

        return float(sl)

    return None


# ------------------------------------------------------------
# TP1 CALCULATION — RR 1:3
# ------------------------------------------------------------

def calculate_tp1(entry, sl, direction):

    risk = abs(entry - sl)

    if risk <= 0:
        return None

    reward = risk * RISK_REWARD_RATIO

    if direction == "BUY":
        return float(entry + reward)

    if direction == "SELL":
        return float(entry - reward)

    return None


# ------------------------------------------------------------
# SIGNAL GENERATION
# ------------------------------------------------------------

def generate_signal(
    df,
    symbol=None,
    timeframe=None
):

    if not validate_signal_data(df):
        return None

    if len(df) < 30:
        return None

    df = df.copy()

    # Only closed candles must be supplied by the data layer.

    current = df.iloc[-1]

    entry = float(current["Close"])

    direction = None

    if check_rvi_buy(df):
        direction = "BUY"

    elif check_rvi_sell(df):
        direction = "SELL"

    if direction is None:
        return None

    sl = calculate_stop_loss(df, direction)

    if sl is None:
        return None

    if direction == "BUY" and sl >= entry:
        return None

    if direction == "SELL" and sl <= entry:
        return None

    tp1 = calculate_tp1(
        entry,
        sl,
        direction
    )

    if tp1 is None:
        return None

    signal_time = df.index[-1]

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "entry": entry,
        "entry_reference": entry,
        "sl": sl,
        "tp1": tp1,
        "rvi_main": float(current["RVI_MAIN"]),
        "rvi_signal": float(current["RVI_SIGNAL"]),
        "signal_time": str(signal_time),
        "risk_reward": RISK_REWARD_RATIO,
        "status": "ACTIVE",
    }


# ------------------------------------------------------------
# BATCH SIGNAL PROCESSING
# ------------------------------------------------------------

def process_market_signal(
    df,
    symbol,
    timeframe
):

    return generate_signal(
        df=df,
        symbol=symbol,
        timeframe=timeframe
    )


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

get_signal = generate_signal
check_signal = generate_signal
