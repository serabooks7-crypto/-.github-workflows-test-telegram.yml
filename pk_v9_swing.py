
# ============================================================
# PK BOT V9 — SWING HIGH / LOW
# ============================================================

import numpy as np
import pandas as pd

from pk_v9_config import SWING_LEFT, SWING_RIGHT


def validate_data(df):

    required = ["High", "Low"]

    if df is None or df.empty:
        raise ValueError("Empty market data")

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    return df.copy()


# ------------------------------------------------------------
# SWING HIGH / LOW DETECTION
# ------------------------------------------------------------

def detect_swings(
    df,
    left=SWING_LEFT,
    right=SWING_RIGHT
):

    df = validate_data(df)

    if left < 1 or right < 1:
        raise ValueError("Swing parameters must be positive")

    result = df.copy()

    result["SWING_HIGH"] = np.nan
    result["SWING_LOW"] = np.nan

    highs = result["High"].to_numpy(dtype=float)
    lows = result["Low"].to_numpy(dtype=float)

    swing_highs = np.full(len(result), np.nan)
    swing_lows = np.full(len(result), np.nan)

    for i in range(left, len(result) - right):

        high_window = highs[i-left:i+right+1]
        low_window = lows[i-left:i+right+1]

        current_high = highs[i]
        current_low = lows[i]

        if (
            np.isfinite(current_high)
            and current_high == np.max(high_window)
            and np.count_nonzero(high_window == current_high) == 1
        ):
            swing_highs[i] = current_high

        if (
            np.isfinite(current_low)
            and current_low == np.min(low_window)
            and np.count_nonzero(low_window == current_low) == 1
        ):
            swing_lows[i] = current_low

    result["SWING_HIGH"] = swing_highs
    result["SWING_LOW"] = swing_lows

    # A swing becomes confirmed only after right candles close.

    result["SWING_HIGH_CONFIRMED"] = (
        result["SWING_HIGH"].shift(right)
    )

    result["SWING_LOW_CONFIRMED"] = (
        result["SWING_LOW"].shift(right)
    )

    return result


# ------------------------------------------------------------
# LATEST CONFIRMED SWINGS
# ------------------------------------------------------------

def get_latest_swings(df):

    if "SWING_HIGH" not in df.columns:
        df = detect_swings(df)

    confirmed_highs = df["SWING_HIGH"].dropna()
    confirmed_lows = df["SWING_LOW"].dropna()

    latest_high = (
        float(confirmed_highs.iloc[-1])
        if not confirmed_highs.empty
        else None
    )

    latest_low = (
        float(confirmed_lows.iloc[-1])
        if not confirmed_lows.empty
        else None
    )

    return {
        "swing_high": latest_high,
        "swing_low": latest_low,
    }


# ------------------------------------------------------------
# SUPPORT / RESISTANCE
# ------------------------------------------------------------

def get_support_resistance(df, lookback=100):

    if "SWING_HIGH" not in df.columns:
        df = detect_swings(df)

    recent = df.tail(lookback)

    resistance_values = (
        recent["SWING_HIGH"]
        .dropna()
        .tolist()
    )

    support_values = (
        recent["SWING_LOW"]
        .dropna()
        .tolist()
    )

    resistance = (
        float(resistance_values[-1])
        if resistance_values
        else None
    )

    support = (
        float(support_values[-1])
        if support_values
        else None
    )

    return {
        "support": support,
        "resistance": resistance,
    }


# ------------------------------------------------------------
# SWING SUMMARY
# ------------------------------------------------------------

def calculate_swing_analysis(df):

    result = detect_swings(df)

    latest = get_latest_swings(result)

    levels = get_support_resistance(result)

    return {
        "data": result,
        "swing_high": latest["swing_high"],
        "swing_low": latest["swing_low"],
        "support": levels["support"],
        "resistance": levels["resistance"],
    }


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

find_swings = detect_swings
calculate_swings = calculate_swing_analysis
