
# ============================================================
# PK BOT V9 — INDICATORS
# ============================================================

import numpy as np
import pandas as pd

from pk_v9_config import (
    RVI_LENGTH,
    RVI_SIGNAL_LENGTH,
)

# ------------------------------------------------------------
# DATA VALIDATION
# ------------------------------------------------------------

def validate_ohlc(df):
    required = ["Open", "High", "Low", "Close"]

    if df is None or df.empty:
        raise ValueError("Empty OHLC data")

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing OHLC columns: {missing}")

    result = df.copy()

    for col in required:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    result = result.replace([np.inf, -np.inf], np.nan)

    return result


# ------------------------------------------------------------
# EXPONENTIAL MOVING AVERAGE
# ------------------------------------------------------------

def calculate_ema(series, length=21):
    return series.ewm(
        span=length,
        adjust=False,
        min_periods=length
    ).mean()


# ------------------------------------------------------------
# RSI — WILDER'S METHOD
# ------------------------------------------------------------

def calculate_rsi(close, length=14):

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / length,
        adjust=False,
        min_periods=length
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / length,
        adjust=False,
        min_periods=length
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50
    )

    return rsi


# ------------------------------------------------------------
# MACD — TRADINGVIEW STYLE
# ------------------------------------------------------------

def calculate_macd(
    close,
    fast_length=12,
    slow_length=26,
    signal_length=9
):

    fast_ema = close.ewm(
        span=fast_length,
        adjust=False,
        min_periods=fast_length
    ).mean()

    slow_ema = close.ewm(
        span=slow_length,
        adjust=False,
        min_periods=slow_length
    ).mean()

    macd_line = fast_ema - slow_ema

    signal_line = macd_line.ewm(
        span=signal_length,
        adjust=False,
        min_periods=signal_length
    ).mean()

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


# ------------------------------------------------------------
# RELATIVE VIGOR INDEX
# ------------------------------------------------------------

def calculate_rvi(df, length=None, signal_length=None):

    if length is None:
        length = RVI_LENGTH

    if signal_length is None:
        signal_length = RVI_SIGNAL_LENGTH

    close_open = df["Close"] - df["Open"]
    high_low = df["High"] - df["Low"]

    numerator = (
        close_open
        + 2 * close_open.shift(1)
        + 2 * close_open.shift(2)
        + close_open.shift(3)
    ) / 6

    denominator = (
        high_low
        + 2 * high_low.shift(1)
        + 2 * high_low.shift(2)
        + high_low.shift(3)
    ) / 6

    numerator_sum = numerator.rolling(
        length,
        min_periods=length
    ).sum()

    denominator_sum = denominator.rolling(
        length,
        min_periods=length
    ).sum()

    rvi_main = numerator_sum / denominator_sum.replace(0, np.nan)

    rvi_signal = (
        rvi_main
        + 2 * rvi_main.shift(1)
        + 2 * rvi_main.shift(2)
        + rvi_main.shift(3)
    ) / 6

    return rvi_main, rvi_signal


# ------------------------------------------------------------
# HEIKEN ASHI
# ------------------------------------------------------------

def calculate_heiken_ashi(df):

    ha = pd.DataFrame(index=df.index)

    ha["HA_Close"] = (
        df["Open"]
        + df["High"]
        + df["Low"]
        + df["Close"]
    ) / 4

    ha_open = np.zeros(len(df), dtype=float)

    if len(df) > 0:

        ha_open[0] = (
            df["Open"].iloc[0]
            + df["Close"].iloc[0]
        ) / 2

        for i in range(1, len(df)):

            ha_open[i] = (
                ha_open[i - 1]
                + ha["HA_Close"].iloc[i - 1]
            ) / 2

    ha["HA_Open"] = ha_open

    ha["HA_High"] = pd.concat(
        [
            df["High"],
            ha["HA_Open"],
            ha["HA_Close"],
        ],
        axis=1
    ).max(axis=1)

    ha["HA_Low"] = pd.concat(
        [
            df["Low"],
            ha["HA_Open"],
            ha["HA_Close"],
        ],
        axis=1
    ).min(axis=1)

    return ha


# ------------------------------------------------------------
# MASTER INDICATOR CALCULATOR
# ------------------------------------------------------------

def calculate_all_indicators(df):

    df = validate_ohlc(df)

    # Drawing-only calculations.

    df["EMA21"] = calculate_ema(
        df["Close"],
        21
    )

    df["RSI14"] = calculate_rsi(
        df["Close"],
        14
    )

    (
        df["MACD"],
        df["MACD_SIGNAL"],
        df["MACD_HIST"]
    ) = calculate_macd(df["Close"])

    (
        df["RVI_MAIN"],
        df["RVI_SIGNAL"]
    ) = calculate_rvi(df)

    ha = calculate_heiken_ashi(df)

    for column in ha.columns:
        df[column] = ha[column]

    return df


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

calculate_indicators = calculate_all_indicators
add_indicators = calculate_all_indicators
