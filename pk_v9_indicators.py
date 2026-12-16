
# ============================================================
# PK BOT V9 — INDICATORS
# RVI 8 / Signal 4
# EMA51 and all chart indicators are VISUAL ONLY.
# ============================================================

import numpy as np
import pandas as pd

from pk_v9_config import RVI_LENGTH, RVI_SIGNAL_LENGTH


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
    result = result.dropna(subset=required)

    if result.empty:
        raise ValueError("No valid OHLC candles")

    if (result["High"] < result["Low"]).any():
        raise ValueError("Invalid OHLC: High below Low")

    if (result["High"] < result[["Open", "Close"]].max(axis=1)).any():
        raise ValueError("Invalid OHLC: High below Open/Close")

    if (result["Low"] > result[["Open", "Close"]].min(axis=1)).any():
        raise ValueError("Invalid OHLC: Low above Open/Close")

    return result


# ------------------------------------------------------------
# EMA
# ------------------------------------------------------------

def calculate_ema(series, length=51):
    length = int(length)

    if length <= 0:
        raise ValueError("EMA length must be positive")

    return series.ewm(
        span=length,
        adjust=False,
        min_periods=length
    ).mean()


# ------------------------------------------------------------
# RSI — VISUAL ONLY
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

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)

    return rsi


# ------------------------------------------------------------
# MACD — VISUAL ONLY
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
# RVI CORE
# ------------------------------------------------------------

def _weighted_4(values):
    """
    TradingView-style 4-bar weighted smoothing:
    (current + 2*previous + 2*previous2 + previous3) / 6
    """
    values = list(values)
    result = [None] * len(values)

    for i in range(3, len(values)):
        window = values[i - 3:i + 1]

        if any(
            value is None or not np.isfinite(value)
            for value in window
        ):
            continue

        result[i] = (
            values[i]
            + 2 * values[i - 1]
            + 2 * values[i - 2]
            + values[i - 3]
        ) / 6.0

    return result


def _calculate_rvi_arrays(opens, highs, lows, closes, length, signal_length):
    if length <= 0 or signal_length <= 0:
        raise ValueError("RVI lengths must be positive")

    close_open = [
        float(c) - float(o)
        for o, c in zip(opens, closes)
    ]

    high_low = [
        float(h) - float(l)
        for h, l in zip(highs, lows)
    ]

    numerator = _weighted_4(close_open)
    denominator = _weighted_4(high_low)

    main = [None] * len(closes)

    for i in range(len(closes)):
        start = i - length + 1

        if start < 0:
            continue

        numerator_window = numerator[start:i + 1]
        denominator_window = denominator[start:i + 1]

        if any(v is None for v in numerator_window):
            continue

        if any(v is None for v in denominator_window):
            continue

        denominator_sum = sum(denominator_window)

        if denominator_sum == 0:
            continue

        main[i] = sum(numerator_window) / denominator_sum

    # RVI Signal Line uses the configured signal smoothing length.
    signal = _weighted_n(main, signal_length)

    return main, signal


def _weighted_n(values, length):
    """
    General weighted moving average for the RVI signal.
    For length 4, weights are 1, 2, 2, 1.
    """
    values = list(values)
    result = [None] * len(values)

    if length == 4:
        return _weighted_4(values)

    weights = np.arange(1, length + 1, dtype=float)
    weights /= weights.sum()

    for i in range(length - 1, len(values)):
        window = values[i - length + 1:i + 1]

        if any(v is None for v in window):
            continue

        result[i] = float(np.dot(window, weights))

    return result


# ------------------------------------------------------------
# RVI — COMPATIBLE WITH DATAFRAME AND CANDLE LIST
# ------------------------------------------------------------

def calculate_rvi(data, length=None, signal_length=None):
    """
    DataFrame input:
        Returns (rvi_main_series, rvi_signal_series)

    Candle-list input:
        Returns {"main": [...], "signal": [...]}

    This preserves compatibility with existing V9 callers.
    """

    if length is None:
        length = RVI_LENGTH

    if signal_length is None:
        signal_length = RVI_SIGNAL_LENGTH

    length = int(length)
    signal_length = int(signal_length)

    # Candle-list API
    if isinstance(data, (list, tuple)):
        if not data:
            return {"main": [], "signal": []}

        opens = [float(c["open"]) for c in data]
        highs = [float(c["high"]) for c in data]
        lows = [float(c["low"]) for c in data]
        closes = [float(c["close"]) for c in data]

        main, signal = _calculate_rvi_arrays(
            opens,
            highs,
            lows,
            closes,
            length,
            signal_length
        )

        return {
            "main": main,
            "signal": signal
        }

    # DataFrame API
    df = validate_ohlc(data)

    main, signal = _calculate_rvi_arrays(
        df["Open"].tolist(),
        df["High"].tolist(),
        df["Low"].tolist(),
        df["Close"].tolist(),
        length,
        signal_length
    )

    return (
        pd.Series(main, index=df.index, dtype=float),
        pd.Series(signal, index=df.index, dtype=float)
    )


# ------------------------------------------------------------
# HEIKEN ASHI — VISUAL ONLY
# ------------------------------------------------------------

def calculate_heiken_ashi(df):
    ha = pd.DataFrame(index=df.index)

    ha["HA_Close"] = (
        df["Open"]
        + df["High"]
        + df["Low"]
        + df["Close"]
    ) / 4.0

    ha_open = np.zeros(len(df), dtype=float)

    if len(df) > 0:
        ha_open[0] = (
            df["Open"].iloc[0] + df["Close"].iloc[0]
        ) / 2.0

        for i in range(1, len(df)):
            ha_open[i] = (
                ha_open[i - 1] + ha["HA_Close"].iloc[i - 1]
            ) / 2.0

    ha["HA_Open"] = ha_open

    ha["HA_High"] = pd.concat(
        [df["High"], ha["HA_Open"], ha["HA_Close"]],
        axis=1
    ).max(axis=1)

    ha["HA_Low"] = pd.concat(
        [df["Low"], ha["HA_Open"], ha["HA_Close"]],
        axis=1
    ).min(axis=1)

    return ha


# ------------------------------------------------------------
# MASTER INDICATOR CALCULATOR
# ------------------------------------------------------------

def calculate_all_indicators(df):
    df = validate_ohlc(df)

    # Chart-only indicators. Never use these for trade selection.
    df["EMA51"] = calculate_ema(df["Close"], 51)

    df["RSI14"] = calculate_rsi(df["Close"], 14)

    (
        df["MACD"],
        df["MACD_SIGNAL"],
        df["MACD_HIST"]
    ) = calculate_macd(df["Close"])

    df["RVI_MAIN"], df["RVI_SIGNAL"] = calculate_rvi(df)

    ha = calculate_heiken_ashi(df)

    for column in ha.columns:
        df[column] = ha[column]

    return df


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

calculate_indicators = calculate_all_indicators
add_indicators = calculate_all_indicators
