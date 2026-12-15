
import os
import re
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle


# ============================================================
# PK BOT V9 - CHART DRAWING ONLY
# NO ENTRY LOGIC OR SIGNAL ENGINE CHANGES
# ============================================================

CHART_DIR = "pk_v9_charts"
CHART_CANDLES = 75

RVI_LENGTH = 8
RVI_SIGNAL_LENGTH = 4
RSI_LENGTH = 14
EMA_LENGTH = 21

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

SWING_LEFT = 3
SWING_RIGHT = 3

SR_MIN_TOUCHES = 3
SR_TOLERANCE_ATR = 0.25

os.makedirs(CHART_DIR, exist_ok=True)


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data(candles):

    if isinstance(candles, pd.DataFrame):
        df = candles.copy()
    else:
        df = pd.DataFrame(candles)

    if df.empty:
        raise ValueError("No candle data received.")

    df.columns = [str(c).lower().strip() for c in df.columns]

    required = ["open", "high", "low", "close"]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if "time" in df.columns:
        time_col = "time"
    elif "timestamp" in df.columns:
        time_col = "timestamp"
    elif "datetime" in df.columns:
        time_col = "datetime"
    else:
        time_col = None

    if time_col:

        raw_time = df[time_col]

        if pd.api.types.is_numeric_dtype(raw_time):

            median_value = raw_time.dropna().median()
            unit = "ms" if median_value > 10**11 else "s"

            dt = pd.to_datetime(
                raw_time,
                unit=unit,
                utc=True,
                errors="coerce"
            )

        else:

            dt = pd.to_datetime(
                raw_time,
                utc=True,
                errors="coerce"
            )

        df["time"] = dt.dt.tz_convert("Asia/Dhaka")

    elif isinstance(df.index, pd.DatetimeIndex):

        dt = pd.to_datetime(df.index, utc=True)
        df["time"] = dt.tz_convert("Asia/Dhaka")

    else:

        df["time"] = pd.date_range(
            end=pd.Timestamp.now(tz="Asia/Dhaka"),
            periods=len(df),
            freq="1h"
        )

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["time", "open", "high", "low", "close"]
    )

    df = df.sort_values("time")
    df = df.drop_duplicates(subset=["time"], keep="last")
    df = df.reset_index(drop=True)

    if len(df) < 20:
        raise ValueError("Insufficient candle data.")

    return df


# ============================================================
# HEIKEN ASHI
# ============================================================

def calculate_heiken_ashi(df):

    ha = pd.DataFrame(index=df.index)

    ha["close"] = (
        df["open"] +
        df["high"] +
        df["low"] +
        df["close"]
    ) / 4

    ha_open = np.zeros(len(df), dtype=float)

    ha_open[0] = (
        df["open"].iloc[0] +
        df["close"].iloc[0]
    ) / 2

    for i in range(1, len(df)):

        ha_open[i] = (
            ha_open[i - 1] +
            ha["close"].iloc[i - 1]
        ) / 2

    ha["open"] = ha_open

    ha["high"] = pd.concat(
        [
            df["high"],
            ha["open"],
            ha["close"]
        ],
        axis=1
    ).max(axis=1)

    ha["low"] = pd.concat(
        [
            df["low"],
            ha["open"],
            ha["close"]
        ],
        axis=1
    ).min(axis=1)

    return ha


# ============================================================
# EMA 21 - DRAWING ONLY
# ============================================================

def calculate_ema21(ha):

    return ha["close"].ewm(
        span=EMA_LENGTH,
        adjust=False
    ).mean()


# ============================================================
# RVI (8) + SIGNAL (4) - DRAWING ONLY
# ============================================================

def calculate_rvi_display(df):

    numerator = (
        (df["close"] - df["open"]) +
        2 * (df["close"].shift(1) - df["open"].shift(1)) +
        2 * (df["close"].shift(2) - df["open"].shift(2)) +
        (df["close"].shift(3) - df["open"].shift(3))
    ) / 6

    denominator = (
        (df["high"] - df["low"]) +
        2 * (df["high"].shift(1) - df["low"].shift(1)) +
        2 * (df["high"].shift(2) - df["low"].shift(2)) +
        (df["high"].shift(3) - df["low"].shift(3))
    ) / 6

    numerator_sum = numerator.rolling(
        RVI_LENGTH,
        min_periods=RVI_LENGTH
    ).sum()

    denominator_sum = denominator.rolling(
        RVI_LENGTH,
        min_periods=RVI_LENGTH
    ).sum()

    denominator_sum = denominator_sum.replace(0, np.nan)

    rvi = numerator_sum / denominator_sum

    rvi_signal = rvi.rolling(
        RVI_SIGNAL_LENGTH,
        min_periods=1
    ).mean()

    return rvi, rvi_signal


# ============================================================
# RSI (14) - DRAWING ONLY
# ============================================================

def calculate_rsi_display(df):

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / RSI_LENGTH,
        adjust=False,
        min_periods=RSI_LENGTH
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / RSI_LENGTH,
        adjust=False,
        min_periods=RSI_LENGTH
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


# ============================================================
# MACD (12, 26, 9) - DRAWING ONLY
# ============================================================

def calculate_macd_display(df):

    close = df["close"]

    fast_ema = close.ewm(
        span=MACD_FAST,
        adjust=False
    ).mean()

    slow_ema = close.ewm(
        span=MACD_SLOW,
        adjust=False
    ).mean()

    macd_line = fast_ema - slow_ema

    signal_line = macd_line.ewm(
        span=MACD_SIGNAL,
        adjust=False
    ).mean()

    histogram = macd_line - signal_line

    return macd_line, signal_line, histogram


# ============================================================
# ATR - DRAWING SUPPORT/RESISTANCE ONLY
# ============================================================

def calculate_atr(df, period=14):

    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    return tr.rolling(
        period,
        min_periods=1
    ).mean()


# ============================================================
# CONFIRMED SWING POINTS
# ============================================================

def find_confirmed_swings(
    df,
    left=SWING_LEFT,
    right=SWING_RIGHT
):

    highs = []
    lows = []

    for i in range(left, len(df) - right):

        high_window = df["high"].iloc[
            i - left:i + right + 1
        ]

        low_window = df["low"].iloc[
            i - left:i + right + 1
        ]

        current_high = df["high"].iloc[i]
        current_low = df["low"].iloc[i]

        if current_high >= high_window.max():
            highs.append((i, current_high))

        if current_low <= low_window.min():
            lows.append((i, current_low))

    return highs, lows


# ============================================================
# SUPPORT / RESISTANCE CLUSTERING
# ============================================================

def cluster_levels(levels, tolerance):

    if not levels:
        return []

    levels = sorted(levels, key=lambda x: x[1])

    clusters = []

    for index, price in levels:

        matched = None

        for cluster in clusters:

            center = np.mean(
                [item[1] for item in cluster]
            )

            if abs(price - center) <= tolerance:
                matched = cluster
                break

        if matched is not None:
            matched.append((index, price))
        else:
            clusters.append([(index, price)])

    return clusters


# ============================================================
# DRAW SUPPORT / RESISTANCE
# ============================================================

def draw_support_resistance(ax, df, x_values):

    swing_highs, swing_lows = find_confirmed_swings(df)

    atr = calculate_atr(df).iloc[-1]

    tolerance = max(
        atr * SR_TOLERANCE_ATR,
        abs(df["close"].iloc[-1]) * 0.0001
    )

    resistance_clusters = cluster_levels(
        swing_highs,
        tolerance
    )

    support_clusters = cluster_levels(
        swing_lows,
        tolerance
    )

    x_start = x_values[0]
    x_end = x_values[-1]

    for cluster in resistance_clusters:

        if len(cluster) < SR_MIN_TOUCHES:
            continue

        prices = [item[1] for item in cluster]

        level = float(np.mean(prices))

        zone_low = min(prices) - tolerance * 0.20
        zone_high = max(prices) + tolerance * 0.20

        ax.axhspan(
            zone_low,
            zone_high,
            color="#e74c3c",
            alpha=0.12,
            zorder=1
        )

        ax.hlines(
            level,
            x_start,
            x_end,
            colors="#c0392b",
            linestyles="--",
            linewidth=1.2,
            alpha=0.85,
            label="Resistance"
        )

        ax.text(
            x_end,
            level,
            " R",
            color="#c0392b",
            fontsize=8,
            va="bottom"
        )

    for cluster in support_clusters:

        if len(cluster) < SR_MIN_TOUCHES:
            continue

        prices = [item[1] for item in cluster]

        level = float(np.mean(prices))

        zone_low = min(prices) - tolerance * 0.20
        zone_high = max(prices) + tolerance * 0.20

        ax.axhspan(
            zone_low,
            zone_high,
            color="#27ae60",
            alpha=0.12,
            zorder=1
        )

        ax.hlines(
            level,
            x_start,
            x_end,
            colors="#218c52",
            linestyles="--",
            linewidth=1.2,
            alpha=0.85,
            label="Support"
        )

        ax.text(
            x_end,
            level,
            " S",
            color="#218c52",
            fontsize=8,
            va="top"
        )


# ============================================================
# TRENDLINES
# ============================================================

def draw_trendlines(ax, df, x_values):

    swing_highs, swing_lows = find_confirmed_swings(df)

    x_end = x_values[-1]

    # Higher Low Trendline
    if len(swing_lows) >= 2:

        first = swing_lows[-2]
        second = swing_lows[-1]

        if second[1] > first[1] and second[0] > first[0]:

            x1 = x_values[first[0]]
            x2 = x_values[second[0]]

            y1 = first[1]
            y2 = second[1]

            slope = (y2 - y1) / (x2 - x1)

            right_y = y2 + slope * (x_end - x2)

            ax.plot(
                [x1, x2, x_end],
                [y1, y2, right_y],
                color="#16a085",
                linewidth=1.6,
                linestyle="-.",
                label="Up Trendline",
                zorder=4
            )

    # Lower High Trendline
    if len(swing_highs) >= 2:

        first = swing_highs[-2]
        second = swing_highs[-1]

        if second[1] < first[1] and second[0] > first[0]:

            x1 = x_values[first[0]]
            x2 = x_values[second[0]]

            y1 = first[1]
            y2 = second[1]

            slope = (y2 - y1) / (x2 - x1)

            right_y = y2 + slope * (x_end - x2)

            ax.plot(
                [x1, x2, x_end],
                [y1, y2, right_y],
                color="#8e44ad",
                linewidth=1.6,
                linestyle="-.",
                label="Down Trendline",
                zorder=4
            )


# ============================================================
# DRAW HEIKEN ASHI CANDLES
# ============================================================

def draw_heiken_ashi(ax, ha, x_values):

    if len(x_values) > 1:
        candle_width = np.median(np.diff(x_values)) * 0.65
    else:
        candle_width = 0.0005

    for i in range(len(ha)):

        candle_open = ha["open"].iloc[i]
        candle_close = ha["close"].iloc[i]
        candle_high = ha["high"].iloc[i]
        candle_low = ha["low"].iloc[i]

        bullish = candle_close >= candle_open

        candle_color = (
            "#16a085" if bullish else "#e74c3c"
        )

        ax.vlines(
            x_values[i],
            candle_low,
            candle_high,
            color=candle_color,
            linewidth=1.0,
            zorder=3
        )

        body_bottom = min(candle_open, candle_close)

        body_height = abs(candle_close - candle_open)

        minimum_height = max(
            abs(candle_close) * 0.000001,
            0.00000001
        )

        body_height = max(
            body_height,
            minimum_height
        )

        rect = Rectangle(
            (
                x_values[i] - candle_width / 2,
                body_bottom
            ),
            candle_width,
            body_height,
            facecolor=candle_color,
            edgecolor=candle_color,
            linewidth=0.7,
            zorder=3
        )

        ax.add_patch(rect)


# ============================================================
# DRAW ENTRY / SL / TP
# ============================================================

def draw_trade_levels(ax, trade):

    if not isinstance(trade, dict):
        return

    levels = [
        ("entry", "Entry", "#2980b9"),
        ("sl", "Stop Loss", "#c0392b"),
        ("tp", "Take Profit", "#27ae60")
    ]

    for key, label, color in levels:

        value = trade.get(key)

        if value is None:
            continue

        try:
            value = float(value)
        except (TypeError, ValueError):
            continue

        if not np.isfinite(value):
            continue

        ax.axhline(
            value,
            color=color,
            linestyle="--",
            linewidth=1.3,
            alpha=0.9,
            label=f"{label}: {value:g}"
        )

        ax.text(
            1.005,
            value,
            f" {label} {value:g}",
            transform=ax.get_yaxis_transform(),
            color=color,
            fontsize=8,
            va="center",
            clip_on=False
        )


# ============================================================
# DRAW MACD PANEL
# ============================================================

def draw_macd_panel(
    ax,
    x_values,
    macd,
    signal,
    histogram
):

    ax.axhline(
        0,
        color="#777777",
        linewidth=0.8,
        linestyle="--"
    )

    if len(x_values) > 1:
        bar_width = np.median(np.diff(x_values)) * 0.65
    else:
        bar_width = 0.0005

    colors = [
        "#16a085" if value >= 0 else "#e74c3c"
        for value in histogram.fillna(0)
    ]

    ax.bar(
        x_values,
        histogram.fillna(0),
        color=colors,
        alpha=0.55,
        width=bar_width,
        label="Histogram"
    )

    ax.plot(
        x_values,
        macd,
        color="#2471a3",
        linewidth=1.1,
        label="MACD"
    )

    ax.plot(
        x_values,
        signal,
        color="#e67e22",
        linewidth=1.1,
        label="Signal"
    )

    ax.set_title(
        "MACD (12, 26, 9) - Display Only",
        loc="left",
        fontsize=10,
        fontweight="bold"
    )

    ax.legend(
        loc="upper left",
        fontsize=7,
        ncol=3
    )

    ax.grid(True, alpha=0.18)


# ============================================================
# MAIN CHART CREATION
# ============================================================

def create_chart(frame, trade=None):

    df = prepare_data(frame)

    df = df.tail(CHART_CANDLES).reset_index(drop=True)

    ha = calculate_heiken_ashi(df)

    ema21 = calculate_ema21(ha)

    rvi, rvi_signal = calculate_rvi_display(df)

    rsi = calculate_rsi_display(df)

    macd, macd_signal, macd_histogram = (
        calculate_macd_display(df)
    )

    x_values = mdates.date2num(
        df["time"].dt.to_pydatetime()
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(18, 15),
        sharex=True,
        gridspec_kw={
            "height_ratios": [6, 2, 2, 2]
        }
    )

    ax_price, ax_rvi, ax_rsi, ax_macd = axes

    fig.patch.set_facecolor("white")

    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.16)

    # --------------------------------------------------------
    # PRICE PANEL
    # --------------------------------------------------------

    draw_heiken_ashi(
        ax_price,
        ha,
        x_values
    )

    ax_price.plot(
        x_values,
        ema21,
        color="#f39c12",
        linewidth=1.6,
        label="EMA 21",
        zorder=5
    )

    draw_support_resistance(
        ax_price,
        df,
        x_values
    )

    draw_trendlines(
        ax_price,
        df,
        x_values
    )

    draw_trade_levels(
        ax_price,
        trade
    )

    symbol = "UNKNOWN"
    timeframe = "UNKNOWN"
    direction = ""

    if isinstance(trade, dict):

        symbol = (
            trade.get("symbol") or
            trade.get("pair") or
            symbol
        )

        timeframe = (
            trade.get("timeframe") or
            timeframe
        )

        direction = (
            trade.get("direction") or ""
        )

    ax_price.set_title(
        f"PK BOT V9 | {symbol} | {timeframe} | "
        f"{direction} | Heiken Ashi + EMA 21",
        fontsize=13,
        fontweight="bold",
        loc="left"
    )

    ax_price.set_ylabel("Price")

    ax_price.legend(
        loc="upper left",
        fontsize=7,
        ncol=4
    )

    # --------------------------------------------------------
    # RVI PANEL
    # --------------------------------------------------------

    ax_rvi.plot(
        x_values,
        rvi,
        color="#2471a3",
        linewidth=1.3,
        label="RVI (8)"
    )

    ax_rvi.plot(
        x_values,
        rvi_signal,
        color="#e67e22",
        linewidth=1.1,
        label="RVI Signal (4)"
    )

    ax_rvi.axhline(
        0,
        color="#777777",
        linewidth=0.8,
        linestyle="--"
    )

    ax_rvi.set_title(
        "Relative Vigor Index - Display Only",
        loc="left",
        fontsize=10,
        fontweight="bold"
    )

    ax_rvi.legend(
        loc="upper left",
        fontsize=7,
        ncol=2
    )

    # --------------------------------------------------------
    # RSI PANEL
    # --------------------------------------------------------

    ax_rsi.plot(
        x_values,
        rsi,
        color="#8e44ad",
        linewidth=1.3,
        label="RSI (14)"
    )

    ax_rsi.axhline(
        70,
        color="#e74c3c",
        linestyle="--",
        linewidth=0.9
    )

    ax_rsi.axhline(
        30,
        color="#16a085",
        linestyle="--",
        linewidth=0.9
    )

    ax_rsi.axhline(
        50,
        color="#777777",
        linestyle=":",
        linewidth=0.8
    )

    ax_rsi.set_ylim(0, 100)

    ax_rsi.set_title(
        "Relative Strength Index (14) - Display Only",
        loc="left",
        fontsize=10,
        fontweight="bold"
    )

    ax_rsi.legend(
        loc="upper left",
        fontsize=7
    )

    # --------------------------------------------------------
    # MACD PANEL
    # --------------------------------------------------------

    draw_macd_panel(
        ax_macd,
        x_values,
        macd,
        macd_signal,
        macd_histogram
    )

    # --------------------------------------------------------
    # TIME AXIS
    # --------------------------------------------------------

    time_span = x_values[-1] - x_values[0]

    if time_span <= 0:
        time_span = 1 / 24

    ax_macd.set_xlim(
        x_values[0] - time_span * 0.01,
        x_values[-1] + time_span * 0.08
    )

    ax_macd.xaxis_date()

    ax_macd.xaxis.set_major_formatter(
        mdates.DateFormatter(
            "%d %b\n%H:%M",
            tz=df["time"].dt.tz
        )
    )

    ax_macd.set_xlabel(
        "Bangladesh Time (UTC+6)"
    )

    for ax in axes:

        ax.tick_params(
            axis="both",
            labelsize=8
        )

    plt.tight_layout(
        rect=[0.02, 0.02, 0.94, 0.98]
    )

    # --------------------------------------------------------
    # FILE NAME
    # --------------------------------------------------------

    def safe_name(value):

        value = str(value or "unknown")

        return re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            value
        )

    trade_id = "chart"

    if isinstance(trade, dict):

        trade_id = (
            trade.get("trade_id") or
            trade.get("signal_id") or
            "chart"
        )

    filename = (
        f"{safe_name(symbol)}_"
        f"{safe_name(timeframe)}_"
        f"{safe_name(direction)}_"
        f"{safe_name(trade_id)}_chart.png"
    )

    filepath = os.path.join(
        CHART_DIR,
        filename
    )

    fig.savefig(
        filepath,
        dpi=160,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    return filepath


# ============================================================
# BOT COMPATIBILITY FUNCTION
# ============================================================

def generate_signal_chart(candles, trade):

    try:

        return create_chart(
            candles,
            trade
        )

    except Exception as exc:

        print(
            f"PK V9 CHART ERROR: "
            f"{type(exc).__name__}: {exc}"
        )

        return None
