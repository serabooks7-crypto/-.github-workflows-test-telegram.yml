
# ============================================================
# PK BOT V9 — CHART GENERATOR
# VISUAL ONLY — NEVER AFFECTS TRADE LOGIC
#
# Heiken Ashi | EMA51 | Trendlines | Strong S/R
# TradingView-style Entry / SL / TP1 position drawing
# Last 75 candles | White background
# ============================================================

import io
import os
import logging

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.patches import Rectangle

from pk_v9_config import (
    CHART_CANDLE_COUNT,
    DRAW_HEIKEN_ASHI,
    DRAW_EMA,
    DRAW_EMA_LENGTH,
    DRAW_SUPPORT_RESISTANCE,
    DRAW_TRENDLINES,
    SUPPORT_RESISTANCE_MIN_TOUCHES,
    CHART_BACKGROUND,
)

from pk_v9_indicators import (
    calculate_ema,
    calculate_heiken_ashi,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

CANDLE_COUNT = 75
SWING_LEFT = 2
SWING_RIGHT = 2

ATR_LENGTH = 14
SR_ATR_TOLERANCE = 0.25

BULL_COLOR = "#26a69a"
BEAR_COLOR = "#ef5350"
EMA_COLOR = "#e0a800"

ENTRY_COLOR = "#2196f3"
SL_COLOR = "#ef5350"
TP_COLOR = "#26a69a"


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def validate_chart_data(df):
    if df is None or df.empty:
        raise ValueError("No chart data")

    result = df.copy()

    required = ["Open", "High", "Low", "Close"]

    for column in required:
        if column not in result.columns:
            raise ValueError(
                f"Missing chart column: {column}"
            )

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    result = result.dropna(subset=required)

    result = result[
        ~result.index.duplicated(keep="last")
    ]

    result = result.sort_index()

    if len(result) < 30:
        raise ValueError("Insufficient chart candles")

    return result.tail(CANDLE_COUNT).copy()


# ------------------------------------------------------------
# ATR — VISUAL SUPPORT/RESISTANCE TOLERANCE ONLY
# ------------------------------------------------------------

def calculate_atr(df, length=ATR_LENGTH):
    previous_close = df["Close"].shift(1)

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(
        length,
        min_periods=1
    ).mean()

    return atr


# ------------------------------------------------------------
# CONFIRMED SWING POINTS
# 2 LEFT + 2 RIGHT
# VISUAL ONLY
# ------------------------------------------------------------

def detect_chart_swings(df):
    highs = []
    lows = []

    high_values = df["High"].to_numpy(dtype=float)
    low_values = df["Low"].to_numpy(dtype=float)

    for i in range(
        SWING_LEFT,
        len(df) - SWING_RIGHT
    ):
        high_window = high_values[
            i - SWING_LEFT:i + SWING_RIGHT + 1
        ]

        low_window = low_values[
            i - SWING_LEFT:i + SWING_RIGHT + 1
        ]

        current_high = high_values[i]
        current_low = low_values[i]

        if (
            current_high == max(high_window)
            and np.sum(high_window == current_high) == 1
        ):
            highs.append({
                "index": i,
                "time": df.index[i],
                "price": current_high,
            })

        if (
            current_low == min(low_window)
            and np.sum(low_window == current_low) == 1
        ):
            lows.append({
                "index": i,
                "time": df.index[i],
                "price": current_low,
            })

    return highs, lows


# ------------------------------------------------------------
# STRONG SUPPORT / RESISTANCE CLUSTERS
# Minimum 3 confirmed swing touches
# ATR-based tolerance
# VISUAL ONLY
# ------------------------------------------------------------

def cluster_levels(points, tolerance, minimum_touches):
    if not points:
        return []

    sorted_points = sorted(
        points,
        key=lambda item: item["price"]
    )

    clusters = []

    for point in sorted_points:
        matched = None

        for cluster in clusters:
            center = np.mean([
                item["price"]
                for item in cluster
            ])

            if abs(point["price"] - center) <= tolerance:
                matched = cluster
                break

        if matched is None:
            clusters.append([point])
        else:
            matched.append(point)

    levels = []

    for cluster in clusters:
        if len(cluster) < minimum_touches:
            continue

        prices = [
            item["price"]
            for item in cluster
        ]

        indices = [
            item["index"]
            for item in cluster
        ]

        levels.append({
            "price": float(np.mean(prices)),
            "touches": len(cluster),
            "first_index": min(indices),
            "last_index": max(indices),
        })

    return levels


def get_strong_levels(df, swing_highs, swing_lows):
    atr_series = calculate_atr(df)

    atr_value = safe_float(atr_series.iloc[-1])

    if atr_value is None or atr_value <= 0:
        return [], []

    tolerance = atr_value * SR_ATR_TOLERANCE

    minimum = int(SUPPORT_RESISTANCE_MIN_TOUCHES)

    support = cluster_levels(
        swing_lows,
        tolerance,
        minimum
    )

    resistance = cluster_levels(
        swing_highs,
        tolerance,
        minimum
    )

    return support, resistance


# ------------------------------------------------------------
# DRAW HEIKEN ASHI CANDLES
# ------------------------------------------------------------

def draw_candles(ax, df):
    if DRAW_HEIKEN_ASHI:
        candle_data = calculate_heiken_ashi(df)

        opens = candle_data["HA_Open"]
        highs = candle_data["HA_High"]
        lows = candle_data["HA_Low"]
        closes = candle_data["HA_Close"]

    else:
        opens = df["Open"]
        highs = df["High"]
        lows = df["Low"]
        closes = df["Close"]

    dates = mdates.date2num(
        pd.to_datetime(df.index).to_pydatetime()
    )

    if len(dates) > 1:
        candle_width = (
            np.median(np.diff(dates)) * 0.62
        )
    else:
        candle_width = 0.02

    for i in range(len(df)):
        o = safe_float(opens.iloc[i])
        h = safe_float(highs.iloc[i])
        l = safe_float(lows.iloc[i])
        c = safe_float(closes.iloc[i])

        if None in (o, h, l, c):
            continue

        bullish = c >= o

        color = BULL_COLOR if bullish else BEAR_COLOR

        ax.vlines(
            dates[i],
            l,
            h,
            color=color,
            linewidth=1.0,
            zorder=3
        )

        body_bottom = min(o, c)
        body_height = max(abs(c - o), 1e-10)

        ax.add_patch(
            Rectangle(
                (
                    dates[i] - candle_width / 2,
                    body_bottom
                ),
                candle_width,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.7,
                zorder=4
            )
        )

    return dates


# ------------------------------------------------------------
# EMA51
# VISUAL ONLY
# ------------------------------------------------------------

def draw_ema(ax, df, dates):
    if not DRAW_EMA:
        return

    length = int(DRAW_EMA_LENGTH)

    ema = calculate_ema(
        df["Close"],
        length
    )

    ax.plot(
        dates,
        ema.to_numpy(),
        color=EMA_COLOR,
        linewidth=1.5,
        label=f"EMA {length}",
        zorder=5
    )


# ------------------------------------------------------------
# TRENDLINES
# Connect latest two confirmed swing points
# VISUAL ONLY
# ------------------------------------------------------------

def draw_trendlines(
    ax,
    dates,
    swing_highs,
    swing_lows
):
    if not DRAW_TRENDLINES:
        return

    def connect(points, color, label):
        if len(points) < 2:
            return

        first = points[-2]
        last = points[-1]

        x1 = dates[first["index"]]
        x2 = dates[last["index"]]

        y1 = first["price"]
        y2 = last["price"]

        if x2 <= x1:
            return

        ax.plot(
            [x1, x2],
            [y1, y2],
            color=color,
            linewidth=1.4,
            linestyle="--",
            alpha=0.9,
            label=label,
            zorder=2
        )

    connect(
        swing_highs,
        "#e58b25",
        "Swing High Trendline"
    )

    connect(
        swing_lows,
        "#168f78",
        "Swing Low Trendline"
    )


# ------------------------------------------------------------
# STRONG SUPPORT / RESISTANCE DRAWING
# ------------------------------------------------------------

def draw_support_resistance(
    ax,
    dates,
    support,
    resistance
):
    if not DRAW_SUPPORT_RESISTANCE:
        return

    for level in support:
        price = level["price"]

        ax.axhline(
            price,
            color="#168f78",
            linewidth=1.2,
            linestyle=":",
            alpha=0.85,
            zorder=1
        )

        ax.text(
            dates[-1],
            price,
            f" S {price:.5f} ({level['touches']})",
            color="#168f78",
            fontsize=7,
            ha="left",
            va="bottom"
        )

    for level in resistance:
        price = level["price"]

        ax.axhline(
            price,
            color="#d94b4b",
            linewidth=1.2,
            linestyle=":",
            alpha=0.85,
            zorder=1
        )

        ax.text(
            dates[-1],
            price,
            f" R {price:.5f} ({level['touches']})",
            color="#d94b4b",
            fontsize=7,
            ha="left",
            va="bottom"
        )


# ------------------------------------------------------------
# TRADINGVIEW-STYLE POSITION DRAWING
# Entry / Stop Loss / TP1
# ------------------------------------------------------------

def draw_position(ax, signal, dates, current_price):
    if not signal:
        return

    entry = safe_float(
        signal.get("entry", signal.get("entry_reference"))
    )

    sl = safe_float(signal.get("sl"))
    tp1 = safe_float(signal.get("tp1"))

    direction = str(
        signal.get("direction", "")
    ).upper()

    if None in (entry, sl, tp1):
        return

    if direction not in ("BUY", "SELL"):
        return

    if direction == "BUY":
        if not (sl < entry < tp1):
            return
    else:
        if not (tp1 < entry < sl):
            return

    # Position drawing starts around the signal candle.
    left = dates[max(0, len(dates) - 18)]
    right = dates[-1]

    width = max(right - left, 0.00001)

    # Reward area
    reward_bottom = min(entry, tp1)
    reward_height = abs(tp1 - entry)

    ax.add_patch(
        Rectangle(
            (left, reward_bottom),
            width,
            reward_height,
            facecolor=TP_COLOR,
            edgecolor=TP_COLOR,
            alpha=0.16,
            linewidth=1.0,
            zorder=1
        )
    )

    # Risk area
    risk_bottom = min(entry, sl)
    risk_height = abs(sl - entry)

    ax.add_patch(
        Rectangle(
            (left, risk_bottom),
            width,
            risk_height,
            facecolor=SL_COLOR,
            edgecolor=SL_COLOR,
            alpha=0.15,
            linewidth=1.0,
            zorder=1
        )
    )

    levels = [
        (entry, ENTRY_COLOR, "ENTRY"),
        (sl, SL_COLOR, "STOP"),
        (tp1, TP_COLOR, "TP1"),
    ]

    for price, color, label in levels:
        ax.axhline(
            price,
            color=color,
            linewidth=1.5,
            linestyle="-",
            zorder=6
        )

        ax.text(
            right,
            price,
            f" {label} {price:.5f}",
            color=color,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=7
        )

    # Current PnL display
    if current_price is not None and entry != 0:
        if direction == "BUY":
            pnl = current_price - entry
        else:
            pnl = entry - current_price

        pnl_percent = (pnl / entry) * 100

        risk = abs(entry - sl)

        r_multiple = (
            pnl / risk
            if risk > 0
            else 0
        )

        pnl_color = (
            TP_COLOR if pnl >= 0 else SL_COLOR
        )

        ax.text(
            0.015,
            0.965,
            (
                f"{direction} | "
                f"PNL: {pnl:+.5f} "
                f"({pnl_percent:+.2f}%) | "
                f"R: {r_multiple:+.2f}"
            ),
            transform=ax.transAxes,
            color="white",
            fontsize=9,
            fontweight="bold",
            verticalalignment="top",
            bbox={
                "facecolor": pnl_color,
                "edgecolor": pnl_color,
                "alpha": 0.92,
                "boxstyle": "round,pad=0.45"
            },
            zorder=10
        )


# ------------------------------------------------------------
# MAIN CHART GENERATOR
# ------------------------------------------------------------

def generate_chart(
    df,
    symbol="UNKNOWN",
    timeframe="UNKNOWN",
    signal=None,
    output_path=None
):
    fig = None

    try:
        df = validate_chart_data(df)

        dates = mdates.date2num(
            pd.to_datetime(df.index).to_pydatetime()
        )

        swing_highs, swing_lows = detect_chart_swings(df)

        support, resistance = get_strong_levels(
            df,
            swing_highs,
            swing_lows
        )

        fig, ax = plt.subplots(
            figsize=(16, 9),
            dpi=150
        )

        fig.patch.set_facecolor(CHART_BACKGROUND)
        ax.set_facecolor(CHART_BACKGROUND)

        # Price candles
        draw_candles(ax, df)

        # Visual indicators
        draw_ema(ax, df, dates)

        draw_trendlines(
            ax,
            dates,
            swing_highs,
            swing_lows
        )

        draw_support_resistance(
            ax,
            dates,
            support,
            resistance
        )

        current_price = safe_float(
            df["Close"].iloc[-1]
        )

        # Trade levels and PnL
        draw_position(
            ax,
            signal,
            dates,
            current_price
        )

        # Chart labels
        direction = (
            signal.get("direction", "")
            if signal
            else "NO ACTIVE SIGNAL"
        )

        ax.set_title(
            f"{symbol} | {timeframe} | "
            f"{direction} | PK BOT V9",
            fontsize=14,
            fontweight="bold",
            color="#202124",
            pad=14
        )

        ax.set_ylabel(
            "Price",
            fontsize=10,
            color="#333333"
        )

        ax.set_xlabel(
            "Time",
            fontsize=9,
            color="#333333"
        )

        ax.xaxis_date()

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%d %b\n%H:%M")
        )

        ax.tick_params(
            axis="both",
            labelsize=8,
            colors="#333333"
        )

        ax.grid(
            True,
            color="#dddddd",
            linewidth=0.55,
            alpha=0.65
        )

        # Avoid excessive blank space.
        ax.set_xlim(
            dates[0] - (dates[-1] - dates[0]) * 0.01,
            dates[-1] + (dates[-1] - dates[0]) * 0.09
        )

        handles, labels = ax.get_legend_handles_labels()

        if handles:
            ax.legend(
                loc="upper left",
                fontsize=8,
                framealpha=0.9
            )

        fig.tight_layout()

        if output_path:
            fig.savefig(
                output_path,
                dpi=160,
                bbox_inches="tight",
                facecolor=fig.get_facecolor()
            )

            return output_path

        buffer = io.BytesIO()

        fig.savefig(
            buffer,
            format="png",
            dpi=160,
            bbox_inches="tight",
            facecolor=fig.get_facecolor()
        )

        buffer.seek(0)

        return buffer

    except Exception:
        logger.exception("Chart generation failed")
        return None

    finally:
        if fig is not None:
            plt.close(fig)


# ------------------------------------------------------------
# TELEGRAM IMAGE BUFFER API
# ------------------------------------------------------------

def generate_chart_buffer(
    df,
    symbol="UNKNOWN",
    timeframe="UNKNOWN",
    signal=None
):
    result = generate_chart(
        df=df,
        symbol=symbol,
        timeframe=timeframe,
        signal=signal
    )

    if result is None:
        return None

    if isinstance(result, io.BytesIO):
        result.seek(0)

    return result


# ------------------------------------------------------------
# BACKWARD COMPATIBILITY
# ------------------------------------------------------------

create_chart = generate_chart
plot_chart = generate_chart
