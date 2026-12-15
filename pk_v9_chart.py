
# ============================================================
# PK BOT V9 — CHART GENERATOR
# ============================================================

import os
import io
import math
import logging

import numpy as np
import pandas as pd
import mplfinance as mpf

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from pk_v9_config import (
    CHART_CANDLE_COUNT,
    DRAW_HEIKEN_ASHI,
    DRAW_EMA,
    DRAW_RVI,
    DRAW_RSI,
    DRAW_MACD,
    DRAW_SUPPORT_RESISTANCE,
    DRAW_TRENDLINES,
)

from pk_v9_indicators import calculate_all_indicators
from pk_v9_swing import detect_swings

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def safe_float(value):

    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def prepare_chart_data(df):

    if df is None or df.empty:
        raise ValueError("No chart data")

    df = df.copy()

    required = ["Open", "High", "Low", "Close"]

    for col in required:

        if col not in df.columns:
            raise ValueError(f"Missing chart column: {col}")

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(subset=required)

    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    if len(df) < 30:
        raise ValueError("Insufficient candles")

    df = calculate_all_indicators(df)

    df = detect_swings(df)

    return df.tail(CHART_CANDLE_COUNT).copy()


# ------------------------------------------------------------
# HEIKEN ASHI CANDLES
# ------------------------------------------------------------

def draw_heiken_ashi(ax, df):

    x = np.arange(len(df))

    width = 0.62

    for i, (_, candle) in enumerate(df.iterrows()):

        open_price = safe_float(candle["HA_Open"])
        close_price = safe_float(candle["HA_Close"])
        high_price = safe_float(candle["HA_High"])
        low_price = safe_float(candle["HA_Low"])

        if None in (
            open_price,
            close_price,
            high_price,
            low_price
        ):
            continue

        bullish = close_price >= open_price

        candle_color = (
            "#26a69a" if bullish else "#ef5350"
        )

        ax.vlines(
            i,
            low_price,
            high_price,
            color=candle_color,
            linewidth=1
        )

        body_bottom = min(open_price, close_price)

        body_height = max(
            abs(close_price - open_price),
            1e-10
        )

        ax.add_patch(
            Rectangle(
                (i - width / 2, body_bottom),
                width,
                body_height,
                facecolor=candle_color,
                edgecolor=candle_color,
                linewidth=0.7
            )
        )


# ------------------------------------------------------------
# TRENDLINES
# ------------------------------------------------------------

def draw_trendlines(ax, df):

    if not DRAW_TRENDLINES:
        return

    highs = df["SWING_HIGH"].dropna()
    lows = df["SWING_LOW"].dropna()

    def draw_line(series, color):

        if len(series) < 2:
            return

        first = series.iloc[-2]
        last = series.iloc[-1]

        x1 = df.index.get_loc(first.name)
        x2 = df.index.get_loc(last.name)

        y1 = float(first)
        y2 = float(last)

        if x2 <= x1:
            return

        slope = (y2 - y1) / (x2 - x1)

        x_end = len(df) - 1

        y_end = y1 + slope * (x_end - x1)

        ax.plot(
            [x1, x_end],
            [y1, y_end],
            color=color,
            linewidth=1.3,
            linestyle="--",
            alpha=0.85
        )

    draw_line(highs, "#ff9800")
    draw_line(lows, "#26a69a")


# ------------------------------------------------------------
# SUPPORT / RESISTANCE
# ------------------------------------------------------------

def draw_support_resistance(ax, df):

    if not DRAW_SUPPORT_RESISTANCE:
        return

    support = df["SWING_LOW"].dropna()
    resistance = df["SWING_HIGH"].dropna()

    if not support.empty:

        level = float(support.iloc[-1])

        ax.axhline(
            level,
            color="#26a69a",
            linestyle=":",
            linewidth=1.2,
            label=f"Support {level:.5f}"
        )

    if not resistance.empty:

        level = float(resistance.iloc[-1])

        ax.axhline(
            level,
            color="#ef5350",
            linestyle=":",
            linewidth=1.2,
            label=f"Resistance {level:.5f}"
        )


# ------------------------------------------------------------
# TRADE LEVELS
# ------------------------------------------------------------

def draw_trade_levels(ax, signal):

    if not signal:
        return

    levels = [
        ("entry", "ENTRY", "#2196f3"),
        ("sl", "SL", "#ef5350"),
        ("tp1", "TP1", "#26a69a"),
    ]

    for key, label, color in levels:

        value = safe_float(signal.get(key))

        if value is None:
            continue

        ax.axhline(
            value,
            color=color,
            linewidth=1.3,
            linestyle="--",
            label=f"{label}: {value:.5f}"
        )


# ------------------------------------------------------------
# PNL CALCULATION
# ------------------------------------------------------------

def calculate_chart_pnl(signal, current_price):

    if not signal:
        return None

    entry = safe_float(
        signal.get("entry", signal.get("entry_reference"))
    )

    current = safe_float(current_price)

    if entry is None or current is None:
        return None

    direction = str(
        signal.get("direction", "")
    ).upper()

    if direction == "BUY":
        pnl = current - entry

    elif direction == "SELL":
        pnl = entry - current

    else:
        return None

    percentage = (pnl / entry) * 100

    return {
        "pnl": pnl,
        "percentage": percentage,
        "positive": pnl >= 0,
    }


# ------------------------------------------------------------
# INDICATOR PANELS
# ------------------------------------------------------------

def add_indicator_panels(fig, axes, df):

    # mplfinance panel order:
    # Main chart = 0
    # Additional panels = 1, 2, 3

    panel = 1

    if DRAW_RVI:

        ax = axes[panel]

        ax.plot(
            df["RVI_MAIN"].values,
            label="RVI Main",
            linewidth=1.2
        )

        ax.plot(
            df["RVI_SIGNAL"].values,
            label="RVI Signal",
            linewidth=1
        )

        ax.axhline(0, linestyle="--", linewidth=0.7)

        ax.set_ylabel("RVI")
        ax.legend(loc="upper left", fontsize=7)

        panel += 1

    if DRAW_RSI:

        ax = axes[panel]

        ax.plot(
            df["RSI14"].values,
            label="RSI (14)",
            linewidth=1.2
        )

        ax.axhline(70, linestyle="--", linewidth=0.7)
        ax.axhline(30, linestyle="--", linewidth=0.7)

        ax.set_ylim(0, 100)
        ax.set_ylabel("RSI")
        ax.legend(loc="upper left", fontsize=7)

        panel += 1

    if DRAW_MACD:

        ax = axes[panel]

        ax.plot(
            df["MACD"].values,
            label="MACD",
            linewidth=1.1
        )

        ax.plot(
            df["MACD_SIGNAL"].values,
            label="Signal",
            linewidth=1
        )

        histogram = df["MACD_HIST"].values

        ax.bar(
            np.arange(len(histogram)),
            histogram,
            alpha=0.35,
            width=0.7,
            label="Histogram"
        )

        ax.axhline(0, linewidth=0.7)

        ax.set_ylabel("MACD")
        ax.legend(loc="upper left", fontsize=7)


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

    try:

        df = prepare_chart_data(df)

        if output_path is None:

            safe_symbol = str(symbol).replace("/", "_")

            output_path = (
                f"pk_v9_{safe_symbol}_{timeframe}.png"
            )

        panel_count = 1

        if DRAW_RVI:
            panel_count += 1

        if DRAW_RSI:
            panel_count += 1

        if DRAW_MACD:
            panel_count += 1

        panel_ratios = [5]

        if DRAW_RVI:
            panel_ratios.append(1.5)

        if DRAW_RSI:
            panel_ratios.append(1.5)

        if DRAW_MACD:
            panel_ratios.append(1.8)

        plot_df = df.copy()

        plot_df.index = pd.to_datetime(plot_df.index)

        if DRAW_HEIKEN_ASHI:

            plot_df["Open"] = plot_df["HA_Open"]
            plot_df["High"] = plot_df["HA_High"]
            plot_df["Low"] = plot_df["HA_Low"]
            plot_df["Close"] = plot_df["HA_Close"]

        add_plots = []

        if DRAW_EMA:

            add_plots.append(
                mpf.make_addplot(
                    df["EMA21"],
                    panel=0,
                    color="#f5c542",
                    width=1.2
                )
            )

        fig, axes = mpf.plot(
            plot_df,
            type="candle",
            style="charles",
            volume=False,
            addplot=add_plots if add_plots else None,
            panel_ratios=panel_ratios,
            num_panels=panel_count,
            figsize=(16, 11),
            title=f"{symbol} | {timeframe} | PK BOT V9",
            returnfig=True,
            warn_too_much_data=1000,
        )

        main_ax = axes[0]

        if DRAW_SUPPORT_RESISTANCE:
            draw_support_resistance(main_ax, df)

        if DRAW_TRENDLINES:
            draw_trendlines(main_ax, df)

        draw_trade_levels(main_ax, signal)

        current_price = float(df["Close"].iloc[-1])

        pnl_data = calculate_chart_pnl(
            signal,
            current_price
        )

        if pnl_data is not None:

            pnl_text = (
                f"PNL: {pnl_data['pnl']:+.5f} "
                f"({pnl_data['percentage']:+.2f}%)"
            )

            pnl_color = (
                "#26a69a"
                if pnl_data["positive"]
                else "#ef5350"
            )

            main_ax.text(
                0.02,
                0.96,
                pnl_text,
                transform=main_ax.transAxes,
                color="white",
                fontsize=10,
                fontweight="bold",
                verticalalignment="top",
                bbox={
                    "facecolor": pnl_color,
                    "alpha": 0.9,
                    "pad": 5
                }
            )

        if signal:

            direction = signal.get("direction", "")

            main_ax.set_title(
                f"{symbol} | {timeframe} | "
                f"{direction} | PK BOT V9"
            )

        add_indicator_panels(
            fig,
            axes,
            df
        )

        fig.savefig(
            output_path,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

        if not os.path.exists(output_path):
            raise RuntimeError("Chart file was not created")

        return output_path

    except Exception as error:

        logger.exception(
            "Chart generation failed: %s",
            error
        )

        return None


# ------------------------------------------------------------
# IMAGE BUFFER
# ------------------------------------------------------------

def generate_chart_buffer(
    df,
    symbol="UNKNOWN",
    timeframe="UNKNOWN",
    signal=None
):

    path = generate_chart(
        df,
        symbol,
        timeframe,
        signal
    )

    if path is None:
        return None

    try:

        with open(path, "rb") as image_file:
            return io.BytesIO(image_file.read())

    except OSError:

        logger.exception("Unable to read generated chart")

        return None


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

create_chart = generate_chart
plot_chart = generate_chart
