
import os
import re
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle


CHART_DIR = "pk_v9_charts"
CHART_CANDLES = 160

RVI_LENGTH = 8
RVI_SIGNAL_LENGTH = 4
RSI_LENGTH = 14

SWING_LEFT = 3
SWING_RIGHT = 3


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

def prepare_data(frame):
    data = frame.copy()

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, errors="coerce")

    data = data.loc[~data.index.isna()].copy()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert("Asia/Dhaka")

    data.columns = [str(c).lower() for c in data.columns]

    for col in ["open", "high", "low", "close"]:
        if col not in data.columns:
            raise ValueError(f"Missing OHLC column: {col}")
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["open", "high", "low", "close"])
    data = data[~data.index.duplicated(keep="last")]

    return data.sort_index()


# --------------------------------------------------
# HEIKEN ASHI
# --------------------------------------------------

def calculate_heiken_ashi(data):
    ha = pd.DataFrame(index=data.index)

    ha["close"] = (
        data["open"] + data["high"] +
        data["low"] + data["close"]
    ) / 4

    ha_open = np.zeros(len(data))

    if len(data) == 0:
        return ha

    ha_open[0] = (
        data["open"].iloc[0] + data["close"].iloc[0]
    ) / 2

    for i in range(1, len(data)):
        ha_open[i] = (
            ha_open[i - 1] + ha["close"].iloc[i - 1]
        ) / 2

    ha["open"] = ha_open

    ha["high"] = pd.concat(
        [data["high"], ha["open"], ha["close"]], axis=1
    ).max(axis=1)

    ha["low"] = pd.concat(
        [data["low"], ha["open"], ha["close"]], axis=1
    ).min(axis=1)

    return ha[["open", "high", "low", "close"]]


# --------------------------------------------------
# RVI 8 / SIGNAL 4
# Same calculation as PK V9 indicator engine
# Drawing only - never used for signal generation
# --------------------------------------------------

def weighted_4(values):
    result = [np.nan] * len(values)

    for i in range(3, len(values)):
        window = values[i - 3:i + 1]

        if not all(np.isfinite(v) for v in window):
            continue

        result[i] = (
            values[i] +
            2 * values[i - 1] +
            2 * values[i - 2] +
            values[i - 3]
        ) / 6.0

    return result


def calculate_rvi_display(data):
    numerator = (
        data["close"] - data["open"]
    ).astype(float).tolist()

    denominator = (
        data["high"] - data["low"]
    ).astype(float).tolist()

    smooth_num = weighted_4(numerator)
    smooth_den = weighted_4(denominator)

    main = [np.nan] * len(data)

    for i in range(len(data)):
        start = i - RVI_LENGTH + 1

        if start < 0:
            continue

        n = smooth_num[start:i + 1]
        d = smooth_den[start:i + 1]

        if not all(np.isfinite(v) for v in n + d):
            continue

        denominator_sum = sum(d)

        if denominator_sum == 0:
            continue

        main[i] = sum(n) / denominator_sum

    signal = weighted_4(main)

    return (
        np.array(main, dtype=float),
        np.array(signal, dtype=float)
    )


# --------------------------------------------------
# RSI 14 - WILDER METHOD
# Drawing only
# --------------------------------------------------

def calculate_rsi(data, length=14):
    delta = data["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / length,
        min_periods=length,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / length,
        min_periods=length,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.where(avg_loss != 0, 100)
    rsi = rsi.where(avg_gain != 0, 0)

    return rsi


# --------------------------------------------------
# CONFIRMED SWINGS
# --------------------------------------------------

def find_swings(data):
    highs = []
    lows = []

    for i in range(
        SWING_LEFT,
        len(data) - SWING_RIGHT
    ):
        left_high = data["high"].iloc[i-SWING_LEFT:i]
        right_high = data["high"].iloc[i+1:i+SWING_RIGHT+1]

        left_low = data["low"].iloc[i-SWING_LEFT:i]
        right_low = data["low"].iloc[i+1:i+SWING_RIGHT+1]

        current_high = data["high"].iloc[i]
        current_low = data["low"].iloc[i]

        if (
            current_high > left_high.max()
            and current_high > right_high.max()
        ):
            highs.append((i, float(current_high)))

        if (
            current_low < left_low.min()
            and current_low < right_low.min()
        ):
            lows.append((i, float(current_low)))

    return highs, lows


# --------------------------------------------------
# ATR FOR SUPPORT / RESISTANCE TOLERANCE
# --------------------------------------------------

def calculate_atr(data, length=14):
    previous_close = data["close"].shift(1)

    tr = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    return tr.rolling(length).mean()


# --------------------------------------------------
# SUPPORT AND RESISTANCE
# Minimum 3 nearby confirmed swing touches
# --------------------------------------------------

def draw_support_resistance(ax, data, x):
    highs, lows = find_swings(data)

    atr_series = calculate_atr(data)
    atr_value = atr_series.iloc[-1]

    if not np.isfinite(atr_value) or atr_value <= 0:
        atr_value = (
            data["high"].iloc[-1] -
            data["low"].iloc[-1]
        )

    tolerance = max(
        float(atr_value) * 0.20,
        abs(float(data["close"].iloc[-1])) * 0.0001
    )

    def draw_zones(points, color, label):
        clusters = []

        for index, price in points:
            matched = False

            for cluster in clusters:
                if abs(price - cluster["center"]) <= tolerance:
                    cluster["prices"].append(price)
                    cluster["indices"].append(index)
                    cluster["center"] = float(
                        np.mean(cluster["prices"])
                    )
                    matched = True
                    break

            if not matched:
                clusters.append({
                    "center": price,
                    "prices": [price],
                    "indices": [index]
                })

        valid_clusters = [
            c for c in clusters if len(c["prices"]) >= 3
        ]

        for number, cluster in enumerate(valid_clusters):
            center = cluster["center"]

            ax.axhspan(
                center - tolerance,
                center + tolerance,
                color=color,
                alpha=0.12,
                zorder=1
            )

            ax.axhline(
                center,
                color=color,
                linewidth=1.2,
                linestyle=":",
                alpha=0.9,
                label=label if number == 0 else None,
                zorder=2
            )

            ax.text(
                x[-1],
                center,
                f" {label} {center:.5f}",
                color=color,
                fontsize=7,
                va="center",
                ha="left",
                fontweight="bold"
            )

    draw_zones(lows, "#00D68F", "SUPPORT")
    draw_zones(highs, "#FF5964", "RESISTANCE")


# --------------------------------------------------
# TRENDLINES
# --------------------------------------------------

def draw_trendlines(ax, data, x):
    swing_highs, swing_lows = find_swings(data)

    if len(swing_lows) >= 2:
        first = swing_lows[-2]
        second = swing_lows[-1]

        if second[1] > first[1]:
            slope = (
                second[1] - first[1]
            ) / (second[0] - first[0])

            end_price = (
                first[1] +
                slope * (len(data) - 1 - first[0])
            )

            ax.plot(
                [x[first[0]], x[-1]],
                [first[1], end_price],
                color="#00D68F",
                linewidth=1.8,
                linestyle="--",
                label="Uptrend",
                zorder=5
            )

    if len(swing_highs) >= 2:
        first = swing_highs[-2]
        second = swing_highs[-1]

        if second[1] < first[1]:
            slope = (
                second[1] - first[1]
            ) / (second[0] - first[0])

            end_price = (
                first[1] +
                slope * (len(data) - 1 - first[0])
            )

            ax.plot(
                [x[first[0]], x[-1]],
                [first[1], end_price],
                color="#FF5964",
                linewidth=1.8,
                linestyle="--",
                label="Downtrend",
                zorder=5
            )


# --------------------------------------------------
# ENTRY / SL / TP DRAWING
# --------------------------------------------------

def draw_trade_position(ax, x, candle_width, trade):
    try:
        entry = float(trade["entry"])
        sl = float(trade["sl"])
        tp = float(trade["tp"])

        direction = str(
            trade.get("direction", "")
        ).upper()

        is_buy = direction in ["BUY", "LONG"]

        if is_buy:
            valid = sl < entry < tp
        else:
            valid = tp < entry < sl

        if not valid:
            return

        risk = abs(entry - sl)
        reward = abs(tp - entry)

        if risk <= 0:
            return

        box_x = x[-1] + candle_width * 2
        box_width = candle_width * 10

        ax.add_patch(
            Rectangle(
                (box_x, min(entry, tp)),
                box_width,
                reward,
                facecolor="#00C781",
                edgecolor="#00C781",
                alpha=0.20
            )
        )

        ax.add_patch(
            Rectangle(
                (box_x, min(entry, sl)),
                box_width,
                risk,
                facecolor="#FF4D5A",
                edgecolor="#FF4D5A",
                alpha=0.20
            )
        )

        ax.plot(
            [box_x - candle_width, box_x + box_width],
            [entry, entry],
            color="#42B8FF",
            linewidth=1.5
        )

        ax.plot(
            [box_x, box_x + box_width],
            [tp, tp],
            color="#00D68F",
            linestyle="--"
        )

        ax.plot(
            [box_x, box_x + box_width],
            [sl, sl],
            color="#FF5964",
            linestyle="--"
        )

        label_x = box_x + box_width + candle_width

        ax.text(
            label_x, tp,
            f"TP {tp:.5f}",
            color="#00D68F",
            fontsize=8,
            va="center"
        )

        ax.text(
            label_x, entry,
            f"ENTRY {entry:.5f}",
            color="#42B8FF",
            fontsize=8,
            va="center"
        )

        ax.text(
            label_x, sl,
            f"SL {sl:.5f}",
            color="#FF5964",
            fontsize=8,
            va="center"
        )

        summary = (
            f"TARGET: +{reward / entry * 100:.2f}%\n"
            f"RISK: -{risk / entry * 100:.2f}%\n"
            f"R:R 1:{reward / risk:.2f}"
        )

        ax.text(
            0.985, 0.97, summary,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="#182235",
                edgecolor="#35445D"
            )
        )

    except Exception as error:
        print("TRADE DRAWING ERROR:", error)


# --------------------------------------------------
# CHART PANELS: PRICE + RVI + RSI
# --------------------------------------------------

def create_chart(frame, trade):
    fig = None

    try:
        data = prepare_data(frame)

        if len(data) < 40:
            raise ValueError("Not enough candles for indicators")

        data = data.tail(CHART_CANDLES).copy()

        ha = calculate_heiken_ashi(data)

        rvi_main, rvi_signal = calculate_rvi_display(data)
        rsi = calculate_rsi(data, RSI_LENGTH)

        x = mdates.date2num(
            data.index.to_pydatetime()
        )

        candle_width = (
            np.median(np.diff(x)) * 0.65
            if len(x) > 1 else 0.01
        )

        fig, (ax, ax_rvi, ax_rsi) = plt.subplots(
            3, 1,
            figsize=(17, 11),
            dpi=120,
            sharex=True,
            gridspec_kw={
                "height_ratios": [6, 2, 2],
                "hspace": 0.08
            }
        )

        fig.patch.set_facecolor("#0B1220")

        for panel in [ax, ax_rvi, ax_rsi]:
            panel.set_facecolor("#0B1220")
            panel.tick_params(
                axis="both",
                colors="#D0D7E2",
                labelsize=8
            )
            panel.grid(
                True,
                color="#263247",
                linestyle=":",
                linewidth=0.5,
                alpha=0.45
            )

            for spine in panel.spines.values():
                spine.set_color("#263247")

        # HEIKEN ASHI CANDLES
        for i in range(len(ha)):
            op = ha["open"].iloc[i]
            cl = ha["close"].iloc[i]
            hi = ha["high"].iloc[i]
            lo = ha["low"].iloc[i]

            color = (
                "#00C781" if cl >= op else "#FF4D5A"
            )

            ax.plot(
                [x[i], x[i]], [lo, hi],
                color=color,
                linewidth=1.0,
                zorder=3
            )

            body_height = max(abs(cl - op), 0.000001)

            ax.add_patch(
                Rectangle(
                    (x[i] - candle_width / 2, min(op, cl)),
                    candle_width,
                    body_height,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.5,
                    zorder=4
                )
            )

        # SUPPORT / RESISTANCE
        draw_support_resistance(ax, data, x)

        # TRENDLINES
        draw_trendlines(ax, data, x)

        # ENTRY / SL / TP
        draw_trade_position(
            ax, x, candle_width, trade
        )

        # PRICE PANEL
        symbol = trade.get(
            "symbol", trade.get("pair", "MARKET")
        )

        timeframe = trade.get("timeframe", "")
        direction = trade.get("direction", "")

        ax.set_title(
            f"PK BOT V9 | {symbol} | {timeframe} | {direction}",
            color="white",
            fontsize=14,
            fontweight="bold",
            pad=12
        )

        ax.set_ylabel("Price", color="white")

        # RVI PANEL
        ax_rvi.plot(
            x, rvi_main,
            color="#42B8FF",
            linewidth=1.5,
            label="RVI Main (8)"
        )

        ax_rvi.plot(
            x, rvi_signal,
            color="#FFB84D",
            linewidth=1.3,
            label="RVI Signal (4)"
        )

        ax_rvi.axhline(
            0,
            color="#AAB4C3",
            linewidth=0.8,
            linestyle=":"
        )

        ax_rvi.set_ylabel("RVI", color="white")

        ax_rvi.legend(
            loc="upper left",
            facecolor="#182235",
            edgecolor="#35445D",
            labelcolor="white",
            fontsize=8
        )

        # RSI PANEL
        ax_rsi.plot(
            x, rsi.values,
            color="#C792EA",
            linewidth=1.5,
            label="RSI (14)"
        )

        ax_rsi.axhline(
            70,
            color="#FF5964",
            linewidth=0.9,
            linestyle="--",
            label="Overbought 70"
        )

        ax_rsi.axhline(
            50,
            color="#AAB4C3",
            linewidth=0.7,
            linestyle=":"
        )

        ax_rsi.axhline(
            30,
            color="#00D68F",
            linewidth=0.9,
            linestyle="--",
            label="Oversold 30"
        )

        ax_rsi.set_ylim(0, 100)
        ax_rsi.set_ylabel("RSI (14)", color="white")

        ax_rsi.legend(
            loc="upper left",
            facecolor="#182235",
            edgecolor="#35445D",
            labelcolor="white",
            fontsize=8
        )

        # TIME AXIS
        ax_rsi.set_xlabel(
            "Bangladesh Standard Time (UTC+6)",
            color="white"
        )

        ax_rsi.xaxis_date()

        ax_rsi.xaxis.set_major_formatter(
            mdates.DateFormatter(
                "%d %b %H:%M",
                tz=data.index.tz
            )
        )

        # AUTO-FIT PRICE INCLUDING TRADE LEVELS
        price_values = [
            float(data["high"].min()),
            float(data["low"].min()),
            float(data["high"].max()),
            float(data["low"].max())
        ]

        for key in ["entry", "sl", "tp"]:
            if key in trade:
                price_values.append(float(trade[key]))

        price_min = min(price_values)
        price_max = max(price_values)
        price_padding = max(
            (price_max - price_min) * 0.08,
            abs(price_max) * 0.0005
        )

        ax.set_ylim(
            price_min - price_padding,
            price_max + price_padding
        )

        ax.set_xlim(
            x[0] - candle_width,
            x[-1] + candle_width * 18
        )

        fig.autofmt_xdate(rotation=25)
        plt.tight_layout()

        os.makedirs(CHART_DIR, exist_ok=True)

        safe_symbol = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            str(symbol)
        )

        safe_tf = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            str(timeframe)
        )

        safe_direction = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            str(direction)
        )

        trade_id = str(
            trade.get("trade_id", trade.get("signal_id", ""))
        )

        safe_id = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            trade_id
        )[-20:]

        filename = (
            f"{safe_symbol}_{safe_tf}_"
            f"{safe_direction}_{safe_id}_chart.png"
        )

        chart_path = os.path.join(
            CHART_DIR, filename
        )

        fig.savefig(
            chart_path,
            facecolor=fig.get_facecolor(),
            bbox_inches="tight"
        )

        plt.close(fig)
        fig = None

        print("CHART CREATED:", chart_path)

        return chart_path

    except Exception as error:
        print("CHART GENERATION ERROR:", str(error))

        if fig is not None:
            plt.close(fig)

        return None


# --------------------------------------------------
# MAIN ENGINE COMPATIBILITY
# --------------------------------------------------

def generate_signal_chart(candles, trade):
    try:
        frame = pd.DataFrame(candles)

        if "time" in frame.columns:
            frame["time"] = pd.to_datetime(
                frame["time"],
                errors="coerce",
                utc=True
            )
            frame = frame.set_index("time")

        return create_chart(frame, trade)

    except Exception as error:
        print("SIGNAL CHART ERROR:", str(error))
        return None
