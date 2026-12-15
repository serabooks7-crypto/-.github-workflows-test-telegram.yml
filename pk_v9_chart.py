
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
CHART_CANDLES = 75

RVI_LENGTH = 8
RVI_SIGNAL_LENGTH = 4
RSI_LENGTH = 14
EMA_LENGTH = 51

SWING_LEFT = 3
SWING_RIGHT = 3
MIN_STRONG_TOUCHES = 3


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

def prepare_data(frame):
    data = frame.copy()

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(
            data.index, errors="coerce", utc=True
        )

    data = data.loc[~data.index.isna()].copy()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert("Asia/Dhaka")

    data.columns = [str(c).lower() for c in data.columns]

    for col in ["open", "high", "low", "close"]:
        if col not in data.columns:
            raise ValueError(f"Missing OHLC column: {col}")

        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=["open", "high", "low", "close"]
    )

    data = data[
        (data["high"] >= data["low"]) &
        (data["high"] >= data[["open", "close"]].max(axis=1)) &
        (data["low"] <= data[["open", "close"]].min(axis=1))
    ]

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    return data.sort_index()


# --------------------------------------------------
# HEIKEN ASHI
# --------------------------------------------------

def calculate_heiken_ashi(data):
    ha = pd.DataFrame(index=data.index)

    ha["close"] = (
        data["open"] +
        data["high"] +
        data["low"] +
        data["close"]
    ) / 4

    if len(data) == 0:
        return ha

    ha_open = np.zeros(len(data))

    ha_open[0] = (
        data["open"].iloc[0] +
        data["close"].iloc[0]
    ) / 2

    for i in range(1, len(data)):
        ha_open[i] = (
            ha_open[i - 1] +
            ha["close"].iloc[i - 1]
        ) / 2

    ha["open"] = ha_open

    ha["high"] = pd.concat(
        [
            data["high"],
            ha["open"],
            ha["close"]
        ],
        axis=1
    ).max(axis=1)

    ha["low"] = pd.concat(
        [
            data["low"],
            ha["open"],
            ha["close"]
        ],
        axis=1
    ).min(axis=1)

    return ha[
        ["open", "high", "low", "close"]
    ]


# --------------------------------------------------
# WEIGHTED SMOOTHING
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


# --------------------------------------------------
# RVI 8 / SIGNAL 4
# DRAWING ONLY
# --------------------------------------------------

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
# RSI 14
# DRAWING ONLY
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
# EMA 51
# DRAWING ONLY - HEIKEN ASHI CLOSE
# --------------------------------------------------

def calculate_ema51(ha):
    return ha["close"].ewm(
        span=EMA_LENGTH,
        adjust=False,
        min_periods=EMA_LENGTH
    ).mean()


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
        left_high = data["high"].iloc[
            i - SWING_LEFT:i
        ]

        right_high = data["high"].iloc[
            i + 1:i + SWING_RIGHT + 1
        ]

        left_low = data["low"].iloc[
            i - SWING_LEFT:i
        ]

        right_low = data["low"].iloc[
            i + 1:i + SWING_RIGHT + 1
        ]

        current_high = data["high"].iloc[i]
        current_low = data["low"].iloc[i]

        if (
            current_high > left_high.max()
            and current_high > right_high.max()
        ):
            highs.append(
                (i, float(current_high))
            )

        if (
            current_low < left_low.min()
            and current_low < right_low.min()
        ):
            lows.append(
                (i, float(current_low))
            )

    return highs, lows


# --------------------------------------------------
# ATR 14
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

    return tr.rolling(
        length,
        min_periods=length
    ).mean()


# --------------------------------------------------
# STRONG SUPPORT / RESISTANCE
# MINIMUM 3 SWING TOUCHES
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

    def cluster_points(points):
        clusters = []

        for index, price in points:
            matched = False

            for cluster in clusters:
                if abs(
                    price - cluster["center"]
                ) <= tolerance:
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

        return [
            c for c in clusters
            if len(c["prices"]) >= MIN_STRONG_TOUCHES
        ]

    support_clusters = cluster_points(lows)
    resistance_clusters = cluster_points(highs)

    for cluster in support_clusters:
        center = cluster["center"]

        ax.axhspan(
            center - tolerance,
            center + tolerance,
            facecolor="#16A36A",
            edgecolor="#087D4D",
            linewidth=0.8,
            alpha=0.16,
            zorder=1
        )

        ax.axhline(
            center,
            color="#087D4D",
            linewidth=1.3,
            linestyle="--",
            zorder=2
        )

        ax.text(
            x[-1] + 1,
            center,
            f"STRONG SUPPORT {center:.5f}",
            color="#087D4D",
            fontsize=7,
            fontweight="bold",
            va="center"
        )

    for cluster in resistance_clusters:
        center = cluster["center"]

        ax.axhspan(
            center - tolerance,
            center + tolerance,
            facecolor="#E84A5F",
            edgecolor="#C52D43",
            linewidth=0.8,
            alpha=0.14,
            zorder=1
        )

        ax.axhline(
            center,
            color="#C52D43",
            linewidth=1.3,
            linestyle="--",
            zorder=2
        )

        ax.text(
            x[-1] + 1,
            center,
            f"STRONG RESISTANCE {center:.5f}",
            color="#C52D43",
            fontsize=7,
            fontweight="bold",
            va="center"
        )


# --------------------------------------------------
# TRENDLINES
# --------------------------------------------------

def draw_trendlines(ax, data, x):
    swing_highs, swing_lows = find_swings(data)

    if len(swing_lows) >= 2:
        first = swing_lows[-2]
        second = swing_lows[-1]

        if (
            second[1] > first[1]
            and second[0] > first[0]
        ):
            slope = (
                second[1] - first[1]
            ) / (
                second[0] - first[0]
            )

            end_price = (
                first[1] +
                slope * (len(data) - 1 - first[0])
            )

            ax.plot(
                [x[first[0]], x[-1]],
                [first[1], end_price],
                color="#087D4D",
                linewidth=2,
                linestyle="-",
                label="Uptrend Line",
                zorder=6
            )

    if len(swing_highs) >= 2:
        first = swing_highs[-2]
        second = swing_highs[-1]

        if (
            second[1] < first[1]
            and second[0] > first[0]
        ):
            slope = (
                second[1] - first[1]
            ) / (
                second[0] - first[0]
            )

            end_price = (
                first[1] +
                slope * (len(data) - 1 - first[0])
            )

            ax.plot(
                [x[first[0]], x[-1]],
                [first[1], end_price],
                color="#C52D43",
                linewidth=2,
                linestyle="-",
                label="Downtrend Line",
                zorder=6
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
                facecolor="#16A36A",
                edgecolor="#087D4D",
                alpha=0.15,
                zorder=3
            )
        )

        ax.add_patch(
            Rectangle(
                (box_x, min(entry, sl)),
                box_width,
                risk,
                facecolor="#E84A5F",
                edgecolor="#C52D43",
                alpha=0.15,
                zorder=3
            )
        )

        ax.plot(
            [box_x - candle_width, box_x + box_width],
            [entry, entry],
            color="#1673C9",
            linewidth=1.5
        )

        ax.plot(
            [box_x, box_x + box_width],
            [tp, tp],
            color="#087D4D",
            linestyle="--"
        )

        ax.plot(
            [box_x, box_x + box_width],
            [sl, sl],
            color="#C52D43",
            linestyle="--"
        )

        label_x = box_x + box_width + candle_width

        ax.text(
            label_x, tp,
            f"TP {tp:.5f}",
            color="#087D4D",
            fontsize=8,
            va="center"
        )

        ax.text(
            label_x, entry,
            f"ENTRY {entry:.5f}",
            color="#1673C9",
            fontsize=8,
            va="center"
        )

        ax.text(
            label_x, sl,
            f"SL {sl:.5f}",
            color="#C52D43",
            fontsize=8,
            va="center"
        )

        summary = (
            f"TARGET: +{reward / entry * 100:.2f}%\n"
            f"RISK: -{risk / entry * 100:.2f}%\n"
            f"R:R 1:{reward / risk:.2f}"
        )

        ax.text(
            0.985, 0.97,
            summary,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#17212F",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="white",
                edgecolor="#AAB4C3"
            )
        )

    except Exception as error:
        print("TRADE DRAWING ERROR:", error)


# --------------------------------------------------
# WHITE CHART STYLE
# --------------------------------------------------

def style_panel(panel):
    panel.set_facecolor("white")

    panel.tick_params(
        axis="both",
        colors="#333333",
        labelsize=8
    )

    panel.grid(
        True,
        color="#D9DEE5",
        linestyle=":",
        linewidth=0.6,
        alpha=0.8
    )

    for spine in panel.spines.values():
        spine.set_color("#AAB4C3")


# --------------------------------------------------
# MAIN CHART
# PRICE + RVI + RSI
# --------------------------------------------------

def create_chart(frame, trade):
    fig = None

    try:
        full_data = prepare_data(frame)

        if len(full_data) < 40:
            raise ValueError(
                "Not enough candles for chart indicators"
            )

        # Calculate indicators on full available history.
        # This prevents EMA/RVI/RSI warm-up errors
        # caused by calculating only on the last 75 candles.

        full_ha = calculate_heiken_ashi(full_data)

        full_rvi_main, full_rvi_signal = (
            calculate_rvi_display(full_data)
        )

        full_rsi = calculate_rsi(
            full_data, RSI_LENGTH
        )

        full_ema = calculate_ema51(full_ha)

        # Keep exactly the last 75 available candles.
        data = full_data.tail(CHART_CANDLES).copy()
        ha = full_ha.tail(CHART_CANDLES).copy()

        rvi_main = full_rvi_main[-len(data):]
        rvi_signal = full_rvi_signal[-len(data):]

        rsi = full_rsi.tail(len(data))
        ema51 = full_ema.tail(len(data))

        if len(data) < CHART_CANDLES:
            print(
                f"WARNING: Only {len(data)} valid candles available; "
                f"{CHART_CANDLES} requested."
            )

        # Categorical positions prevent visual gaps
        # when source timestamps contain missing intervals.
        x = np.arange(len(data), dtype=float)

        candle_width = 0.62

        fig, (ax, ax_rvi, ax_rsi) = plt.subplots(
            3, 1,
            figsize=(18, 12),
            dpi=130,
            sharex=True,
            gridspec_kw={
                "height_ratios": [6, 2, 2],
                "hspace": 0.08
            }
        )

        fig.patch.set_facecolor("white")

        for panel in [ax, ax_rvi, ax_rsi]:
            style_panel(panel)

        # ------------------------------------------
        # HEIKEN ASHI CANDLES
        # ------------------------------------------

        for i in range(len(ha)):
            op = float(ha["open"].iloc[i])
            cl = float(ha["close"].iloc[i])
            hi = float(ha["high"].iloc[i])
            lo = float(ha["low"].iloc[i])

            color = (
                "#16A36A" if cl >= op
                else "#E84A5F"
            )

            ax.plot(
                [x[i], x[i]],
                [lo, hi],
                color=color,
                linewidth=1.0,
                zorder=4
            )

            body_height = max(
                abs(cl - op),
                abs(cl) * 0.000001
            )

            ax.add_patch(
                Rectangle(
                    (
                        x[i] - candle_width / 2,
                        min(op, cl)
                    ),
                    candle_width,
                    body_height,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.5,
                    zorder=5
                )
            )

        # ------------------------------------------
        # EMA 51
        # ------------------------------------------

        ax.plot(
            x,
            ema51.values,
            color="#1769AA",
            linewidth=1.8,
            label="EMA 51",
            zorder=7
        )

        # ------------------------------------------
        # STRONG SUPPORT / RESISTANCE
        # ------------------------------------------

        draw_support_resistance(
            ax, data, x
        )

        # ------------------------------------------
        # TRENDLINES
        # ------------------------------------------

        draw_trendlines(
            ax, data, x
        )

        # ------------------------------------------
        # ENTRY / SL / TP
        # ------------------------------------------

        draw_trade_position(
            ax, x, candle_width, trade
        )

        # ------------------------------------------
        # PRICE PANEL
        # ------------------------------------------

        symbol = trade.get(
            "symbol",
            trade.get("pair", "MARKET")
        )

        timeframe = trade.get(
            "timeframe", ""
        )

        direction = trade.get(
            "direction", ""
        )

        ax.set_title(
            f"PK BOT V9 | {symbol} | {timeframe} | {direction}",
            color="#17212F",
            fontsize=14,
            fontweight="bold",
            pad=12
        )

        ax.set_ylabel(
            "Heiken Ashi Price",
            color="#333333"
        )

        ax.legend(
            loc="upper left",
            facecolor="white",
            edgecolor="#AAB4C3",
            labelcolor="#17212F",
            fontsize=8
        )

        # ------------------------------------------
        # RVI PANEL
        # ------------------------------------------

        ax_rvi.plot(
            x,
            rvi_main,
            color="#1673C9",
            linewidth=1.5,
            label="RVI Main (8)"
        )

        ax_rvi.plot(
            x,
            rvi_signal,
            color="#E69500",
            linewidth=1.3,
            label="RVI Signal (4)"
        )

        ax_rvi.axhline(
            0,
            color="#777777",
            linewidth=0.8,
            linestyle=":"
        )

        ax_rvi.set_ylabel(
            "RVI",
            color="#333333"
        )

        ax_rvi.legend(
            loc="upper left",
            facecolor="white",
            edgecolor="#AAB4C3",
            labelcolor="#17212F",
            fontsize=8
        )

        # ------------------------------------------
        # RSI PANEL
        # ------------------------------------------

        ax_rsi.plot(
            x,
            rsi.values,
            color="#8A45B8",
            linewidth=1.5,
            label="RSI (14)"
        )

        ax_rsi.axhline(
            70,
            color="#D64545",
            linewidth=0.9,
            linestyle="--",
            label="Overbought 70"
        )

        ax_rsi.axhline(
            50,
            color="#777777",
            linewidth=0.7,
            linestyle=":"
        )

        ax_rsi.axhline(
            30,
            color="#168A58",
            linewidth=0.9,
            linestyle="--",
            label="Oversold 30"
        )

        ax_rsi.set_ylim(0, 100)

        ax_rsi.set_ylabel(
            "RSI (14)",
            color="#333333"
        )

        ax_rsi.legend(
            loc="upper left",
            facecolor="white",
            edgecolor="#AAB4C3",
            labelcolor="#17212F",
            fontsize=8
        )

        # ------------------------------------------
        # TIME AXIS
        # ------------------------------------------

        tick_count = min(10, len(data))

        tick_positions = np.unique(
            np.linspace(
                0,
                len(data) - 1,
                tick_count,
                dtype=int
            )
        )

        tick_labels = [
            data.index[i].strftime("%d %b\n%H:%M")
            for i in tick_positions
        ]

        ax_rsi.set_xticks(tick_positions)
        ax_rsi.set_xticklabels(
            tick_labels,
            rotation=0,
            fontsize=8,
            color="#333333"
        )

        ax_rsi.set_xlabel(
            "Bangladesh Standard Time (UTC+6)",
            color="#333333"
        )

        # ------------------------------------------
        # PRICE AUTO FIT
        # ------------------------------------------

        price_values = [
            float(ha["high"].min()),
            float(ha["low"].min()),
            float(ha["high"].max()),
            float(ha["low"].max())
        ]

        if ema51.notna().any():
            price_values.extend(
                [
                    float(ema51.min()),
                    float(ema51.max())
                ]
            )

        for key in ["entry", "sl", "tp"]:
            if key in trade:
                try:
                    price_values.append(
                        float(trade[key])
                    )
                except (TypeError, ValueError):
                    pass

        price_min = min(price_values)
        price_max = max(price_values)

        price_padding = max(
            (price_max - price_min) * 0.10,
            abs(price_max) * 0.0005
        )

        ax.set_ylim(
            price_min - price_padding,
            price_max + price_padding
        )

        # 75 candles + room for trade annotations.
        ax.set_xlim(
            -0.8,
            len(data) + 14
        )

        # ------------------------------------------
        # FINAL LAYOUT
        # ------------------------------------------

        fig.subplots_adjust(
            left=0.08,
            right=0.96,
            top=0.95,
            bottom=0.09,
            hspace=0.10
        )

        os.makedirs(
            CHART_DIR,
            exist_ok=True
        )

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
            trade.get(
                "trade_id",
                trade.get("signal_id", "")
            )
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
            CHART_DIR,
            filename
        )

        fig.savefig(
            chart_path,
            facecolor="white",
            edgecolor="white",
            bbox_inches="tight",
            dpi=130
        )

        plt.close(fig)
        fig = None

        print(
            f"CHART CREATED: {chart_path} | "
            f"CANDLES: {len(data)} | "
            f"TYPE: HEIKEN ASHI | "
            f"EMA: 51 | WHITE BACKGROUND"
        )

        return chart_path

    except Exception as error:
        print(
            "CHART GENERATION ERROR:",
            str(error)
        )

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

        return create_chart(
            frame,
            trade
        )

    except Exception as error:
        print(
            "SIGNAL CHART ERROR:",
            str(error)
        )

        return None
