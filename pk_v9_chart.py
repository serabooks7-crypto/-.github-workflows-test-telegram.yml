
import os
import re
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle


# =========================================================
# PK BOT V9 - COMPLETE CHART ENGINE
# =========================================================

CHART_DIR = "pk_v9_charts"
CHART_CANDLES = 160

SWING_LEFT = 3
SWING_RIGHT = 3

BD_TZ = "Asia/Dhaka"


# =========================================================
# 1. DATA PREPARATION
# =========================================================

def prepare_data(candles):

    if isinstance(candles, pd.DataFrame):
        data = candles.copy()

    else:
        data = pd.DataFrame(candles)

        if "time" in data.columns:
            data.index = pd.to_datetime(
                data["time"],
                errors="coerce",
                utc=True
            )

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(
            data.index,
            errors="coerce",
            utc=True
        )

    data = data.loc[~data.index.isna()].copy()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(BD_TZ)

    data.columns = [
        str(c).lower() for c in data.columns
    ]

    required = ["open", "high", "low", "close"]

    for col in required:
        if col not in data.columns:
            raise ValueError(
                f"Missing OHLC column: {col}"
            )

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(subset=required)

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    return data.sort_index()


# =========================================================
# 2. HEIKEN ASHI
# =========================================================

def calculate_heiken_ashi(data):

    ha = pd.DataFrame(index=data.index)

    if data.empty:
        return ha

    ha["close"] = (
        data["open"] +
        data["high"] +
        data["low"] +
        data["close"]
    ) / 4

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


# =========================================================
# 3. CONFIRMED SWINGS - 3 LEFT + 3 RIGHT
# =========================================================

def find_swings(data):

    highs = []
    lows = []

    for i in range(
        SWING_LEFT,
        len(data) - SWING_RIGHT
    ):

        current_high = float(
            data["high"].iloc[i]
        )

        current_low = float(
            data["low"].iloc[i]
        )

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

        if (
            current_high > left_high.max()
            and current_high > right_high.max()
        ):
            highs.append((i, current_high))

        if (
            current_low < left_low.min()
            and current_low < right_low.min()
        ):
            lows.append((i, current_low))

    return highs, lows


# =========================================================
# 4. ATR
# =========================================================

def calculate_atr(data, period=14):

    previous_close = data["close"].shift(1)

    tr = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(
        period,
        min_periods=1
    ).mean()

    return atr


# =========================================================
# 5. TRENDLINES
# =========================================================

def draw_trendlines(ax, x, highs, lows):

    # Higher Low trendline

    if len(lows) >= 2:

        first = lows[-2]
        second = lows[-1]

        if second[1] > first[1]:

            ax.plot(
                [x[first[0]], x[second[0]]],
                [first[1], second[1]],
                color="#008C68",
                linewidth=2,
                linestyle="--",
                label="Higher Low Trendline",
                zorder=5
            )

    # Lower High trendline

    if len(highs) >= 2:

        first = highs[-2]
        second = highs[-1]

        if second[1] < first[1]:

            ax.plot(
                [x[first[0]], x[second[0]]],
                [first[1], second[1]],
                color="#D94B4B",
                linewidth=2,
                linestyle="--",
                label="Lower High Trendline",
                zorder=5
            )


# =========================================================
# 6. STRONG SUPPORT / RESISTANCE
# Minimum 3 nearby swing touches
# =========================================================

def draw_support_resistance(
    ax,
    data,
    x,
    highs,
    lows
):

    atr = calculate_atr(data)

    current_atr = float(atr.iloc[-1])

    if not np.isfinite(current_atr) or current_atr <= 0:
        return

    tolerance = current_atr * 0.25

    zone_width = current_atr * 0.12

    # Support clusters

    support_levels = [
        price for _, price in lows
    ]

    resistance_levels = [
        price for _, price in highs
    ]

    def draw_clusters(levels, color, label):

        clusters = []

        for price in levels:

            matched = False

            for cluster in clusters:

                if abs(
                    price - np.mean(cluster)
                ) <= tolerance:

                    cluster.append(price)
                    matched = True
                    break

            if not matched:
                clusters.append([price])

        label_used = False

        for cluster in clusters:

            if len(cluster) < 3:
                continue

            center = float(np.mean(cluster))

            ax.axhspan(
                center - zone_width,
                center + zone_width,
                color=color,
                alpha=0.16,
                zorder=1,
                label=(
                    label if not label_used else None
                )
            )

            ax.axhline(
                center,
                color=color,
                linewidth=1.1,
                linestyle=":",
                alpha=0.85,
                zorder=2
            )

            label_used = True

    draw_clusters(
        support_levels,
        "#008C68",
        "Strong Support"
    )

    draw_clusters(
        resistance_levels,
        "#D94B4B",
        "Strong Resistance"
    )


# =========================================================
# 7. CRT TBS - VISUAL ONLY
# Turtle Body Sweep heuristic
# Does NOT affect trading signals
# =========================================================

def draw_tbs(ax, data, x):

    if len(data) < 3:
        return

    start = max(1, len(data) - 60)

    buy_label_used = False
    sell_label_used = False

    for i in range(start, len(data)):

        previous = data.iloc[i - 1]
        current = data.iloc[i]

        previous_body_high = max(
            previous["open"],
            previous["close"]
        )

        previous_body_low = min(
            previous["open"],
            previous["close"]
        )

        # Bullish Turtle Body Sweep

        bullish_tbs = (
            current["low"] < previous_body_low
            and current["close"] > previous_body_low
        )

        if bullish_tbs:

            ax.scatter(
                x[i],
                current["low"],
                marker="^",
                s=65,
                color="#008C68",
                zorder=7,
                label=(
                    "TBS Bullish"
                    if not buy_label_used else None
                )
            )

            ax.text(
                x[i],
                current["low"],
                " TBS",
                color="#008C68",
                fontsize=7,
                fontweight="bold",
                va="top"
            )

            buy_label_used = True

        # Bearish Turtle Body Sweep

        bearish_tbs = (
            current["high"] > previous_body_high
            and current["close"] < previous_body_high
        )

        if bearish_tbs:

            ax.scatter(
                x[i],
                current["high"],
                marker="v",
                s=65,
                color="#D94B4B",
                zorder=7,
                label=(
                    "TBS Bearish"
                    if not sell_label_used else None
                )
            )

            ax.text(
                x[i],
                current["high"],
                " TBS",
                color="#D94B4B",
                fontsize=7,
                fontweight="bold",
                va="bottom"
            )

            sell_label_used = True


# =========================================================
# 8. ENTRY / SL / TP + RISK / REWARD
# =========================================================

def draw_trade_position(ax, x, candle_width, trade):

    entry = float(trade["entry"])
    sl = float(trade["sl"])
    tp = float(trade["tp"])

    direction = str(
        trade.get("direction", "")
    ).upper()

    is_buy = direction in ("BUY", "LONG")

    if is_buy:
        valid = sl < entry < tp
    else:
        valid = tp < entry < sl

    if not valid:
        print("CHART: Invalid trade levels")
        return

    risk = abs(entry - sl)
    reward = abs(tp - entry)

    if risk <= 0:
        return

    rr = reward / risk

    risk_pct = risk / entry * 100
    reward_pct = reward / entry * 100

    # Direction-specific colors

    if is_buy:
        risk_color = "#E58B8B"
        reward_color = "#65BD91"
    else:
        risk_color = "#E6A36F"
        reward_color = "#8CA8E8"

    box_x = x[-1] + candle_width * 2

    box_width = candle_width * 9

    label_x = box_x + box_width + candle_width

    # Reward zone

    ax.add_patch(
        Rectangle(
            (
                box_x,
                min(entry, tp)
            ),
            box_width,
            reward,
            facecolor=reward_color,
            edgecolor=reward_color,
            alpha=0.30,
            linewidth=1,
            zorder=3
        )
    )

    # Risk zone

    ax.add_patch(
        Rectangle(
            (
                box_x,
                min(entry, sl)
            ),
            box_width,
            risk,
            facecolor=risk_color,
            edgecolor=risk_color,
            alpha=0.30,
            linewidth=1,
            zorder=3
        )
    )

    # Entry line

    ax.plot(
        [x[0], box_x + box_width],
        [entry, entry],
        color="#2878D0",
        linewidth=1.5,
        zorder=6
    )

    # SL line

    ax.plot(
        [box_x, box_x + box_width],
        [sl, sl],
        color="#D94B4B",
        linestyle="--",
        linewidth=1.4,
        zorder=6
    )

    # TP line

    ax.plot(
        [box_x, box_x + box_width],
        [tp, tp],
        color="#008C68",
        linestyle="--",
        linewidth=1.4,
        zorder=6
    )

    # Price labels

    ax.text(
        label_x,
        entry,
        f"ENTRY  {entry:.5f}",
        color="#2878D0",
        fontsize=8,
        fontweight="bold",
        va="center"
    )

    ax.text(
        label_x,
        sl,
        f"SL  {sl:.5f}  (-{risk_pct:.2f}%)",
        color="#C43D3D",
        fontsize=8,
        fontweight="bold",
        va="center"
    )

    ax.text(
        label_x,
        tp,
        f"TP  {tp:.5f}  (+{reward_pct:.2f}%)",
        color="#007A55",
        fontsize=8,
        fontweight="bold",
        va="center"
    )

    summary = (
        f"{direction} POSITION\n"
        f"Entry: {entry:.5f}\n"
        f"Stop Risk: -{risk_pct:.2f}%\n"
        f"Target: +{reward_pct:.2f}%\n"
        f"Risk / Reward: 1:{rr:.2f}"
    )

    ax.text(
        0.015,
        0.975,
        summary,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#202A35",
        linespacing=1.5,
        bbox=dict(
            boxstyle="round,pad=0.55",
            facecolor="white",
            edgecolor="#AAB4C0",
            alpha=0.95
        ),
        zorder=10
    )


# =========================================================
# 9. MAIN CHART GENERATOR
# Compatible with generate_signal_chart(candles, trade)
# =========================================================

def generate_signal_chart(candles, trade):

    fig = None

    try:

        data = prepare_data(candles)

        if len(data) < 20:
            raise ValueError(
                "Not enough candles to draw chart"
            )

        data = data.tail(CHART_CANDLES).copy()

        ha = calculate_heiken_ashi(data)

        highs, lows = find_swings(data)

        x = mdates.date2num(
            data.index.to_pydatetime()
        )

        if len(x) < 2:
            raise ValueError(
                "Insufficient chart timestamps"
            )

        candle_width = (
            np.median(np.diff(x)) * 0.65
        )

        fig, ax = plt.subplots(
            figsize=(17, 9),
            dpi=140
        )

        # WHITE BACKGROUND

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        # -------------------------------------------------
        # HEIKEN ASHI CANDLES
        # -------------------------------------------------

        for i in range(len(ha)):

            op = float(ha["open"].iloc[i])
            cl = float(ha["close"].iloc[i])
            hi = float(ha["high"].iloc[i])
            lo = float(ha["low"].iloc[i])

            bullish = cl >= op

            color = (
                "#16A36A"
                if bullish
                else "#D94B4B"
            )

            ax.plot(
                [x[i], x[i]],
                [lo, hi],
                color=color,
                linewidth=0.9,
                zorder=4
            )

            body_bottom = min(op, cl)

            body_height = abs(cl - op)

            if body_height == 0:
                body_height = max(
                    abs(hi - lo) * 0.01,
                    0.000001
                )

            ax.add_patch(
                Rectangle(
                    (
                        x[i] - candle_width / 2,
                        body_bottom
                    ),
                    candle_width,
                    body_height,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.5,
                    zorder=5
                )
            )

        # -------------------------------------------------
        # TECHNICAL DRAWINGS
        # -------------------------------------------------

        draw_trendlines(
            ax,
            x,
            highs,
            lows
        )

        draw_support_resistance(
            ax,
            data,
            x,
            highs,
            lows
        )

        draw_tbs(
            ax,
            data,
            x
        )

        draw_trade_position(
            ax,
            x,
            candle_width,
            trade
        )

        # -------------------------------------------------
        # CHART INFORMATION
        # -------------------------------------------------

        symbol = trade.get(
            "symbol",
            trade.get("pair", "MARKET")
        )

        timeframe = trade.get(
            "timeframe",
            "TF"
        )

        direction = trade.get(
            "direction",
            ""
        )

        trade_id = trade.get(
            "trade_id",
            trade.get("signal_id", "")
        )

        ax.set_title(
            f"PK BOT V9 | {symbol} | "
            f"{timeframe} | {direction}\n"
            f"Trade ID: {trade_id}",
            color="#17212B",
            fontsize=13,
            fontweight="bold",
            pad=14
        )

        ax.set_ylabel(
            "Price",
            color="#263238",
            fontsize=10
        )

        ax.set_xlabel(
            "Bangladesh Time (UTC+6)",
            color="#263238",
            fontsize=9
        )

        # -------------------------------------------------
        # TIME AXIS
        # -------------------------------------------------

        ax.xaxis_date()

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter(
                "%d %b %H:%M",
                tz=data.index.tz
            )
        )

        ax.tick_params(
            axis="both",
            colors="#263238",
            labelsize=8
        )

        ax.grid(
            True,
            color="#DDE2E8",
            linestyle=":",
            linewidth=0.6,
            alpha=0.8
        )

        for spine in ax.spines.values():
            spine.set_color("#C7CED6")

        # -------------------------------------------------
        # AUTO FIT
        # -------------------------------------------------

        price_min = float(data["low"].min())
        price_max = float(data["high"].max())

        price_range = price_max - price_min

        if price_range <= 0:
            price_range = max(
                abs(price_max) * 0.01,
                0.01
            )

        ax.set_ylim(
            price_min - price_range * 0.12,
            price_max + price_range * 0.12
        )

        ax.set_xlim(
            x[0] - candle_width,
            x[-1] + candle_width * 17
        )

        ax.margins(x=0, y=0.04)

        # Legend

        handles, labels = (
            ax.get_legend_handles_labels()
        )

        if handles:

            ax.legend(
                loc="upper right",
                fontsize=7,
                frameon=True,
                facecolor="white",
                edgecolor="#C7CED6"
            )

        fig.autofmt_xdate(rotation=25)

        plt.tight_layout()

        # -------------------------------------------------
        # SAVE CHART
        # -------------------------------------------------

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

        safe_id = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            str(trade_id)
        )

        filename = (
            f"{safe_symbol}_{safe_tf}_"
            f"{safe_direction}_{safe_id}.png"
        )

        chart_path = os.path.join(
            CHART_DIR,
            filename
        )

        fig.savefig(
            chart_path,
            dpi=140,
            facecolor="white",
            bbox_inches="tight"
        )

        plt.close(fig)
        fig = None

        print(
            f"CHART CREATED: {chart_path}"
        )

        return chart_path

    except Exception as error:

        print(
            f"CHART GENERATION ERROR: {error}"
        )

        if fig is not None:
            plt.close(fig)

        return None


# Backward-compatible function name

def create_chart(frame, trade):
    return generate_signal_chart(frame, trade)
