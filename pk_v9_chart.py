
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.patches import Rectangle


CHART_DIR = "pk_v9_charts"
CHART_CANDLES = 160

SWING_LEFT = 3
SWING_RIGHT = 3


# =========================================
# PREPARE DATA
# =========================================

def _prepare_frame(frame):

    data = frame.copy()

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, utc=True)

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert("Asia/Dhaka")

    data.columns = [
        str(col).lower() for col in data.columns
    ]

    required = ["open", "high", "low", "close"]

    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(subset=required)
    data = data[~data.index.duplicated(keep="last")]
    data = data.sort_index()

    return data


# =========================================
# ATR
# =========================================

def _atr(data, period=14):

    high = data["high"]
    low = data["low"]
    close = data["close"]

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    return tr.rolling(
        period,
        min_periods=1
    ).mean()


# =========================================
# CONFIRMED SWING POINTS
# =========================================

def _pivots(data):

    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)

    swing_highs = []
    swing_lows = []

    left = SWING_LEFT
    right = SWING_RIGHT

    for i in range(left, len(data) - right):

        high_window = highs[i-left:i+right+1]
        low_window = lows[i-left:i+right+1]

        if highs[i] == np.max(high_window):
            if np.sum(high_window == highs[i]) == 1:
                swing_highs.append((i, highs[i]))

        if lows[i] == np.min(low_window):
            if np.sum(low_window == lows[i]) == 1:
                swing_lows.append((i, lows[i]))

    return swing_highs, swing_lows


# =========================================
# ORDER BLOCKS
# =========================================

def _draw_order_blocks(ax, data, x):

    count = len(data)

    if count < 3:
        return

    candle_width = (x[1] - x[0]) * 0.68
    start = max(1, count - 90)

    for i in range(start, count - 1):

        candle = data.iloc[i]
        next_candle = data.iloc[i + 1]

        o = float(candle["open"])
        c = float(candle["close"])
        h = float(candle["high"])
        l = float(candle["low"])

        no = float(next_candle["open"])
        nc = float(next_candle["close"])

        body = abs(c - o)
        candle_range = h - l

        if candle_range <= 0:
            continue

        next_body = abs(nc - no)
        displacement = next_body >= body * 1.2

        bullish_ob = (
            c < o
            and nc > no
            and nc > h
            and displacement
        )

        bearish_ob = (
            c > o
            and nc < no
            and nc < l
            and displacement
        )

        if bullish_ob:

            bottom = l
            top = max(o, c)

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, bottom),
                candle_width,
                max(top - bottom, candle_range * 0.03),
                facecolor="#16a34a",
                edgecolor="#22c55e",
                alpha=0.20
            ))

            ax.text(
                x[i], top,
                "Bullish OB",
                color="#22c55e",
                fontsize=7,
                ha="center",
                va="bottom"
            )

            shadow_top = l + candle_range * 0.25

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, bottom),
                candle_width,
                max(shadow_top - bottom, candle_range * 0.03),
                facecolor="#86efac",
                edgecolor="#86efac",
                alpha=0.35
            ))

            ax.text(
                x[i], bottom,
                "Shadow OB",
                color="#86efac",
                fontsize=6,
                ha="center",
                va="top"
            )

        elif bearish_ob:

            bottom = min(o, c)
            top = h

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, bottom),
                candle_width,
                max(top - bottom, candle_range * 0.03),
                facecolor="#dc2626",
                edgecolor="#ef4444",
                alpha=0.20
            ))

            ax.text(
                x[i], bottom,
                "Bearish OB",
                color="#ef4444",
                fontsize=7,
                ha="center",
                va="top"
            )

            shadow_bottom = h - candle_range * 0.25

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, shadow_bottom),
                candle_width,
                max(top - shadow_bottom, candle_range * 0.03),
                facecolor="#fca5a5",
                edgecolor="#fca5a5",
                alpha=0.35
            ))

            ax.text(
                x[i], top,
                "Shadow OB",
                color="#fca5a5",
                fontsize=6,
                ha="center",
                va="bottom"
            )


# =========================================
# EQH / EQL
# =========================================

def _draw_eqh_eql(ax, data, x, swing_highs, swing_lows):

    atr = float(_atr(data).iloc[-1])

    tolerance = max(atr * 0.10, 0.000001)

    # Equal highs
    used = set()

    for i, (index, price) in enumerate(swing_highs):

        if index < len(data) - 100:
            continue

        for j, (index2, price2) in enumerate(swing_highs):

            if j <= i or index2 < len(data) - 100:
                continue

            if abs(price - price2) <= tolerance:

                level = (price + price2) / 2

                if (i, j) not in used:

                    ax.hlines(
                        level,
                        x[index],
                        x[-1],
                        color="#f97316",
                        linestyle="--",
                        linewidth=1
                    )

                    ax.text(
                        x[-1],
                        level,
                        " EQH",
                        color="#f97316",
                        fontsize=7
                    )

                    used.add((i, j))

    # Equal lows
    used = set()

    for i, (index, price) in enumerate(swing_lows):

        if index < len(data) - 100:
            continue

        for j, (index2, price2) in enumerate(swing_lows):

            if j <= i or index2 < len(data) - 100:
                continue

            if abs(price - price2) <= tolerance:

                level = (price + price2) / 2

                if (i, j) not in used:

                    ax.hlines(
                        level,
                        x[index],
                        x[-1],
                        color="#a78bfa",
                        linestyle="--",
                        linewidth=1
                    )

                    ax.text(
                        x[-1],
                        level,
                        " EQL",
                        color="#a78bfa",
                        fontsize=7
                    )

                    used.add((i, j))


# =========================================
# LIQUIDITY SWEEP
# =========================================

def _draw_liquidity_sweeps(
    ax, data, x, swing_highs, swing_lows
):

    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    closes = data["close"].to_numpy(dtype=float)

    start = max(1, len(data) - 60)

    for i in range(start, len(data)):

        previous_high_levels = [
            price for pivot_index, price in swing_highs
            if pivot_index < i
            and price < highs[i]
            and price > closes[i]
        ]

        previous_low_levels = [
            price for pivot_index, price in swing_lows
            if pivot_index < i
            and price > lows[i]
            and price < closes[i]
        ]

        if previous_high_levels:

            level = max(previous_high_levels)

            if highs[i] > level and closes[i] < level:

                ax.annotate(
                    "BSL Sweep",
                    xy=(x[i], highs[i]),
                    xytext=(
                        x[i],
                        highs[i] + (highs[i] - lows[i]) * 0.5
                    ),
                    color="#f97316",
                    fontsize=7,
                    ha="center",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#f97316",
                        "lw": 1
                    }
                )

        if previous_low_levels:

            level = min(previous_low_levels)

            if lows[i] < level and closes[i] > level:

                ax.annotate(
                    "SSL Sweep",
                    xy=(x[i], lows[i]),
                    xytext=(
                        x[i],
                        lows[i] - (highs[i] - lows[i]) * 0.5
                    ),
                    color="#a78bfa",
                    fontsize=7,
                    ha="center",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "#a78bfa",
                        "lw": 1
                    }
                )


# =========================================
# TRENDLINES
# =========================================

def _draw_trendlines(ax, data, x, swing_highs, swing_lows):

    if len(swing_lows) >= 2:

        a, b = swing_lows[-2], swing_lows[-1]

        if b[1] > a[1] and b[0] > a[0]:

            y_values = np.interp(
                [0, len(data) - 1],
                [a[0], b[0]],
                [a[1], b[1]]
            )

            slope = (
                (b[1] - a[1]) / (b[0] - a[0])
            )

            end_price = b[1] + slope * (
                len(data) - 1 - b[0]
            )

            ax.plot(
                [x[a[0]], x[-1]],
                [a[1], end_price],
                color="#22c55e",
                linewidth=1.3,
                linestyle="-.",
                label="Uptrend"
            )

    if len(swing_highs) >= 2:

        a, b = swing_highs[-2], swing_highs[-1]

        if b[1] < a[1] and b[0] > a[0]:

            slope = (
                (b[1] - a[1]) / (b[0] - a[0])
            )

            end_price = b[1] + slope * (
                len(data) - 1 - b[0]
            )

            ax.plot(
                [x[a[0]], x[-1]],
                [a[1], end_price],
                color="#ef4444",
                linewidth=1.3,
                linestyle="-.",
                label="Downtrend"
            )


# =========================================
# CREATE FINAL CHART
# =========================================

def create_chart(frame, trade):

    try:

        data = _prepare_frame(frame)

        if len(data) < 20:
            print("CHART ERROR: Not enough candles")
            return None

        data = data.tail(CHART_CANDLES).copy()

        x = mdates.date2num(
            data.index.to_pydatetime()
        )

        fig, ax = plt.subplots(figsize=(16, 9))

        fig.patch.set_facecolor("#0b1220")
        ax.set_facecolor("#0b1220")

        candle_width = (
            (x[1] - x[0]) * 0.68
        )

        # Candlesticks
        for i in range(len(data)):

            candle = data.iloc[i]

            o = float(candle["open"])
            h = float(candle["high"])
            l = float(candle["low"])
            c = float(candle["close"])

            color = (
                "#22c55e"
                if c >= o
                else "#ef4444"
            )

            ax.vlines(
                x[i], l, h,
                color=color,
                linewidth=1
            )

            ax.add_patch(Rectangle(
                (x[i] - candle_width / 2, min(o, c)),
                candle_width,
                max(abs(c - o), 0.000001),
                facecolor=color,
                edgecolor=color
            ))

        # Market structure drawings
        swing_highs, swing_lows = _pivots(data)

        _draw_order_blocks(ax, data, x)

        _draw_eqh_eql(
            ax, data, x,
            swing_highs, swing_lows
        )

        _draw_liquidity_sweeps(
            ax, data, x,
            swing_highs, swing_lows
        )

        _draw_trendlines(
            ax, data, x,
            swing_highs, swing_lows
        )

        # Entry / SL / TP
        entry = float(trade["entry"])
        sl = float(trade["sl"])
        tp = float(trade["tp"])

        ax.axhline(
            entry,
            color="#38bdf8",
            linewidth=1.5,
            label=f"ENTRY: {entry:.5f}"
        )

        ax.axhline(
            sl,
            color="#ef4444",
            linestyle="--",
            linewidth=1.5,
            label=f"SL: {sl:.5f}"
        )

        ax.axhline(
            tp,
            color="#22c55e",
            linestyle="--",
            linewidth=1.5,
            label=f"TP: {tp:.5f}"
        )

        symbol = trade.get("symbol", "MARKET")
        timeframe = trade.get("timeframe", "")
        direction = trade.get("direction", "SIGNAL")

        ax.set_title(
            f"PK BOT V9 | {symbol} | {timeframe} | {direction}",
            color="white",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel(
            "Bangladesh Standard Time (UTC+6)",
            color="white"
        )

        ax.set_ylabel("Price", color="white")

        ax.xaxis_date()

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter(
                "%d %b %H:%M",
                tz=data.index.tz
            )
        )

        ax.tick_params(
            axis="both",
            colors="#cbd5e1",
            labelsize=8
        )

        ax.grid(
            True,
            color="#334155",
            alpha=0.35,
            linestyle=":"
        )

        ax.legend(
            loc="upper left",
            facecolor="#1e293b",
            edgecolor="#475569",
            labelcolor="white",
            fontsize=8
        )

        fig.autofmt_xdate()
        plt.tight_layout()

        os.makedirs(
            CHART_DIR,
            exist_ok=True
        )

        filename = (
            f"{symbol}_{timeframe}_{direction}_chart.png"
            .replace("/", "_")
            .replace(" ", "_")
        )

        chart_path = os.path.join(
            CHART_DIR,
            filename
        )

        plt.savefig(
            chart_path,
            dpi=130,
            facecolor=fig.get_facecolor(),
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"CHART CREATED: {chart_path}")

        return chart_path

    except Exception as error:

        print(
            f"CHART GENERATION ERROR: {error}"
        )

        return None
