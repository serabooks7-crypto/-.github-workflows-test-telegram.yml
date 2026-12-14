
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

SWING_LEFT = 3
SWING_RIGHT = 3


def _prepare_frame(frame):
    data = frame.copy()

    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(
            data.index,
            errors="coerce"
        )

    data = data.loc[~data.index.isna()].copy()

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert("Asia/Dhaka")

    data.columns = [
        str(c).lower() for c in data.columns
    ]

    for col in ["open", "high", "low", "close"]:
        if col not in data.columns:
            raise ValueError(f"Missing OHLC column: {col}")

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=["open", "high", "low", "close"]
    )

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    return data.sort_index()


def _heiken_ashi(data):
    ha = pd.DataFrame(index=data.index)

    ha["close"] = (
        data["open"] +
        data["high"] +
        data["low"] +
        data["close"]
    ) / 4

    ha_open = np.zeros(len(data))

    if len(data) == 0:
        return ha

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


def _find_pivots(data):
    highs = []
    lows = []

    count = len(data)

    for i in range(
        SWING_LEFT,
        count - SWING_RIGHT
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
            highs.append((i, current_high))

        if (
            current_low < left_low.min()
            and current_low < right_low.min()
        ):
            lows.append((i, current_low))

    return highs, lows


def _draw_trendline(ax, x, data):

    swing_highs, swing_lows = _find_pivots(data)

    # Uptrend: Higher Lows
    if len(swing_lows) >= 2:

        first = swing_lows[-2]
        second = swing_lows[-1]

        if second[1] > first[1]:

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
                color="#00D68F",
                linewidth=1.8,
                linestyle="--",
                label="Uptrend",
                zorder=5
            )

    # Downtrend: Lower Highs
    if len(swing_highs) >= 2:

        first = swing_highs[-2]
        second = swing_highs[-1]

        if second[1] < first[1]:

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
                color="#FF5964",
                linewidth=1.8,
                linestyle="--",
                label="Downtrend",
                zorder=5
            )


def _draw_pnl_position(ax, x, candle_width, trade):

    try:
        entry = float(trade["entry"])
        sl = float(trade["sl"])
        tp = float(trade["tp"])

        direction = str(
            trade.get("direction", "")
        ).upper()

        is_buy = direction in ["BUY", "LONG"]

        if direction not in [
            "BUY", "LONG", "SELL", "SHORT"
        ]:
            return

        if entry <= 0:
            return

        if is_buy:
            valid = sl < entry < tp
        else:
            valid = tp < entry < sl

        if not valid:
            print("PNL DRAWING SKIPPED: Invalid trade levels")
            return

        risk = abs(entry - sl)
        reward = abs(tp - entry)

        if risk <= 0:
            return

        reward_percent = (reward / entry) * 100
        risk_percent = (risk / entry) * 100
        rr = reward / risk

        # Position box on the right side of chart
        box_x = x[-1] + candle_width * 2
        box_width = candle_width * 10

        profit_bottom = min(entry, tp)
        profit_height = abs(tp - entry)

        risk_bottom = min(entry, sl)
        risk_height = abs(sl - entry)

        # Green Profit Zone
        ax.add_patch(
            Rectangle(
                (box_x, profit_bottom),
                box_width,
                profit_height,
                facecolor="#00C781",
                edgecolor="#00C781",
                alpha=0.20,
                linewidth=1.0,
                zorder=2
            )
        )

        # Red Risk Zone
        ax.add_patch(
            Rectangle(
                (box_x, risk_bottom),
                box_width,
                risk_height,
                facecolor="#FF4D5A",
                edgecolor="#FF4D5A",
                alpha=0.20,
                linewidth=1.0,
                zorder=2
            )
        )

        # Entry Level
        ax.plot(
            [box_x - candle_width, box_x + box_width],
            [entry, entry],
            color="#42B8FF",
            linewidth=1.4,
            linestyle="-",
            zorder=6
        )

        # Target Level
        ax.plot(
            [box_x, box_x + box_width],
            [tp, tp],
            color="#00D68F",
            linewidth=1.0,
            linestyle="--",
            zorder=6
        )

        # Stop Level
        ax.plot(
            [box_x, box_x + box_width],
            [sl, sl],
            color="#FF5964",
            linewidth=1.0,
            linestyle="--",
            zorder=6
        )

        # P&L Labels
        label_x = box_x + box_width + candle_width

        ax.text(
            label_x,
            tp,
            f"TP  +{reward_percent:.2f}%",
            color="#00D68F",
            fontsize=8,
            fontweight="bold",
            va="center"
        )

        ax.text(
            label_x,
            entry,
            f"ENTRY  {entry:.5f}",
            color="#42B8FF",
            fontsize=8,
            fontweight="bold",
            va="center"
        )

        ax.text(
            label_x,
            sl,
            f"SL  -{risk_percent:.2f}%",
            color="#FF5964",
            fontsize=8,
            fontweight="bold",
            va="center"
        )

        # Position summary
        summary = (
            f"TARGET P&L: +{reward_percent:.2f}%\n"
            f"STOP RISK: -{risk_percent:.2f}%\n"
            f"RISK / REWARD: 1:{rr:.2f}"
        )

        ax.text(
            0.985,
            0.97,
            summary,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="white",
            linespacing=1.7,
            bbox=dict(
                boxstyle="round,pad=0.6",
                facecolor="#182235",
                edgecolor="#35445D",
                alpha=0.95
            ),
            zorder=10
        )

    except Exception as error:
        print(f"PNL DRAWING ERROR: {error}")


def create_chart(frame, trade):

    try:
        data = _prepare_frame(frame)

        if len(data) < 20:
            raise ValueError(
                "Not enough candles for chart"
            )

        data = data.tail(CHART_CANDLES).copy()

        ha = _heiken_ashi(data)

        x = mdates.date2num(
            data.index.to_pydatetime()
        )

        fig, ax = plt.subplots(
            figsize=(16, 8),
            dpi=120
        )

        fig.patch.set_facecolor("#0B1220")
        ax.set_facecolor("#0B1220")

        candle_width = (
            np.median(np.diff(x)) * 0.65
            if len(x) > 1
            else 0.01
        )

        # Heiken Ashi Candles
        for i in range(len(ha)):

            open_price = ha["open"].iloc[i]
            close_price = ha["close"].iloc[i]
            high_price = ha["high"].iloc[i]
            low_price = ha["low"].iloc[i]

            bullish = close_price >= open_price

            candle_color = (
                "#00C781" if bullish else "#FF4D5A"
            )

            ax.plot(
                [x[i], x[i]],
                [low_price, high_price],
                color=candle_color,
                linewidth=1.0,
                zorder=3
            )

            body_bottom = min(
                open_price,
                close_price
            )

            body_height = abs(
                close_price - open_price
            )

            if body_height == 0:
                body_height = 0.000001

            candle = Rectangle(
                (
                    x[i] - candle_width / 2,
                    body_bottom
                ),
                candle_width,
                body_height,
                facecolor=candle_color,
                edgecolor=candle_color,
                linewidth=0.5,
                zorder=4
            )

            ax.add_patch(candle)

        # Trendline only
        _draw_trendline(ax, x, data)

        # TradingView-style P&L Position
        _draw_pnl_position(
            ax,
            x,
            candle_width,
            trade
        )

        symbol = trade.get("symbol", "MARKET")
        timeframe = trade.get("timeframe", "")
        direction = trade.get("direction", "")

        ax.set_title(
            f"PK BOT V9 | {symbol} | {timeframe} | {direction}",
            color="white",
            fontsize=14,
            fontweight="bold",
            pad=12
        )

        ax.set_ylabel(
            "Price",
            color="white"
        )

        ax.set_xlabel(
            "Bangladesh Standard Time (UTC+6)",
            color="white"
        )

        ax.xaxis_date()

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter(
                "%d Dec %H:%M",
                tz=data.index.tz
            )
        )

        ax.tick_params(
            axis="both",
            colors="#D0D7E2",
            labelsize=8
        )

        ax.grid(
            True,
            color="#263247",
            linestyle=":",
            linewidth=0.5,
            alpha=0.45
        )

        for spine in ax.spines.values():
            spine.set_color("#263247")

        handles, labels = ax.get_legend_handles_labels()

        if handles:
            ax.legend(
                loc="upper left",
                facecolor="#182235",
                edgecolor="#35445D",
                labelcolor="white",
                fontsize=8
            )

        # Space for P&L box and labels
        ax.set_xlim(
            x[0] - candle_width,
            x[-1] + candle_width * 18
        )

        fig.autofmt_xdate(rotation=30)

        plt.tight_layout()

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

        filename = (
            f"{safe_symbol}_{safe_tf}_"
            f"{safe_direction}_chart.png"
        )

        chart_path = os.path.join(
            CHART_DIR,
            filename
        )

        fig.savefig(
            chart_path,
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
