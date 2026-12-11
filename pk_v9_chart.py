
"""
PK BOT V9 - Signal Chart Generator
"""

import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from datetime import datetime, timezone


def generate_signal_chart(candles, trade, output_dir="charts"):

    os.makedirs(output_dir, exist_ok=True)

    symbol = trade["symbol"]
    timeframe = trade["timeframe"]
    direction = trade["direction"]

    data = candles[-60:]

    if len(data) < 2:
        return None

    fig, ax = plt.subplots(figsize=(12, 7))

    for i, candle in enumerate(data):

        o = float(candle["open"])
        h = float(candle["high"])
        l = float(candle["low"])
        c = float(candle["close"])

        color = "green" if c >= o else "red"

        ax.plot([i, i], [l, h], color=color, linewidth=1)

        body_bottom = min(o, c)
        body_height = max(abs(c - o), 0.000001)

        rect = Rectangle(
            (i - 0.3, body_bottom),
            0.6,
            body_height,
            facecolor=color,
            edgecolor=color
        )

        ax.add_patch(rect)

    entry = float(trade["entry"])
    sl = float(trade["stop_loss"])
    tp = float(trade["take_profit"])

    ax.axhline(entry, color="blue", linestyle="--",
               label=f"Entry: {entry}")

    ax.axhline(sl, color="red", linestyle="--",
               label=f"SL: {sl}")

    ax.axhline(tp, color="green", linestyle="--",
               label=f"TP: {tp}")

    ax.set_title(
        f"PK BOT V9 | {symbol} | {timeframe} | {direction}"
    )

    ax.set_xlabel("Candles")
    ax.set_ylabel("Price")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()

    filename = (
        f"{symbol}_{timeframe}_{direction}_"
        f"{trade.get('signal_id', 'signal')}.png"
    )

    filepath = os.path.join(output_dir, filename)

    fig.savefig(filepath, dpi=130)
    plt.close(fig)

    return filepath
