
import os
import re
import hashlib
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle


# =========================================================
# PK BOT V9 CHART
# Visual only: never used for signal, entry, SL or TP logic.
# =========================================================

CHART_CANDLES = 75
EMA_LENGTH = 51
MIN_SR_TOUCHES = 3
SR_ATR_TOLERANCE = 0.25

CHART_DIR = "pk_v9_charts"


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _get_value(data, keys, default=None):
    for key in keys:
        if isinstance(data, dict) and data.get(key) is not None:
            return data[key]
    return default


def _prepare_ohlc(frame):
    if frame is None or not isinstance(frame, pd.DataFrame):
        return None

    df = frame.copy()
    df.columns = [str(c).lower() for c in df.columns]

    required = ["open", "high", "low", "close"]
    if not all(c in df.columns for c in required):
        return None

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    if len(df) < 10:
        return None

    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    return df.tail(CHART_CANDLES)


def _heiken_ashi(df):
    ha = pd.DataFrame(index=df.index)

    ha["close"] = (
        df["open"] + df["high"] + df["low"] + df["close"]
    ) / 4

    ha_open = np.zeros(len(df), dtype=float)

    ha_open[0] = (
        float(df["open"].iloc[0]) +
        float(df["close"].iloc[0])
    ) / 2

    for i in range(1, len(df)):
        ha_open[i] = (
            ha_open[i - 1] + ha["close"].iloc[i - 1]
        ) / 2

    ha["open"] = ha_open

    ha["high"] = pd.concat(
        [df["high"], ha["open"], ha["close"]], axis=1
    ).max(axis=1)

    ha["low"] = pd.concat(
        [df["low"], ha["open"], ha["close"]], axis=1
    ).min(axis=1)

    return ha


def _atr(df, period=14):
    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    result = tr.rolling(period, min_periods=1).mean()
    return float(result.iloc[-1])


def _find_pivots(series, left=2, right=2, high=True):
    values = series.to_numpy(dtype=float)
    pivots = []

    for i in range(left, len(values) - right):
        window = values[i-left:i+right+1]
        current = values[i]

        if high and current == np.max(window):
            pivots.append((i, current))

        elif not high and current == np.min(window):
            pivots.append((i, current))

    return pivots


def _strong_levels(df):
    atr = _atr(df)

    if not np.isfinite(atr) or atr <= 0:
        return [], []

    tolerance = atr * SR_ATR_TOLERANCE

    highs = _find_pivots(df["high"], high=True)
    lows = _find_pivots(df["low"], high=False)

    def cluster_levels(pivots):
        clusters = []

        for index, price in pivots:
            matched = None

            for cluster in clusters:
                if abs(cluster["price"] - price) <= tolerance:
                    matched = cluster
                    break

            if matched is None:
                clusters.append({
                    "price": float(price),
                    "touches": 1,
                    "indices": [index]
                })
            else:
                matched["price"] = (
                    matched["price"] * matched["touches"] + price
                ) / (matched["touches"] + 1)

                matched["touches"] += 1
                matched["indices"].append(index)

        return [
            c for c in clusters
            if c["touches"] >= MIN_SR_TOUCHES
        ]

    return cluster_levels(lows), cluster_levels(highs)


def _draw_trendlines(ax, df):
    lows = _find_pivots(df["low"], high=False)
    highs = _find_pivots(df["high"], high=True)

    # Support trendline: last two confirmed swing lows.
    if len(lows) >= 2:
        p1, p2 = lows[-2], lows[-1]

        if p2[0] > p1[0]:
            slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
            x = np.arange(p1[0], len(df))
            y = p1[1] + slope * (x - p1[0])

            ax.plot(
                x, y,
                color="#16865b",
                linewidth=1.35,
                linestyle="--",
                alpha=0.85,
                label="Support Trendline"
            )

    # Resistance trendline: last two confirmed swing highs.
    if len(highs) >= 2:
        p1, p2 = highs[-2], highs[-1]

        if p2[0] > p1[0]:
            slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
            x = np.arange(p1[0], len(df))
            y = p1[1] + slope * (x - p1[0])

            ax.plot(
                x, y,
                color="#d34b4b",
                linewidth=1.35,
                linestyle="--",
                alpha=0.85,
                label="Resistance Trendline"
            )


def _draw_support_resistance(ax, df):
    supports, resistances = _strong_levels(df)

    for level in supports:
        price = level["price"]

        ax.axhspan(
            price - _atr(df) * SR_ATR_TOLERANCE,
            price + _atr(df) * SR_ATR_TOLERANCE,
            color="#16a36a",
            alpha=0.10
        )

        ax.axhline(
            price,
            color="#16865b",
            linewidth=1.1,
            linestyle=":",
            alpha=0.9
        )

        ax.text(
            len(df) - 0.5,
            price,
            f" S ({level['touches']}) ",
            color="#16865b",
            fontsize=7,
            va="center",
            ha="right"
        )

    for level in resistances:
        price = level["price"]

        ax.axhspan(
            price - _atr(df) * SR_ATR_TOLERANCE,
            price + _atr(df) * SR_ATR_TOLERANCE,
            color="#dc5555",
            alpha=0.10
        )

        ax.axhline(
            price,
            color="#d34b4b",
            linewidth=1.1,
            linestyle=":",
            alpha=0.9
        )

        ax.text(
            len(df) - 0.5,
            price,
            f" R ({level['touches']}) ",
            color="#d34b4b",
            fontsize=7,
            va="center",
            ha="right"
        )


def _draw_trade_position(ax, trade, current_price):
    direction = str(
        _get_value(trade, ["direction", "side"], "")
    ).upper()

    entry = _get_value(
        trade, ["entry", "entry_price", "entry_reference"]
    )

    sl = _get_value(
        trade, ["sl", "stop_loss", "stop"]
    )

    tp1 = _get_value(
        trade, ["tp1", "take_profit", "tp"]
    )

    try:
        entry = float(entry)
        sl = float(sl)
        tp1 = float(tp1)
    except (TypeError, ValueError):
        return

    if not all(np.isfinite(v) for v in [entry, sl, tp1]):
        return

    x0 = max(0, len(ax.get_xlim()) if False else 0)
    x1 = 74

    # Entry line
    ax.axhline(
        entry,
        color="#2878c8",
        linewidth=1.5,
        linestyle="-",
        label="Entry"
    )

    # Stop loss
    ax.axhline(
        sl,
        color="#d94343",
        linewidth=1.5,
        linestyle="--",
        label="SL"
    )

    # TP1 only
    ax.axhline(
        tp1,
        color="#15965e",
        linewidth=1.5,
        linestyle="--",
        label="TP1"
    )

    # TradingView-style risk/reward areas
    if direction == "BUY":
        risk_low, risk_high = min(sl, entry), max(sl, entry)
        reward_low, reward_high = min(entry, tp1), max(entry, tp1)
    else:
        risk_low, risk_high = min(entry, sl), max(entry, sl)
        reward_low, reward_high = min(tp1, entry), max(tp1, entry)

    ax.axhspan(
        risk_low, risk_high,
        color="#e34d4d",
        alpha=0.10
    )

    ax.axhspan(
        reward_low, reward_high,
        color="#18a36b",
        alpha=0.10
    )

    ax.text(
        0.99, entry,
        f" ENTRY  {entry:.5f} ",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8,
        color="#2878c8",
        fontweight="bold"
    )

    ax.text(
        0.99, sl,
        f" SL  {sl:.5f} ",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=8,
        color="#d94343",
        fontweight="bold"
    )

    ax.text(
        0.99, tp1,
        f" TP1  {tp1:.5f} ",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8,
        color="#15965e",
        fontweight="bold"
    )


def generate_signal_chart(frame, trade):
    """
    Generates a visual-only chart for a PK BOT V9 signal.

    Compatible call:
        generate_signal_chart(frame, trade)

    Returns:
        Image file path, or None if chart generation fails.
    """

    try:
        df = _prepare_ohlc(frame)

        if df is None:
            return None

        ha = _heiken_ashi(df)

        symbol = str(
            _get_value(trade, ["symbol", "pair"], "UNKNOWN")
        )

        timeframe = str(
            _get_value(trade, ["timeframe", "tf"], "")
        ).upper()

        direction = str(
            _get_value(trade, ["direction", "side"], "")
        ).upper()

        os.makedirs(CHART_DIR, exist_ok=True)

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        unique = hashlib.md5(
            f"{symbol}_{timeframe}_{timestamp}".encode()
        ).hexdigest()[:8]

        filename = (
            f"{_safe_name(symbol)}_"
            f"{_safe_name(timeframe)}_"
            f"{unique}.png"
        )

        filepath = os.path.join(CHART_DIR, filename)

        fig, ax = plt.subplots(
            figsize=(15, 8),
            dpi=150
        )

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        x = np.arange(len(ha))

        # Heiken Ashi candles
        for i in range(len(ha)):
            o = float(ha["open"].iloc[i])
            h = float(ha["high"].iloc[i])
            l = float(ha["low"].iloc[i])
            c = float(ha["close"].iloc[i])

            bullish = c >= o

            candle_color = "#159b68" if bullish else "#df5555"

            ax.plot(
                [i, i], [l, h],
                color=candle_color,
                linewidth=1.0,
                zorder=2
            )

            body_bottom = min(o, c)
            body_height = abs(c - o)

            if body_height == 0:
                body_height = max(abs(h - l) * 0.002, 1e-8)

            rect = Rectangle(
                (i - 0.30, body_bottom),
                0.60,
                body_height,
                facecolor=candle_color,
                edgecolor=candle_color,
                linewidth=0.7,
                zorder=3
            )

            ax.add_patch(rect)

        # EMA 51 uses original closing prices.
        ema = df["close"].ewm(
            span=EMA_LENGTH,
            adjust=False
        ).mean()

        ax.plot(
            x,
            ema.to_numpy(),
            color="#e6a323",
            linewidth=1.6,
            label="EMA 51",
            zorder=4
        )

        # Visual-only trendlines and strong S/R.
        _draw_trendlines(ax, df)
        _draw_support_resistance(ax, df)

        current_price = float(df["close"].iloc[-1])

        # Trade position visualization.
        _draw_trade_position(ax, trade, current_price)

        ax.set_title(
            f"{symbol} | {timeframe} | {direction}",
            fontsize=15,
            fontweight="bold",
            color="#222222",
            pad=16
        )

        ax.set_ylabel("Price", fontsize=10)
        ax.set_xlim(-1, len(df) + 1)

        # Time labels
        if isinstance(df.index, pd.DatetimeIndex):
            positions = np.linspace(
                0, len(df) - 1, min(8, len(df))
            ).astype(int)

            labels = [
                df.index[i].strftime("%d %b\n%H:%M")
                for i in positions
            ]

            ax.set_xticks(positions)
            ax.set_xticklabels(
                labels,
                fontsize=7
            )

        ax.grid(
            True,
            color="#e9e9e9",
            linewidth=0.6,
            alpha=0.8
        )

        ax.tick_params(
            axis="both",
            colors="#555555",
            labelsize=8
        )

        for spine in ax.spines.values():
            spine.set_color("#dddddd")

        ax.legend(
            loc="upper left",
            fontsize=8,
            framealpha=0.9,
            facecolor="white"
        )

        plt.tight_layout()

        fig.savefig(
            filepath,
            dpi=150,
            facecolor="white",
            bbox_inches="tight"
        )

        plt.close(fig)

        return filepath

    except Exception:
        traceback.print_exc()

        try:
            plt.close("all")
        except Exception:
            pass

        return None
