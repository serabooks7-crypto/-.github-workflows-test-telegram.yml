
# ============================================================
# PK BOT V9.1 - COMPLETE CORE ENGINE
# RVI(8,4) | 20 MARKETS | 6 TIMEFRAMES | RR 1:3
# Original OHLC Trading | Heiken Ashi Visuals
# ============================================================

import os
import json
import time
import hashlib
import traceback
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------- CONFIG ----------------

BOT_NAME = "PK BOT V9"
STATE_FILE = "pk_v9_state.json"
TZ = ZoneInfo("Asia/Dhaka")
UTC = timezone.utc

RVI_LENGTH = 8
SIGNAL_LENGTH = 4

BUY_LOW, BUY_HIGH = -0.750, -0.350
SELL_LOW, SELL_HIGH = 0.350, 0.750

RR = 3.0
SWING_LEFT = 3
SWING_RIGHT = 3

SCAN_SECONDS = 300

MARKETS = {
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "USTEC": "NQ=F",
    "DXY": "DX-Y.NYB",
    "USOIL": "CL=F",
    "US10": "^TNX",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "EURUSD": "EURUSD=X",
    "SP500": "^GSPC",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "USDCAD": "USDCAD=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "AUDJPY": "AUDJPY=X",
}

TIMEFRAMES = [
    "4h", "2h", "1h", "30m", "15m", "1d"
]

TF_MINUTES = {
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "1d": 1440,
}

FOREX = {
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF",
    "USDCAD", "AUDUSD", "NZDUSD", "EURGBP",
    "EURJPY", "GBPJPY", "AUDJPY"
}

TRADITIONAL = {
    "XAUUSD", "XAGUSD", "USTEC", "DXY",
    "USOIL", "US10", "SP500"
}

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# ---------------- TIME ----------------

def now_utc():
    return datetime.now(UTC)

def now_bd():
    return datetime.now(TZ)

def bd_time(value):
    if not value:
        return "N/A"
    try:
        dt = pd.Timestamp(value)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.tz_convert(TZ).strftime("%d-%m-%Y %I:%M:%S %p")
    except Exception:
        return str(value)

def parse_time(value):
    dt = pd.Timestamp(value)
    if dt.tzinfo is None:
        dt = dt.tz_localize("UTC")
    return dt.to_pydatetime().astimezone(UTC)

def runtime_text(start, end):
    seconds = max(
        0,
        int((parse_time(end) - parse_time(start)).total_seconds())
    )
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, _ = divmod(seconds, 60)

    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    return " ".join(parts) if parts else "<1m"

# ---------------- PERSISTENT STATE ----------------

def default_state():
    return {
        "version": "9.1",
        "trades": [],
        "seen": [],
        "outbox": [],
        "daily_stats": {},
        "last_report_date": "",
        "scan_runs": 0,
        "total_market_scans": 0,
        "data_failures": 0,
        "telegram_failures": 0
    }

def load_state():
    if not os.path.exists(STATE_FILE):
        return default_state()

    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
        base = default_state()
        base.update(state)
        return base
    except Exception as e:
        print("STATE LOAD ERROR:", e)
        raise RuntimeError(
            "State file could not be read. "
            "Stopping to protect existing trades."
        )

def save_state(state):
    temp = STATE_FILE + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(temp, STATE_FILE)

def today_key():
    return now_bd().strftime("%Y-%m-%d")

def stats():
    return STATE.setdefault(
        "daily_stats",
        {}
    ).setdefault(today_key(), {
        "scans": 0,
        "market_scans": 0,
        "buy": 0,
        "sell": 0,
        "win": 0,
        "loss": 0,
        "ambiguous": 0,
        "data_failures": 0,
        "telegram_failures": 0
    })

STATE = None

# ---------------- MARKET SCHEDULE ----------------

def market_allowed(symbol):
    now = now_utc()
    weekday = now.weekday()

    if symbol in {"BTCUSD", "ETHUSD"}:
        return True

    if symbol in FOREX:
        # Approximate FX weekly session:
        # Sunday 22:00 UTC to Friday 22:00 UTC.
        hour = now.hour + now.minute / 60
        if weekday == 5:
            return False
        if weekday == 6 and hour < 22:
            return False
        if weekday == 4 and hour >= 22:
            return False
        return True

    if symbol in TRADITIONAL:
        return weekday < 5

    return False

# ---------------- DATA ENGINE ----------------

def download_data(ticker):
    try:
        df = yf.download(
            ticker,
            period="60d",
            interval="15m",
            progress=False,
            auto_adjust=False,
            threads=False,
            timeout=25
        )

        if df is None or df.empty:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.columns = [str(c).lower() for c in df.columns]

        required = ["open", "high", "low", "close"]
        if not all(c in df.columns for c in required):
            return None

        df = df[required].copy()
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()
        df = df.apply(pd.to_numeric, errors="coerce")
        df = df.dropna()

        valid = (
            (df["high"] >= df["low"]) &
            (df["high"] >= df["open"]) &
            (df["high"] >= df["close"]) &
            (df["low"] <= df["open"]) &
            (df["low"] <= df["close"])
        )
        df = df[valid]

        # Exclude unfinished 15m candles.
        cutoff = pd.Timestamp.now(tz="UTC")
        df = df[
            df.index + pd.Timedelta(minutes=15) <= cutoff
        ]

        return df if len(df) >= 100 else None

    except Exception as e:
        print("DATA ERROR:", ticker, str(e))
        return None

def build_timeframes(base):
    result = {}

    if base is None or base.empty:
        return result

    result["15m"] = base.copy()

    rules = {
        "30m": ("30min", 2),
        "1h": ("1h", 4),
        "2h": ("2h", 8),
        "4h": ("4h", 16),
        "1d": ("1D", 1)
    }

    for tf, (rule, minimum_bars) in rules.items():
        grouped = base.resample(
            rule,
            label="left",
            closed="left",
            origin="start_day"
        )

        frame = grouped.agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        })

        counts = grouped["close"].count()
        frame = frame[counts >= minimum_bars].dropna()

        duration = pd.Timedelta(
            minutes=TF_MINUTES[tf]
        )

        now = pd.Timestamp.now(tz="UTC")
        frame = frame[
            frame.index + duration <= now
        ]

        result[tf] = frame

    return result

def data_is_fresh(frame, tf, symbol):
    if frame is None or frame.empty:
        return False

    duration = pd.Timedelta(
        minutes=TF_MINUTES[tf]
    )

    last_close = frame.index[-1] + duration
    age = pd.Timestamp.now(tz="UTC") - last_close

    if symbol in {"BTCUSD", "ETHUSD"}:
        maximum_age = timedelta(hours=1)
    elif tf == "1d":
        maximum_age = timedelta(hours=48)
    else:
        maximum_age = max(
            timedelta(hours=3),
            duration.to_pytimedelta() * 2
        )

    return timedelta(0) <= age.to_pytimedelta() <= maximum_age

def to_candles(frame):
    output = []
    for ts, row in frame.iterrows():
        output.append({
            "time": ts.isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"])
        })
    return output

# ---------------- RVI ENGINE ----------------

def swma(values):
    result = [None] * len(values)

    for i in range(3, len(values)):
        w = values[i-3:i+1]
        if any(v is None or not np.isfinite(v) for v in w):
            continue

        result[i] = (
            w[0] + 2*w[1] + 2*w[2] + w[3]
        ) / 6.0

    return result

def calculate_rvi(candles):
    numerator = [
        c["close"] - c["open"] for c in candles
    ]
    denominator = [
        c["high"] - c["low"] for c in candles
    ]

    smooth_num = swma(numerator)
    smooth_den = swma(denominator)

    main = [None] * len(candles)

    for i in range(len(candles)):
        start = i - RVI_LENGTH + 1
        if start < 0:
            continue

        n = smooth_num[start:i+1]
        d = smooth_den[start:i+1]

        if any(x is None for x in n + d):
            continue

        total = sum(d)
        if total <= 0:
            continue

        main[i] = sum(n) / total

    signal = swma(main)
    return main, signal

def detect_signal(candles, symbol, tf):
    if len(candles) < 40:
        return None

    main, signal = calculate_rvi(candles)

    if any(x is None for x in (
        main[-2], main[-1],
        signal[-2], signal[-1]
    )):
        return None

    pm, cm = main[-2], main[-1]
    ps, cs = signal[-2], signal[-1]

    direction = None

    if pm <= ps and cm > cs:
        if BUY_LOW <= cs <= BUY_HIGH:
            direction = "BUY"

    elif pm >= ps and cm < cs:
        if SELL_LOW <= cs <= SELL_HIGH:
            direction = "SELL"

    if direction is None:
        return None

    candle = candles[-1]

    return {
        "symbol": symbol,
        "timeframe": tf,
        "direction": direction,
        "entry_reference": candle["close"],
        "rvi_main": cm,
        "rvi_signal": cs,
        "signal_time": candle["time"]
    }

# ---------------- SWING / SL / TP ----------------

def confirmed_swings(candles):
    lows, highs = [], []

    for i in range(
        SWING_LEFT,
        len(candles) - SWING_RIGHT
    ):
        low = candles[i]["low"]
        high = candles[i]["high"]

        left = candles[i-SWING_LEFT:i]
        right = candles[i+1:i+SWING_RIGHT+1]

        if (
            low < min(x["low"] for x in left) and
            low < min(x["low"] for x in right)
        ):
            lows.append((i, low))

        if (
            high > max(x["high"] for x in left) and
            high > max(x["high"] for x in right)
        ):
            highs.append((i, high))

    return lows, highs

def calculate_levels(signal, candles):
    lows, highs = confirmed_swings(candles)

    entry = float(signal["entry_reference"])
    direction = signal["direction"]

    if direction == "BUY":
        valid = [p for _, p in lows if p < entry]
        if not valid:
            return None
        sl = valid[-1]
        risk = entry - sl
        tp = entry + RR * risk

    else:
        valid = [p for _, p in highs if p > entry]
        if not valid:
            return None
        sl = valid[-1]
        risk = sl - entry
        tp = entry - RR * risk

    if risk <= 0 or tp <= 0:
        return None

    return {
        **signal,
        "entry": entry,
        "stop_loss": sl,
        "take_profit": tp,
        "risk_distance": risk,
        "risk_reward": RR
    }

# ---------------- HEIKEN ASHI ----------------

def heiken_ashi(candles):
    result = []

    for i, c in enumerate(candles):
        ha_close = (
            c["open"] + c["high"] +
            c["low"] + c["close"]
        ) / 4

        if i == 0:
            ha_open = (c["open"] + c["close"]) / 2
        else:
            ha_open = (
                result[-1]["open"] +
                result[-1]["close"]
            ) / 2

        result.append({
            "open": ha_open,
            "close": ha_close,
            "high": max(c["high"], ha_open, ha_close),
            "low": min(c["low"], ha_open, ha_close)
        })

    return result

# ---------------- CHART / VISUAL ANALYSIS ----------------

def make_chart(candles, trade, filename):
    data = candles[-100:]
    ha = heiken_ashi(data)

    lows, highs = confirmed_swings(data)

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i, c in enumerate(ha):
        up = c["close"] >= c["open"]
        color = "#159B65" if up else "#D94B55"

        ax.plot(
            [i, i], [c["low"], c["high"]],
            color=color, linewidth=1
        )

        bottom = min(c["open"], c["close"])
        height = max(
            abs(c["close"] - c["open"]), 1e-9
        )

        ax.add_patch(Rectangle(
            (i-0.38, bottom), 0.76, height,
            facecolor=color, edgecolor=color
        ))

    # ATR for visual zone tolerance.
    tr = []
    for i in range(1, len(data)):
        tr.append(max(
            data[i]["high"] - data[i]["low"],
            abs(data[i]["high"] - data[i-1]["close"]),
            abs(data[i]["low"] - data[i-1]["close"])
        ))

    atr = float(np.mean(tr[-14:])) if tr else 0
    tolerance = max(atr * 0.25, 1e-9)

    # Confirmed swing markers.
    for i, price in lows:
        if i >= len(data)-60:
            ax.scatter(i, price, marker="^", color="green", s=22)

    for i, price in highs:
        if i >= len(data)-60:
            ax.scatter(i, price, marker="v", color="red", s=22)

    # Trendlines from last two confirmed swings.
    for swings, color in ((lows, "green"), (highs, "red")):
        if len(swings) >= 2:
            (x1, y1), (x2, y2) = swings[-2:]
            ax.plot(
                [x1, x2, len(data)+5],
                [
                    y1,
                    y2,
                    y2 + (y2-y1) * (
                        len(data)+5-x2
                    ) / max(x2-x1, 1)
                ],
                linestyle="--", color=color,
                alpha=0.65, linewidth=1.2
            )

    # Strong zones: minimum 3 nearby confirmed swing touches.
    for swings, color, label in (
        (lows, "green", "STRONG SUPPORT"),
        (highs, "red", "STRONG RESISTANCE")
    ):
        levels = [p for _, p in swings]
        used = set()

        for i, level in enumerate(levels):
            if i in used:
                continue

            cluster = [
                (j, p) for j, p in enumerate(levels)
                if abs(p-level) <= tolerance
            ]

            if len(cluster) >= 3:
                prices = [p for _, p in cluster]
                lo, hi = min(prices), max(prices)
                ax.axhspan(
                    lo-tolerance*0.15,
                    hi+tolerance*0.15,
                    color=color, alpha=0.12
                )
                ax.text(
                    len(data)-1, hi,
                    label, fontsize=7, color=color
                )
                used.update(j for j, _ in cluster)

    # Turtle Body Sweep (visual only).
    for i in range(1, len(data)):
        prev = data[i-1]
        cur = data[i]

        prev_body_high = max(prev["open"], prev["close"])
        prev_body_low = min(prev["open"], prev["close"])

        bearish = (
            cur["high"] > prev_body_high and
            cur["close"] < prev_body_high
        )
        bullish = (
            cur["low"] < prev_body_low and
            cur["close"] > prev_body_low
        )

        if bearish:
            ax.scatter(i, cur["high"], marker="v",
                       color="purple", s=55)
            ax.text(i, cur["high"], " TBS",
                    fontsize=7, color="purple")
        elif bullish:
            ax.scatter(i, cur["low"], marker="^",
                       color="purple", s=55)
            ax.text(i, cur["low"], " TBS",
                    fontsize=7, color="purple")

    # Entry / SL / TP Position Drawing.
    entry = trade["entry"]
    sl = trade["stop_loss"]
    tp = trade["take_profit"]

    x0 = len(data)-1
    x1 = len(data)+5

    is_buy = trade["direction"] == "BUY"

    risk_color = "#F3B2B2" if is_buy else "#F3B2B2"
    reward_color = "#A8E2C2" if is_buy else "#A8E2C2"

    ax.add_patch(Rectangle(
        (x0, min(entry, sl)),
        x1-x0, abs(entry-sl),
        facecolor=risk_color, alpha=0.45
    ))

    ax.add_patch(Rectangle(
        (x0, min(entry, tp)),
        x1-x0, abs(entry-tp),
        facecolor=reward_color, alpha=0.45
    ))

    ax.axhline(entry, color="blue", linewidth=1.5)
    ax.axhline(sl, color="red", linewidth=1.5)
    ax.axhline(tp, color="green", linewidth=1.5)

    ax.text(x1, entry, f" ENTRY {entry:.6f}", fontsize=8)
    ax.text(x1, sl, f" SL {sl:.6f}", fontsize=8, color="red")
    ax.text(x1, tp, f" TP {tp:.6f}", fontsize=8, color="green")

    ax.set_xlim(-1, len(data)+9)
    ax.set_title(
        f"PK BOT V9 | {trade['symbol']} | "
        f"{trade['timeframe']} | {trade['direction']}"
    )
    ax.grid(alpha=0.15)
    ax.set_ylabel("Original Price Scale")
    fig.tight_layout()

    os.makedirs("charts", exist_ok=True)
    fig.savefig(filename, dpi=140, facecolor="white")
    plt.close(fig)

    return filename

# ---------------- TRADE ID / QUEUE ----------------

def make_trade_id(signal):
    raw = "|".join([
        signal["symbol"],
        signal["timeframe"],
        signal["signal_time"],
        signal["direction"],
        "RVI_CROSS"
    ])
    return hashlib.sha256(
        raw.encode()
    ).hexdigest()[:16].upper()

def enqueue(state, message, chart=None, event_id=None):
    event_id = event_id or hashlib.sha256(
        message.encode()
    ).hexdigest()

    if any(x["event_id"] == event_id
           for x in state["outbox"]):
        return

    state["outbox"].append({
        "event_id": event_id,
        "message": message,
        "chart": chart,
        "attempts": 0,
        "next_attempt": 0,
        "status": "PENDING",
        "created_at": now_utc().isoformat(),
        "telegram_message_id": None
    })

def signal_message(t):
    return (
        f"🚨 {BOT_NAME} — NEW SIGNAL\n"
        f"Trade ID: {t['trade_id']}\n"
        f"Pair: {t['symbol']}\n"
        f"Direction: {t['direction']}\n"
        f"Timeframe: {t['timeframe']}\n"
        f"Entry: {t['entry']:.8f}\n"
        f"SL: {t['stop_loss']:.8f}\n"
        f"TP: {t['take_profit']:.8f}\n"
        f"Risk Reward: 1:{RR:.0f}\n"
        f"Signal Time: {bd_time(t['entry_time'])}\n"
        f"RVI Main: {t['rvi_main']:.5f}\n"
        f"RVI Signal: {t['rvi_signal']:.5f}"
    )

def result_message(t):
    return (
        f"📊 {BOT_NAME} — TRADE RESULT\n"
        f"Trade ID: {t['trade_id']}\n"
        f"Pair: {t['symbol']} | {t['direction']}\n"
        f"Timeframe: {t['timeframe']}\n"
        f"Entry: {t['entry']:.8f}\n"
        f"SL: {t['stop_loss']:.8f}\n"
        f"TP: {t['take_profit']:.8f}\n"
        f"Result: {t['result']}\n"
        f"Realized R: {t['realized_r']:+.1f}R\n"
        f"Entry Time: {bd_time(t['entry_time'])}\n"
        f"Exit Time: {bd_time(t['exit_time'])}\n"
        f"Runtime: {t['runtime']}"
    )

def send_telegram(item):
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram Secrets Missing")

    base = f"https://api.telegram.org/bot{TOKEN}"

    chart = item.get("chart")
    if chart and os.path.isfile(chart):
        with open(chart, "rb") as photo:
            r = requests.post(
                base + "/sendPhoto",
                data={
                    "chat_id": CHAT_ID,
                    "caption": item["message"][:1024]
                },
                files={"photo": photo},
                timeout=45
            )
    else:
        r = requests.post(
            base + "/sendMessage",
            data={
                "chat_id": CHAT_ID,
                "text": item["message"],
                "disable_web_page_preview": True
            },
            timeout=30
        )

    r.raise_for_status()
    data = r.json()

    if not data.get("ok"):
        raise RuntimeError(str(data))

    return data["result"]["message_id"]

def process_outbox(state):
    for item in state["outbox"]:
        if item["status"] == "SENT":
            continue

        if time.time() < item.get("next_attempt", 0):
            continue

        try:
            # Save pending state before attempting delivery.
            save_state(state)

            message_id = send_telegram(item)

            item["status"] = "SENT"
            item["telegram_message_id"] = message_id
            item["sent_at"] = now_utc().isoformat()

            print("TELEGRAM SENT:", item["event_id"])

        except Exception as e:
            item["attempts"] += 1
            item["next_attempt"] = (
                time.time() + min(
                    3600, 60 * (2 ** min(item["attempts"], 6))
                )
            )

            STATE["telegram_failures"] += 1
            stats()["telegram_failures"] += 1
            print("TELEGRAM RETRY:", str(e))

        save_state(state)

# ---------------- TRADE MONITOR ----------------

def monitor_trade(trade, candles):
    if trade["status"] != "ACTIVE":
        return False

    last_checked = trade.get(
        "last_checked_time", trade["signal_time"]
    )

    changed = False

    for candle in candles:
        if parse_time(candle["time"]) <= parse_time(last_checked):
            continue

        high = candle["high"]
        low = candle["low"]

        if trade["direction"] == "BUY":
            sl_hit = low <= trade["stop_loss"]
            tp_hit = high >= trade["take_profit"]
        else:
            sl_hit = high >= trade["stop_loss"]
            tp_hit = low <= trade["take_profit"]

        if sl_hit and tp_hit:
            trade["status"] = "AMBIGUOUS"
            trade["result"] = "AMBIGUOUS"
            trade["realized_r"] = 0.0

        elif sl_hit:
            trade["status"] = "SL_HIT"
            trade["result"] = "LOSS"
            trade["realized_r"] = -1.0

        elif tp_hit:
            trade["status"] = "TP_HIT"
            trade["result"] = "WIN"
            trade["realized_r"] = 3.0

        trade["last_checked_time"] = candle["time"]
        changed = True

        if trade["status"] != "ACTIVE":
            trade["exit_time"] = candle["time"]
            trade["runtime"] = runtime_text(
                trade["entry_time"],
                trade["exit_time"]
            )
            trade["result_delivery_status"] = "PENDING"

            enqueue(
                STATE,
                result_message(trade),
                event_id="RESULT_" + trade["trade_id"]
            )
            break

    return changed

# ---------------- DAILY REPORT ----------------

def daily_report(state):
    today = today_key()

    if state.get("last_report_date") == today:
        return

    current = now_bd()

    if current.hour != 0:
        return

    trades = state["trades"]

    selected = []
    for t in trades:
        entry_day = parse_time(
            t["entry_time"]
        ).astimezone(TZ).strftime("%Y-%m-%d")

        exit_day = (
            parse_time(t["exit_time"])
            .astimezone(TZ).strftime("%Y-%m-%d")
            if t.get("exit_time") else ""
        )

        if (
            entry_day == today or
            exit_day == today or
            t["status"] == "ACTIVE"
        ):
            selected.append(t)

    wins = sum(t["result"] == "WIN" for t in selected)
    losses = sum(t["result"] == "LOSS" for t in selected)
    ambiguous = sum(
        t["result"] == "AMBIGUOUS" for t in selected
    )
    active = sum(t["status"] == "ACTIVE" for t in selected)

    completed = wins + losses
    win_rate = wins / completed * 100 if completed else 0
    net_r = sum(float(t.get("realized_r", 0)) for t in selected)

    s = stats()

    lines = [
        f"📊 {BOT_NAME} — DAILY REPORT",
        f"Date: {today}",
        f"Total Scan Runs: {s['scans']}",
        f"Market Scans: {s['market_scans']}",
        f"BUY: {sum(t['direction']=='BUY' for t in selected)}",
        f"SELL: {sum(t['direction']=='SELL' for t in selected)}",
        f"WIN: {wins}",
        f"LOSS: {losses}",
        f"AMBIGUOUS: {ambiguous}",
        f"ACTIVE: {active}",
        f"Win Rate: {win_rate:.2f}%",
        f"Net R: {net_r:+.1f}R",
        f"Data Failures: {s['data_failures']}",
        f"Telegram Failures: {s['telegram_failures']}",
        "",
        "TRADE DETAILS"
    ]

    for t in selected:
        lines.append(
            f"{t['trade_id']} | {t['symbol']} | "
            f"{t['direction']} | {t['timeframe']} | "
            f"{t['result']} | "
            f"{t.get('realized_r', 0):+.1f}R | "
            f"{t.get('runtime', 'ACTIVE')}"
        )

    event_id = "DAILY_REPORT_" + today

    enqueue(
        state,
        "\n".join(lines),
        event_id=event_id
    )

    state["last_report_date"] = today
    save_state(state)

# ---------------- SCAN ENGINE ----------------

def process_market(symbol, ticker, state):
    print("SCANNING:", symbol)

    if not market_allowed(symbol):
        print("MARKET CLOSED:", symbol)
        return

    base = download_data(ticker)

    if base is None:
        state["data_failures"] += 1
        stats()["data_failures"] += 1
        print("DATA FAILURE:", symbol)
        return

    frames = build_timeframes(base)

    # Monitor all existing trades independently.
    for tf in TIMEFRAMES:
        frame = frames.get(tf)

        if frame is None or frame.empty:
            continue

        candles = to_candles(frame)

        for trade in state["trades"]:
            if (
                trade["status"] == "ACTIVE" and
                trade["symbol"] == symbol and
                trade["timeframe"] == tf
            ):
                monitor_trade(trade, candles)

    # Higher timeframe gets priority.
    for tf in TIMEFRAMES:
        frame = frames.get(tf)

        if not data_is_fresh(frame, tf, symbol):
            continue

        candles = to_candles(frame)

        signal = detect_signal(candles, symbol, tf)
        if not signal:
            continue

        signal_key = "|".join([
            symbol,
            tf,
            signal["signal_time"],
            signal["direction"],
            "RVI_CROSS"
        ])

        if signal_key in state["seen"]:
            continue

        trade = calculate_levels(signal, candles)
        if not trade:
            continue

        trade_id = make_trade_id(signal)

        trade.update({
            "trade_id": trade_id,
            "signal_id": signal_key,
            "entry_time": signal["signal_time"],
            "status": "ACTIVE",
            "result": "ACTIVE",
            "realized_r": 0.0,
            "last_checked_time": signal["signal_time"],
            "telegram_delivery_status": "PENDING"
        })

        chart_path = f"charts/{trade_id}.png"

        try:
            make_chart(candles, trade, chart_path)
        except Exception as e:
            print("CHART ERROR:", str(e))
            chart_path = None

        state["trades"].append(trade)
        state["seen"].append(signal_key)

        if len(state["seen"]) > 20000:
            state["seen"] = state["seen"][-15000:]

        stats()["buy" if trade["direction"] == "BUY" else "sell"] += 1

        enqueue(
            state,
            signal_message(trade),
            chart=chart_path,
            event_id="SIGNAL_" + trade_id
        )

        save_state(state)

        print("NEW SIGNAL:", trade_id)

        # Only one new signal per market per scan.
        break

# ---------------- MAIN ----------------

def main():
    global STATE

    STATE = load_state()

    print("=" * 55)
    print(BOT_NAME, "STARTED")
    print("Bangladesh Time:", now_bd().isoformat())
    print("=" * 55)

    STATE["scan_runs"] += 1
    stats()["scans"] += 1

    for symbol, ticker in MARKETS.items():
        try:
            STATE["total_market_scans"] += 1
            stats()["market_scans"] += 1

            process_market(symbol, ticker, STATE)
            save_state(STATE)

        except Exception:
            print("MARKET PROCESS ERROR:", symbol)
            traceback.print_exc()
            save_state(STATE)

    # Result and signal messages are queued before delivery.
    daily_report(STATE)
    process_outbox(STATE)

    # Persist final delivery states.
    save_state(STATE)

    print("SCAN COMPLETE")
    print("Trades:", len(STATE["trades"]))
    print("Pending Telegram:", sum(
        x["status"] != "SENT" for x in STATE["outbox"]
    ))

if __name__ == "__main__":
    main()
