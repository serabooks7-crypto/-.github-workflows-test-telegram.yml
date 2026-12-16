
# ============================================================
# PK BOT V9 — SIGNAL ONLY MAIN
# 20 MARKETS | 6 TIMEFRAMES | 5-MINUTE SCAN
# ============================================================

import os
import json
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from pk_v9_config import (
    BOT_NAME,
    TIMEZONE,
    MARKETS,
    TIMEFRAME_PRIORITY,
    DATA_PERIOD,
    DATA_PERIOD_DAILY,
    MAX_DATA_AGE_MINUTES,
    CRYPTO_MARKETS,
    STATE_FILE,
    ENABLE_CHARTS,
)

from pk_v9_indicators import calculate_all_indicators
from pk_v9_signal_engine import generate_signal
from pk_v9_telegram import send_signal_with_chart

# ------------------------------------------------------------
# GLOBAL SETTINGS
# ------------------------------------------------------------

BD_TZ = ZoneInfo(TIMEZONE)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(BOT_NAME)

RESAMPLE_RULES = {
    "15m": None,
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
}

# ------------------------------------------------------------
# STATE MANAGEMENT
# ------------------------------------------------------------

def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as file:
            state = json.load(file)

        if not isinstance(state, dict):
            state = {}

    except (FileNotFoundError, json.JSONDecodeError, OSError):
        state = {}

    if not isinstance(state.get("seen"), list):
        state["seen"] = []

    if not isinstance(state.get("trades"), list):
        state["trades"] = []

    return state


def save_state(state):
    temp_file = STATE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(state, file, indent=2, default=str)

    os.replace(temp_file, STATE_FILE)


def make_duplicate_key(signal):
    event_id = signal.get("crossover_event_id")

    if event_id:
        return str(event_id)

    # Compatibility fallback for older engine output.
    return "|".join([
        str(signal.get("symbol", "")),
        str(signal.get("timeframe", "")),
        str(signal.get("signal_time", "")),
        str(signal.get("direction", "")),
        str(signal.get("crossover_event", "RVI_CROSS")),
    ])


# ------------------------------------------------------------
# TIMEZONE AND DATA NORMALIZATION
# ------------------------------------------------------------

def normalize_data(data):
    if data is None or data.empty:
        return None

    df = data.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(col).strip().capitalize() for col in df.columns]

    required = ["Open", "High", "Low", "Close"]

    if not all(col in df.columns for col in required):
        logger.warning("Missing OHLC columns")
        return None

    df = df[required].copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([float("inf"), float("-inf")], pd.NA)
    df = df.dropna(subset=required)

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df.index = df.index.tz_convert(BD_TZ)

    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    if df.empty:
        return None

    return df


# ------------------------------------------------------------
# YAHOO FINANCE DATA DOWNLOAD
# ------------------------------------------------------------

def download_data(ticker, interval, period):
    try:
        data = yf.download(
            ticker,
            interval=interval,
            period=period,
            auto_adjust=False,
            progress=False,
            threads=False,
            prepost=False,
        )

        return normalize_data(data)

    except Exception:
        logger.exception(
            "DATA DOWNLOAD ERROR | %s | %s",
            ticker,
            interval
        )
        return None


# ------------------------------------------------------------
# CLOSED CANDLE FILTER
# ------------------------------------------------------------

def remove_unclosed_candles(df, timeframe, now):
    if df is None or df.empty:
        return None

    result = df.copy()

    durations = {
        "15m": timedelta(minutes=15),
        "30m": timedelta(minutes=30),
        "1h": timedelta(hours=1),
        "2h": timedelta(hours=2),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }

    duration = durations[timeframe]

    # Yahoo intraday timestamps represent candle opening time.
    # Daily data: discard the latest row conservatively.
    if timeframe == "1d":
        if len(result) < 2:
            return None
        result = result.iloc[:-1].copy()

    else:
        candle_close_times = result.index + duration
        result = result.loc[candle_close_times <= now].copy()

    if result.empty:
        return None

    # Reject stale data.
    max_age = MAX_DATA_AGE_MINUTES.get(timeframe)

    if max_age is not None:
        last_close_time = result.index[-1] + duration
        age_minutes = (now - last_close_time).total_seconds() / 60

        if age_minutes > max_age:
            logger.warning(
                "STALE DATA BLOCKED | %s | %s | Age %.1f minutes",
                timeframe,
                result.index[-1],
                age_minutes
            )
            return None

    return result


# ------------------------------------------------------------
# TIMEFRAME BUILDER
# ------------------------------------------------------------

def build_timeframes(ticker, now):
    frames = {}

    # Daily candles are downloaded independently.
    daily = download_data(
        ticker,
        interval="1d",
        period=DATA_PERIOD_DAILY
    )

    if daily is not None:
        daily = remove_unclosed_candles(
            daily,
            "1d",
            now
        )

        if daily is not None and len(daily) >= 30:
            frames["1d"] = daily

    # Intraday base data.
    base = download_data(
        ticker,
        interval="15m",
        period=DATA_PERIOD
    )

    if base is None or len(base) < 100:
        logger.warning("INSUFFICIENT 15M DATA | %s", ticker)
        return frames

    # Keep only fully closed 15-minute candles.
    base = remove_unclosed_candles(
        base,
        "15m",
        now
    )

    if base is None or len(base) < 30:
        return frames

    frames["15m"] = base

    # Build higher intraday timeframes.
    for timeframe, rule in RESAMPLE_RULES.items():
        if rule is None:
            continue

        try:
            aggregated = base.resample(
                rule,
                origin="start_day",
                label="right",
                closed="left"
            ).agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
            }).dropna()

            aggregated = remove_unclosed_candles(
                aggregated,
                timeframe,
                now
            )

            if aggregated is not None and len(aggregated) >= 30:
                frames[timeframe] = aggregated

        except Exception:
            logger.exception(
                "TIMEFRAME BUILD ERROR | %s | %s",
                ticker,
                timeframe
            )

    return frames


# ------------------------------------------------------------
# WEEKEND FILTER
# ------------------------------------------------------------

def market_is_allowed(symbol, now):
    if symbol in CRYPTO_MARKETS:
        return True

    # Saturday and Sunday: no new non-crypto signals.
    if now.weekday() >= 5:
        return False

    return True


# ------------------------------------------------------------
# CHART GENERATION
# Visual only. Chart errors never block signal delivery.
# ------------------------------------------------------------

def create_chart_buffer(frame, signal):
    if not ENABLE_CHARTS:
        return None

    try:
        from pk_v9_chart import generate_chart_buffer

        return generate_chart_buffer(
            frame,
            symbol=signal["symbol"],
            timeframe=signal["timeframe"],
            signal=signal
        )

    except Exception:
        logger.exception("CHART GENERATION ERROR")
        return None


# ------------------------------------------------------------
# SIGNAL SCAN
# ------------------------------------------------------------

def scan_market(symbol, ticker, state, now):
    if not market_is_allowed(symbol, now):
        logger.info("WEEKEND MARKET BLOCKED | %s", symbol)
        return 0

    logger.info("SCANNING MARKET | %s | %s", symbol, ticker)

    frames = build_timeframes(ticker, now)

    if not frames:
        logger.warning("NO VALID TIMEFRAMES | %s", symbol)
        return 0

    seen = set(state["seen"])

    # Highest timeframe first.
    for timeframe in TIMEFRAME_PRIORITY:
        frame = frames.get(timeframe)

        if frame is None or len(frame) < 30:
            continue

        try:
            # Add indicators without changing original OHLC.
            indicator_frame = calculate_all_indicators(frame.copy())

            signal = generate_signal(
                indicator_frame,
                symbol,
                timeframe
            )

            if signal is None:
                continue

            duplicate_key = make_duplicate_key(signal)

            if duplicate_key in seen:
                logger.info(
                    "DUPLICATE BLOCKED | %s | %s",
                    symbol,
                    timeframe
                )
                continue

            # Chart is independent of entry and trade calculations.
            chart_buffer = create_chart_buffer(
                frame.tail(75).copy(),
                signal
            )

            # Send chart + signal, or text fallback.
            sent = send_signal_with_chart(
                signal,
                chart_buffer
            )

            if not sent:
                logger.error(
                    "TELEGRAM DELIVERY FAILED | %s | %s",
                    symbol,
                    timeframe
                )
                continue

            state["seen"].append(duplicate_key)
            state["seen"] = state["seen"][-2000:]

            state["trades"].append(signal)
            state["trades"] = state["trades"][-2000:]

            save_state(state)

            logger.info(
                "SIGNAL SENT | %s | %s | %s",
                symbol,
                timeframe,
                signal["direction"]
            )

            # One new signal maximum per market per scan.
            return 1

        except Exception:
            logger.exception(
                "SIGNAL PROCESSING ERROR | %s | %s",
                symbol,
                timeframe
            )

    logger.info("NO VALID SIGNAL | %s", symbol)
    return 0


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():
    now = datetime.now(BD_TZ)

    logger.info("======================================")
    logger.info("%s STARTED", BOT_NAME)
    logger.info("BANGLADESH TIME: %s", now.isoformat())
    logger.info("MARKETS: %s", len(MARKETS))
    logger.info("TIMEFRAME PRIORITY: %s", TIMEFRAME_PRIORITY)
    logger.info("======================================")

    state = load_state()

    total_sent = 0
    total_errors = 0

    for symbol, ticker in MARKETS.items():
        try:
            total_sent += scan_market(
                symbol,
                ticker,
                state,
                now
            )

        except Exception:
            total_errors += 1
            logger.exception("MARKET SCAN FAILED | %s", symbol)

    logger.info("======================================")
    logger.info("SCAN FINISHED")
    logger.info("Signals sent: %s", total_sent)
    logger.info("Market errors: %s", total_errors)
    logger.info("======================================")


if __name__ == "__main__":
    main()
