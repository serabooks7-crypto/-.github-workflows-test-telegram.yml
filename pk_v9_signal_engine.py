
"""
PK BOT V9 - Signal Engine
"""

from pk_v9_config import (
    BUY_ZONE_LOW,
    BUY_ZONE_HIGH,
    SELL_ZONE_LOW,
    SELL_ZONE_HIGH,
)
from pk_v9_indicators import calculate_rvi, check_rvi_crossover


def generate_signal(candles, symbol, timeframe):

    if len(candles) < 20:
        return None

    # Only closed candles are used.
    closed_candles = candles[:-1]

    if len(closed_candles) < 10:
        return None

    rvi = calculate_rvi(closed_candles)

    main = rvi["main"]
    signal = rvi["signal"]

    if len(main) < 2:
        return None

    crossover = check_rvi_crossover(main, signal)

    if crossover is None:
        return None

    current_rvi = main[-1]

    if current_rvi is None:
        return None

    if crossover == "BUY":
        if BUY_ZONE_LOW <= current_rvi <= BUY_ZONE_HIGH:
            direction = "BUY"
        else:
            return None

    elif crossover == "SELL":
        if SELL_ZONE_LOW <= current_rvi <= SELL_ZONE_HIGH:
            direction = "SELL"
        else:
            return None

    else:
        return None

    candle = closed_candles[-1]

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "entry_reference": float(candle["close"]),
        "rvi_main": current_rvi,
        "rvi_signal": signal[-1],
        "signal_time": candle.get("time"),
        "status": "PENDING",
    }
