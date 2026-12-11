
"""
PK BOT V9 - Swing SL / TP Engine
Risk Reward: 1:4
Confirmed pivot: 2 left + 2 right
"""

from pk_v9_config import (
    RISK_REWARD,
    SWING_LEFT,
    SWING_RIGHT,
    SL_BUFFER,
)


def find_swing_low(candles):
    swings = []

    for i in range(SWING_LEFT, len(candles) - SWING_RIGHT):
        low = float(candles[i]["low"])

        left = [
            float(candles[j]["low"])
            for j in range(i - SWING_LEFT, i)
        ]

        right = [
            float(candles[j]["low"])
            for j in range(i + 1, i + SWING_RIGHT + 1)
        ]

        if low < min(left) and low < min(right):
            swings.append(low)

    return swings[-1] if swings else None


def find_swing_high(candles):
    swings = []

    for i in range(SWING_LEFT, len(candles) - SWING_RIGHT):
        high = float(candles[i]["high"])

        left = [
            float(candles[j]["high"])
            for j in range(i - SWING_LEFT, i)
        ]

        right = [
            float(candles[j]["high"])
            for j in range(i + 1, i + SWING_RIGHT + 1)
        ]

        if high > max(left) and high > max(right):
            swings.append(high)

    return swings[-1] if swings else None


def calculate_trade_levels(signal, candles, entry_price=None):

    direction = signal["direction"]

    if entry_price is None:
        entry = float(signal["entry_reference"])
    else:
        entry = float(entry_price)

    if direction == "BUY":

        swing = find_swing_low(candles)

        if swing is None:
            return None

        sl = swing - SL_BUFFER

        if sl >= entry:
            return None

        risk = entry - sl
        tp = entry + (risk * RISK_REWARD)

    elif direction == "SELL":

        swing = find_swing_high(candles)

        if swing is None:
            return None

        sl = swing + SL_BUFFER

        if sl <= entry:
            return None

        risk = sl - entry
        tp = entry - (risk * RISK_REWARD)

    else:
        return None

    return {
        **signal,
        "entry": round(entry, 8),
        "stop_loss": round(sl, 8),
        "take_profit": round(tp, 8),
        "risk_distance": round(risk, 8),
        "risk_reward": RISK_REWARD,
        "status": "ACTIVE",
    }
