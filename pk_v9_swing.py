
"""
PK BOT V9 - Swing Detection Module

FINAL RULE:
Swing Left  = 2
Swing Right = 2

Only confirmed swings are used.
Stop Loss uses the latest confirmed swing.
"""

from typing import Any, Dict, List, Optional

SWING_LEFT = 2
SWING_RIGHT = 2

SWING_DESCRIPTION = "Confirmed Swing (2L + 2R)"


def _get_candles(candles):
    """Convert DataFrame or list of dictionaries into candle dictionaries."""

    if hasattr(candles, "to_dict"):
        try:
            return candles.to_dict("records")
        except Exception:
            pass

    return list(candles)


def _price(candle, field):
    """Read OHLC values safely."""

    value = candle.get(field)

    if value is None:
        raise ValueError(f"Missing candle field: {field}")

    return float(value)


def detect_swing_points(
    candles,
    left_bars: int = SWING_LEFT,
    right_bars: int = SWING_RIGHT
) -> Dict[str, List[Dict[str, Any]]]:

    if left_bars != 2 or right_bars != 2:
        raise ValueError("PK V9 requires Swing Left 2 + Swing Right 2.")

    data = _get_candles(candles)

    swing_highs = []
    swing_lows = []

    total = len(data)

    if total < left_bars + right_bars + 1:
        return {
            "swing_highs": [],
            "swing_lows": [],
            "swing_setting": "2L + 2R"
        }

    # Last two candles cannot confirm a swing.
    for i in range(left_bars, total - right_bars):

        current = data[i]

        current_high = _price(current, "high")
        current_low = _price(current, "low")

        left = data[i - left_bars:i]
        right = data[i + 1:i + right_bars + 1]

        # Swing High: strictly higher than all 2 candles
        # on both sides.
        is_swing_high = all(
            current_high > _price(c, "high")
            for c in left + right
        )

        # Swing Low: strictly lower than all 2 candles
        # on both sides.
        is_swing_low = all(
            current_low < _price(c, "low")
            for c in left + right
        )

        candle_time = current.get(
            "time",
            current.get("timestamp")
        )

        if is_swing_high:
            swing_highs.append({
                "index": i,
                "time": candle_time,
                "price": current_high,
                "type": "SWING_HIGH",
                "left_bars": 2,
                "right_bars": 2,
                "confirmed": True
            })

        if is_swing_low:
            swing_lows.append({
                "index": i,
                "time": candle_time,
                "price": current_low,
                "type": "SWING_LOW",
                "left_bars": 2,
                "right_bars": 2,
                "confirmed": True
            })

    return {
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
        "swing_setting": "2L + 2R"
    }


def get_latest_confirmed_swing(
    candles,
    direction: str
) -> Optional[Dict[str, Any]]:

    swings = detect_swing_points(candles)

    direction = direction.upper()

    if direction in ("BUY", "LONG"):
        points = swings["swing_lows"]

    elif direction in ("SELL", "SHORT"):
        points = swings["swing_highs"]

    else:
        raise ValueError("Direction must be BUY or SELL.")

    if not points:
        return None

    return points[-1]


def calculate_swing_stop_loss(
    candles,
    direction: str,
    entry_price: float,
    buffer: float = 0.0
) -> Optional[float]:

    direction = direction.upper()

    swing = get_latest_confirmed_swing(
        candles,
        direction
    )

    if swing is None:
        return None

    entry_price = float(entry_price)
    buffer = abs(float(buffer))

    swing_price = float(swing["price"])

    if direction in ("BUY", "LONG"):

        stop_loss = swing_price - buffer

        if stop_loss >= entry_price:
            return None

        return stop_loss

    if direction in ("SELL", "SHORT"):

        stop_loss = swing_price + buffer

        if stop_loss <= entry_price:
            return None

        return stop_loss

    return None


def get_swing_configuration():

    return {
        "swing_left": 2,
        "swing_right": 2,
        "description": SWING_DESCRIPTION
    }
