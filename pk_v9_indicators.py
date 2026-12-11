
"""
PK BOT V9 - TradingView RVI Engine
RVI Length = 8
Signal = 4-bar SWMA
"""

def weighted_4(values):
    result = [None] * len(values)

    for i in range(3, len(values)):
        window = values[i-3:i+1]

        if any(v is None for v in window):
            continue

        result[i] = (
            values[i]
            + 2 * values[i-1]
            + 2 * values[i-2]
            + values[i-3]
        ) / 6.0

    return result


def calculate_rvi(candles, length=8, signal_length=4):

    if length < 1 or signal_length != 4:
        raise ValueError("TradingView RVI requires Signal Length 4")

    if not candles:
        return {"main": [], "signal": []}

    numerator = []
    denominator = []

    for c in candles:
        numerator.append(float(c["close"]) - float(c["open"]))
        denominator.append(float(c["high"]) - float(c["low"]))

    smooth_num = weighted_4(numerator)
    smooth_den = weighted_4(denominator)

    main = [None] * len(candles)

    for i in range(len(candles)):
        start = i - length + 1

        if start < 0:
            continue

        n = smooth_num[start:i+1]
        d = smooth_den[start:i+1]

        if any(v is None for v in n + d):
            continue

        den_sum = sum(d)

        if den_sum == 0:
            continue

        main[i] = sum(n) / den_sum

    signal = weighted_4(main)

    return {
        "main": main,
        "signal": signal
    }


def check_rvi_crossover(main, signal):

    if len(main) < 2 or len(signal) < 2:
        return None

    pm, cm = main[-2], main[-1]
    ps, cs = signal[-2], signal[-1]

    if None in (pm, cm, ps, cs):
        return None

    if pm <= ps and cm > cs:
        return "BUY"

    if pm >= ps and cm < cs:
        return "SELL"

    return None
