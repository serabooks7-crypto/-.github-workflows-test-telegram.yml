
"""
PK BOT V9 - Trade Monitoring Engine
Tracks TP, SL and ambiguous outcomes.
"""


def monitor_trade(trade, candle):

    if trade.get("status") != "ACTIVE":
        return trade

    high = float(candle["high"])
    low = float(candle["low"])

    entry = float(trade["entry"])
    sl = float(trade["stop_loss"])
    tp = float(trade["take_profit"])

    direction = trade["direction"]

    if direction == "BUY":
        sl_hit = low <= sl
        tp_hit = high >= tp

    elif direction == "SELL":
        sl_hit = high >= sl
        tp_hit = low <= tp

    else:
        return trade

    updated = trade.copy()

    if sl_hit and tp_hit:
        updated["status"] = "AMBIGUOUS"
        updated["result"] = "BOTH_TOUCHED"

    elif sl_hit:
        updated["status"] = "SL_HIT"
        updated["result"] = "LOSS"
        updated["realized_r"] = -1.0

    elif tp_hit:
        updated["status"] = "TP_HIT"
        updated["result"] = "WIN"
        updated["realized_r"] = 4.0

    return updated


def monitor_all_trades(trades, candle):

    updated_trades = []

    for trade in trades:
        updated = monitor_trade(trade, candle)
        updated_trades.append(updated)

    return updated_trades
