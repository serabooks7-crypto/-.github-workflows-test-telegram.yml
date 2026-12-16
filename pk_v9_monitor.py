
# ============================================================
# PK BOT V9 — TRADE MONITOR
# SL / TP1 ONLY | NO TP2
# ============================================================

import logging
from datetime import datetime, timezone

from pk_v9_telegram import send_telegram_message

logger = logging.getLogger(__name__)


def valid_price(value):
    try:
        value = float(value)
        return value > 0 and value < float("inf")
    except (TypeError, ValueError):
        return False


def get_entry(trade):
    return trade.get("entry", trade.get("entry_reference"))


def format_trade_result(trade, status, exit_price):
    entry = float(get_entry(trade))
    exit_price = float(exit_price)

    direction = str(trade.get("direction", "")).upper()

    pnl = (
        exit_price - entry
        if direction == "BUY"
        else entry - exit_price
    )

    percentage = pnl / entry * 100 if entry else 0

    emoji = "✅" if status == "TP1_HIT" else "❌"

    return (
        f"{emoji} <b>PK BOT V9 — TRADE CLOSED</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 Market: {trade.get('symbol', 'UNKNOWN')}\n"
        f"⏱ Timeframe: {trade.get('timeframe', 'UNKNOWN')}\n"
        f"📌 Direction: {direction}\n"
        f"📍 Entry: {entry:.8f}\n"
        f"🏁 Exit: {exit_price:.8f}\n"
        f"📈 PNL: {pnl:+.8f}\n"
        f"📊 PNL %: {percentage:+.2f}%\n"
        f"📋 Result: {status}\n"
        f"━━━━━━━━━━━━━━━━━━"
    )


def close_trade(trade, status, exit_price):
    if trade.get("status") != "ACTIVE":
        return trade

    result = trade.copy()

    now = datetime.now(timezone.utc).isoformat()

    result.update({
        "status": status,
        "exit_price": float(exit_price),
        "exit_reason": status,
        "closed_at": now,
        "exit_time": now,
        "realized_pnl": (
            float(exit_price) - float(get_entry(trade))
            if str(trade.get("direction")).upper() == "BUY"
            else float(get_entry(trade)) - float(exit_price)
        ),
    })

    result.pop("tp2", None)

    try:
        message = format_trade_result(
            result,
            status,
            exit_price
        )

        result["result_notification_sent"] = (
            send_telegram_message(message)
        )

    except Exception:
        logger.exception("Trade result notification failed")
        result["result_notification_sent"] = False

    return result


def monitor_trade(trade, candle):
    """
    candle may be:
      - dict containing High and Low
      - dict containing high and low
      - a single numeric current price (backward compatibility)

    Candle High/Low are preferred for accurate hit detection.
    """

    if not isinstance(trade, dict):
        return trade

    if trade.get("status") != "ACTIVE":
        return trade

    direction = str(
        trade.get("direction", "")
    ).upper()

    if direction not in ("BUY", "SELL"):
        return trade

    entry = get_entry(trade)
    sl = trade.get("sl")
    tp1 = trade.get("tp1")

    if not all(valid_price(v) for v in (entry, sl, tp1)):
        return trade

    entry = float(entry)
    sl = float(sl)
    tp1 = float(tp1)

    if direction == "BUY" and not sl < entry < tp1:
        return trade

    if direction == "SELL" and not tp1 < entry < sl:
        return trade

    if isinstance(candle, dict):
        high = candle.get("High", candle.get("high"))
        low = candle.get("Low", candle.get("low"))
        close = candle.get("Close", candle.get("close"))

        if not valid_price(high) or not valid_price(low):
            return trade

        high = float(high)
        low = float(low)

        if high < low:
            return trade

        current_price = (
            float(close)
            if valid_price(close)
            else (high + low) / 2
        )

    elif valid_price(candle):
        current_price = float(candle)
        high = current_price
        low = current_price

    else:
        return trade

    if direction == "BUY":
        sl_hit = low <= sl
        tp_hit = high >= tp1
    else:
        sl_hit = high >= sl
        tp_hit = low <= tp1

    # Conservative rule when both levels occur in one candle.
    if sl_hit:
        return close_trade(trade, "SL_HIT", sl)

    if tp_hit:
        return close_trade(trade, "TP1_HIT", tp1)

    result = trade.copy()

    result["current_price"] = current_price

    if direction == "BUY":
        pnl = current_price - entry
    else:
        pnl = entry - current_price

    result["unrealized_pnl"] = pnl
    result["floating_pnl"] = pnl
    result["unrealized_pnl_percent"] = (
        pnl / entry * 100
    )

    result.pop("tp2", None)

    return result


def monitor_active_trades(trades, market_candles):
    updated = []

    if not isinstance(trades, list):
        return updated

    for trade in trades:
        if not isinstance(trade, dict):
            continue

        symbol = trade.get("symbol")

        candle = market_candles.get(symbol)

        if candle is None:
            updated.append(trade)
            continue

        updated.append(
            monitor_trade(trade, candle)
        )

    return updated


# Compatibility aliases
check_trade = monitor_trade
monitor_trades = monitor_active_trades
update_active_trade = monitor_trade
