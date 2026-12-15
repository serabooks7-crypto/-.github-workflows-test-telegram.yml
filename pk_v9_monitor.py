
# ============================================================
# PK BOT V9 — TRADE MONITOR
# ============================================================

import logging

from pk_v9_telegram import send_telegram_message

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# PRICE VALIDATION
# ------------------------------------------------------------

def valid_price(value):

    try:
        value = float(value)
        return value > 0 and value < float("inf")
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------
# TRADE RESULT MESSAGE
# ------------------------------------------------------------

def format_trade_result(trade, status, exit_price):

    symbol = trade.get("symbol", "UNKNOWN")
    direction = trade.get("direction", "UNKNOWN")

    entry = float(
        trade.get("entry", trade.get("entry_reference"))
    )

    exit_price = float(exit_price)

    if direction == "BUY":
        pnl = exit_price - entry
    else:
        pnl = entry - exit_price

    percentage = (pnl / entry) * 100

    emoji = "✅" if status == "TP1_HIT" else "❌"

    return (
        f"{emoji} <b>PK BOT V9 TRADE CLOSED</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 Market: {symbol}\n"
        f"📌 Direction: {direction}\n"
        f"📍 Entry: {entry:.8f}\n"
        f"🏁 Exit: {exit_price:.8f}\n"
        f"📈 PNL: {pnl:+.8f}\n"
        f"📊 PNL %: {percentage:+.2f}%\n"
        f"📋 Result: {status}\n"
        f"━━━━━━━━━━━━━━━━━━"
    )


# ------------------------------------------------------------
# TRADE CLOSURE
# ------------------------------------------------------------

def close_trade(trade, status, exit_price):

    if trade.get("status") != "ACTIVE":
        return trade

    result = trade.copy()

    result.update({
        "status": status,
        "exit_price": float(exit_price),
        "exit_reason": status,
    })

    result.pop("tp2", None)

    try:

        message = format_trade_result(
            result,
            status,
            exit_price
        )

        delivery = send_telegram_message(message)

        result["result_notification_sent"] = delivery

    except Exception:

        logger.exception("Trade result notification failed")

        result["result_notification_sent"] = False

    return result


# ------------------------------------------------------------
# SINGLE TRADE MONITOR
# ------------------------------------------------------------

def monitor_trade(trade, current_price):

    if not isinstance(trade, dict):
        return trade

    if trade.get("status") != "ACTIVE":
        return trade

    if not valid_price(current_price):
        return trade

    direction = str(
        trade.get("direction", "")
    ).upper()

    if direction not in ("BUY", "SELL"):
        return trade

    entry = trade.get(
        "entry",
        trade.get("entry_reference")
    )

    sl = trade.get("sl")
    tp1 = trade.get("tp1")

    if not all(valid_price(v) for v in [entry, sl, tp1]):
        return trade

    current_price = float(current_price)
    entry = float(entry)
    sl = float(sl)
    tp1 = float(tp1)

    if direction == "BUY":

        # Conservative priority: SL before TP1
        # when both levels are crossed in one candle.

        if current_price <= sl:
            return close_trade(
                trade,
                "SL_HIT",
                sl
            )

        if current_price >= tp1:
            return close_trade(
                trade,
                "TP1_HIT",
                tp1
            )

    else:

        if current_price >= sl:
            return close_trade(
                trade,
                "SL_HIT",
                sl
            )

        if current_price <= tp1:
            return close_trade(
                trade,
                "TP1_HIT",
                tp1
            )

    result = trade.copy()

    result["current_price"] = current_price

    if direction == "BUY":
        result["unrealized_pnl"] = current_price - entry
    else:
        result["unrealized_pnl"] = entry - current_price

    result["unrealized_pnl_percent"] = (
        result["unrealized_pnl"] / entry
    ) * 100

    return result


# ------------------------------------------------------------
# MULTIPLE TRADE MONITOR
# ------------------------------------------------------------

def monitor_active_trades(trades, market_prices):

    updated_trades = []

    if not isinstance(trades, list):
        return updated_trades

    for trade in trades:

        if not isinstance(trade, dict):
            continue

        symbol = trade.get("symbol")

        if not symbol:
            updated_trades.append(trade)
            continue

        current_price = market_prices.get(symbol)

        updated = monitor_trade(
            trade,
            current_price
        )

        updated_trades.append(updated)

    return updated_trades


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

check_trade = monitor_trade
monitor_trades = monitor_active_trades
update_active_trade = monitor_trade
