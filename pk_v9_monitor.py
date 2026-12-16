
# ============================================================
# PK BOT V9 — TRADE MONITOR
# CLOSED CANDLE MONITORING
# TP1 ONLY | NO TP2
# RESULT DELIVERY RETRY
# ============================================================

import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

BD_TZ = ZoneInfo("Asia/Dhaka")

logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def bd_now():
    return datetime.now(timezone.utc).astimezone(BD_TZ)


def valid_price(value):
    try:
        price = float(value)
        return price > 0
    except (TypeError, ValueError):
        return False


def trade_direction(trade):
    return str(trade.get("direction", "")).upper()


def trade_entry(trade):
    return float(
        trade.get(
            "entry",
            trade.get("entry_reference", trade.get("entry_price"))
        )
    )


def trade_sl(trade):
    return float(trade["sl"])


def trade_tp1(trade):
    return float(trade["tp1"])


def trade_status(trade):
    return str(trade.get("status", "")).upper()


def get_quantity(trade):
    try:
        return float(trade.get("quantity", 1))
    except (ValueError, TypeError):
        return 1.0


# ------------------------------------------------------------
# PNL CALCULATION
# ------------------------------------------------------------

def calculate_pnl(trade, exit_price):

    entry = trade_entry(trade)
    direction = trade_direction(trade)
    quantity = get_quantity(trade)

    if direction == "BUY":
        return (exit_price - entry) * quantity

    if direction == "SELL":
        return (entry - exit_price) * quantity

    return 0.0


def calculate_floating_pnl(trade, current_price):

    entry = trade_entry(trade)
    direction = trade_direction(trade)
    quantity = get_quantity(trade)

    if direction == "BUY":
        return (current_price - entry) * quantity

    if direction == "SELL":
        return (entry - current_price) * quantity

    return 0.0


# ------------------------------------------------------------
# TELEGRAM RESULT DELIVERY
# ------------------------------------------------------------

def format_trade_result(trade, status, exit_price):

    symbol = trade.get("symbol", "N/A")
    timeframe = trade.get("timeframe", "N/A")
    direction = trade_direction(trade)

    entry = trade_entry(trade)
    sl = trade_sl(trade)
    tp1 = trade_tp1(trade)

    pnl = calculate_pnl(trade, exit_price)

    result_name = (
        "TP1 HIT"
        if status == "TP1_HIT"
        else "SL HIT"
    )

    lines = [
        "📊 PK BOT V9 — TRADE RESULT",
        "━━━━━━━━━━━━━━━━━━━━",
        f"Market: {symbol}",
        f"Timeframe: {timeframe}",
        f"Direction: {direction}",
        "",
        f"Result: {result_name}",
        f"Entry: {entry:.6f}",
        f"Exit: {exit_price:.6f}",
        f"SL: {sl:.6f}",
        f"TP1: {tp1:.6f}",
        "",
        f"Realized PNL: {pnl:+.6f}",
        f"Closed: {bd_now().strftime('%d-%m-%Y %I:%M:%S %p')} BDT",
        "━━━━━━━━━━━━━━━━━━━━",
    ]

    return "\n".join(lines)


def send_result_notification(trade):

    if trade.get("result_notification_sent") is True:
        return True

    try:

        from pk_v9_telegram import send_telegram_message

        message = format_trade_result(
            trade,
            trade["status"],
            float(trade["exit_price"])
        )

        result = send_telegram_message(message)

        # The Telegram module's contract is Boolean.
        # Only literal True confirms delivery.

        if result is True:

            trade["result_notification_sent"] = True
            trade["result_notification_time"] = (
                bd_now().isoformat()
            )

            logger.info(
                "RESULT MESSAGE SENT: %s",
                trade.get("symbol")
            )

            return True

        logger.error(
            "RESULT MESSAGE DELIVERY FAILED: %s",
            trade.get("symbol")
        )

        trade["result_notification_sent"] = False

        return False

    except Exception:

        logger.exception("RESULT NOTIFICATION ERROR")

        trade["result_notification_sent"] = False

        return False


# ------------------------------------------------------------
# CLOSE TRADE
# ------------------------------------------------------------

def close_trade(trade, status, exit_price):

    if trade_status(trade) != "ACTIVE":
        return trade.copy()

    if status not in ("TP1_HIT", "SL_HIT"):
        raise ValueError("Invalid trade closing status")

    if not valid_price(exit_price):
        raise ValueError("Invalid exit price")

    result = trade.copy()

    exit_price = float(exit_price)

    result.update({
        "status": status,
        "exit_price": exit_price,
        "exit_reason": status,
        "closed_at": bd_now().isoformat(),
        "realized_pnl": calculate_pnl(
            trade,
            exit_price
        ),
        "floating_pnl": 0.0,
        "unrealized_pnl": 0.0,
        "result_notification_sent": False,
    })

    result.pop("tp2", None)
    result.pop("tp", None)

    # Attempt delivery immediately.
    # If unsuccessful, the main scanner will retry.

    send_result_notification(result)

    return result


# ------------------------------------------------------------
# SINGLE TRADE MONITOR
# ------------------------------------------------------------

def monitor_trade(trade, current_price):

    if trade_status(trade) != "ACTIVE":
        return trade

    if not valid_price(current_price):
        return trade

    current_price = float(current_price)

    entry = trade_entry(trade)
    sl = trade_sl(trade)
    tp1 = trade_tp1(trade)

    direction = trade_direction(trade)

    if direction not in ("BUY", "SELL"):
        logger.error("INVALID DIRECTION")
        return trade

    result = trade.copy()

    # --------------------------------------------------------
    # BUY
    # --------------------------------------------------------

    if direction == "BUY":

        sl_hit = current_price <= sl
        tp1_hit = current_price >= tp1

    # --------------------------------------------------------
    # SELL
    # --------------------------------------------------------

    else:

        sl_hit = current_price >= sl
        tp1_hit = current_price <= tp1

    if sl_hit:

        return close_trade(
            result,
            "SL_HIT",
            sl
        )

    if tp1_hit:

        return close_trade(
            result,
            "TP1_HIT",
            tp1
        )

    # --------------------------------------------------------
    # ACTIVE TRADE UPDATE
    # --------------------------------------------------------

    floating = calculate_floating_pnl(
        result,
        current_price
    )

    result.update({
        "current_price": current_price,
        "floating_pnl": floating,
        "unrealized_pnl": floating,
        "unrealized_pnl_percent": (
            floating / entry * 100
        ),
        "last_monitor_update": bd_now().isoformat(),
    })

    return result


# ------------------------------------------------------------
# CLOSED TRADE NOTIFICATION RETRY
# ------------------------------------------------------------

def retry_pending_notifications(trades):

    updated = []

    for trade in trades:

        if not isinstance(trade, dict):
            continue

        status = trade_status(trade)

        if (
            status in ("TP1_HIT", "SL_HIT")
            and trade.get("result_notification_sent") is not True
        ):

            send_result_notification(trade)

        updated.append(trade)

    return updated


# ------------------------------------------------------------
# ACTIVE TRADE COLLECTION MONITOR
# ------------------------------------------------------------

def monitor_active_trades(trades, market_prices):

    updated = []

    for trade in trades:

        if not isinstance(trade, dict):
            continue

        if trade_status(trade) != "ACTIVE":
            updated.append(trade)
            continue

        symbol = trade.get("symbol")

        current_price = market_prices.get(symbol)

        if not valid_price(current_price):
            updated.append(trade)
            continue

        result = monitor_trade(
            trade,
            current_price
        )

        updated.append(result)

    return retry_pending_notifications(updated)


# ------------------------------------------------------------
# MAIN SCANNER COMPATIBILITY
# ------------------------------------------------------------

def monitor_trades(trades, market_prices):

    return monitor_active_trades(
        trades,
        market_prices
    )


def update_active_trade(trade, current_price):

    return monitor_trade(
        trade,
        current_price
    )


def check_trade(trade, current_price):

    return monitor_trade(
        trade,
        current_price
    )


# ------------------------------------------------------------
# END
# ------------------------------------------------------------
