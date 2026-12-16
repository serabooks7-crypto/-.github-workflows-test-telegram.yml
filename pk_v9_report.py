
# ============================================================
# PK BOT V9 — DAILY REPORT
# TIMEZONE: ASIA/DHAKA
# TP1 ONLY — NO TP2
# ============================================================

import os
import json
import logging
import urllib.request
import urllib.error

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

BD_TZ = ZoneInfo("Asia/Dhaka")

STATE_FILE = "pk_v9_state.json"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# TIME
# ------------------------------------------------------------

def bd_now():
    return datetime.now(timezone.utc).astimezone(BD_TZ)


def parse_datetime(value):
    if not value:
        return None

    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(BD_TZ)

    except (ValueError, TypeError):
        return None


# ------------------------------------------------------------
# STATE
# ------------------------------------------------------------

def load_state(path=STATE_FILE):
    try:
        with open(path, "r", encoding="utf-8") as file:
            state = json.load(file)

        if not isinstance(state, dict):
            return {}

        return state

    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_state(state, path=STATE_FILE):
    temp_path = path + ".tmp"

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            state,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    os.replace(temp_path, path)


# ------------------------------------------------------------
# TRADE HELPERS
# ------------------------------------------------------------

def get_trades(state):
    trades = state.get("trades", [])

    if isinstance(trades, dict):
        return list(trades.values())

    if isinstance(trades, list):
        return trades

    return []


def get_value(trade, *keys, default=None):
    for key in keys:
        value = trade.get(key)

        if value is not None:
            return value

    return default


def trade_status(trade):
    status = str(
        get_value(
            trade,
            "status",
            "trade_status",
            "result",
            "outcome",
            default=""
        )
    ).strip().upper()

    if status in ("ACTIVE", "OPEN", "RUNNING"):
        return "ACTIVE"

    if status in ("TP1", "TP1_HIT", "WIN", "WON", "TARGET_HIT"):
        return "TP1"

    if status in ("SL", "SL_HIT", "LOSS", "LOST", "STOP_LOSS"):
        return "SL"

    return "UNKNOWN"


def trade_pnl(trade):
    stored = get_value(
        trade,
        "realized_pnl",
        "pnl",
        "profit_loss",
        default=None
    )

    if stored is not None:
        try:
            return float(stored)
        except (ValueError, TypeError):
            pass

    entry = get_value(
        trade,
        "entry",
        "entry_reference",
        "entry_price"
    )

    exit_price = get_value(
        trade,
        "exit_price",
        "close_price"
    )

    status = trade_status(trade)

    if exit_price is None and status == "TP1":
        exit_price = trade.get("tp1")

    if exit_price is None and status == "SL":
        exit_price = trade.get("sl")

    try:
        entry = float(entry)
        exit_price = float(exit_price)

        direction = str(
            trade.get("direction", "")
        ).upper()

        quantity = float(
            trade.get("quantity", 1)
        )

        if direction == "BUY":
            return (exit_price - entry) * quantity

        if direction == "SELL":
            return (entry - exit_price) * quantity

    except (ValueError, TypeError):
        pass

    return 0.0


def trade_date(trade):
    value = get_value(
        trade,
        "closed_at",
        "exit_time",
        "close_time",
        "result_time"
    )

    return parse_datetime(value)


# ------------------------------------------------------------
# DAILY REPORT BUILDER
# ------------------------------------------------------------

def build_daily_report(state, now=None):
    now = now or bd_now()

    today = now.date()

    trades = get_trades(state)

    active = []
    closed_today = []
    tp1_wins = []
    sl_losses = []

    for trade in trades:
        status = trade_status(trade)

        if status == "ACTIVE":
            active.append(trade)
            continue

        if status not in ("TP1", "SL"):
            continue

        closed_at = trade_date(trade)

        if closed_at and closed_at.date() == today:
            closed_today.append(trade)

            if status == "TP1":
                tp1_wins.append(trade)

            elif status == "SL":
                sl_losses.append(trade)

    decided = len(tp1_wins) + len(sl_losses)

    win_rate = (
        len(tp1_wins) / decided * 100
        if decided else 0.0
    )

    realized_pnl = sum(
        trade_pnl(t) for t in closed_today
    )

    floating_pnl = sum(
        float(
            get_value(
                t,
                "floating_pnl",
                "unrealized_pnl",
                default=0
            ) or 0
        )
        for t in active
    )

    lines = [
        "📊 PK BOT V9 — DAILY REPORT",
        "━━━━━━━━━━━━━━━━━━━━",
        f"📅 Date: {today.strftime('%d-%m-%Y')}",
        f"🕒 Time: {now.strftime('%I:%M:%S %p')} BDT",
        "",
        "📈 TRADE SUMMARY",
        f"Total Trades: {len(trades)}",
        f"Active Trades: {len(active)}",
        f"Closed Today: {len(closed_today)}",
        "",
        "🎯 TP1 / SL RESULTS",
        f"TP1 Wins: {len(tp1_wins)}",
        f"SL Losses: {len(sl_losses)}",
        f"Win Rate: {win_rate:.2f}%",
        "",
        "💰 PNL SUMMARY",
        f"Realized PNL: {realized_pnl:+,.5f}",
        f"Floating PNL: {floating_pnl:+,.5f}",
        f"Total PNL: {realized_pnl + floating_pnl:+,.5f}",
        "",
        "📂 ACTIVE TRADES",
    ]

    if active:
        for trade in active:
            lines.append(
                f"• {trade.get('symbol', 'N/A')} | "
                f"{trade.get('timeframe', 'N/A')} | "
                f"{trade.get('direction', 'N/A')}"
            )

            lines.append(
                f"  Entry: {get_value(trade, 'entry', 'entry_reference', default='N/A')}"
            )

            lines.append(
                f"  SL: {trade.get('sl', 'N/A')} | "
                f"TP1: {trade.get('tp1', 'N/A')}"
            )

    else:
        lines.append("No active trades.")

    lines.extend([
        "",
        "📋 CLOSED TRADES TODAY"
    ])

    if closed_today:
        for trade in closed_today:
            lines.append(
                f"• {trade.get('symbol', 'N/A')} | "
                f"{trade.get('direction', 'N/A')} | "
                f"{trade_status(trade)} | "
                f"PNL: {trade_pnl(trade):+,.5f}"
            )
    else:
        lines.append("No closed trades today.")

    lines.extend([
        "",
        "━━━━━━━━━━━━━━━━━━━━",
        "PK BOT V9 | Automated Report",
        "Timezone: Asia/Dhaka (UTC+6)"
    ])

    return "\n".join(lines)


# ------------------------------------------------------------
# TELEGRAM DELIVERY
# ------------------------------------------------------------

def send_telegram_report(message, token=None, chat_id=None):
    token = token or TELEGRAM_BOT_TOKEN
    chat_id = chat_id or TELEGRAM_CHAT_ID

    if not token or not chat_id:
        return {
            "success": False,
            "error": "Telegram credentials missing"
        }

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    payload = {
        "chat_id": chat_id,
        "text": message,
        "disable_web_page_preview": True
    }

    try:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        with urllib.request.urlopen(
            request,
            timeout=30
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        return {
            "success": bool(result.get("ok")),
            "message_id": (
                result.get("result", {}).get("message_id")
            ),
            "error": result.get("description")
        }

    except Exception as exc:
        logger.exception("Daily report delivery failed")

        return {
            "success": False,
            "error": str(exc)
        }


# ------------------------------------------------------------
# REPORT SCHEDULER
# ------------------------------------------------------------

def should_send_daily_report(state, now=None):
    now = now or bd_now()

    last_date = (
        state.get("last_daily_report_date")
        or state.get("last_report_date")
    )

    return (
        now.hour == 0
        and now.minute < 5
        and last_date != now.date().isoformat()
    )


def run_daily_report(
    state=None,
    token=None,
    chat_id=None,
    now=None
):
    now = now or bd_now()

    state = state if state is not None else load_state()

    if not should_send_daily_report(state, now):
        return {
            "success": False,
            "sent": False,
            "reason": "Not scheduled or already sent"
        }

    message = build_daily_report(state, now)

    result = send_telegram_report(
        message,
        token=token,
        chat_id=chat_id
    )

    if result["success"]:
        report_date = now.date().isoformat()

        state["last_daily_report_date"] = report_date
        state["last_report_date"] = report_date

        return {
            "success": True,
            "sent": True,
            "report": message,
            "telegram": result
        }

    return {
        "success": False,
        "sent": False,
        "report": message,
        "telegram": result
    }


# ------------------------------------------------------------
# STANDALONE EXECUTION
# ------------------------------------------------------------

def main():
    state = load_state()

    result = run_daily_report(state)

    if result["sent"]:
        save_state(state)
        print("Daily report sent successfully.")

    else:
        print(
            "Daily report not sent:",
            result.get("reason")
            or result.get("telegram", {}).get("error")
        )


if __name__ == "__main__":
    main()
