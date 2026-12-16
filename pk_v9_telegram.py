
# ============================================================
# PK BOT V9 — TELEGRAM DELIVERY + PERSISTENT OUTBOX
# Compatible with pk_v9_main.py
# SIGNAL / RESULT / DAILY_REPORT
# ============================================================

import os
import time
import logging
import requests

from datetime import datetime, timezone, timedelta

from pk_v9_config import (
    ENABLE_TELEGRAM,
    TELEGRAM_BOT_TOKEN_ENV,
    TELEGRAM_CHAT_ID_ENV,
)

logger = logging.getLogger(__name__)

API_TIMEOUT = 30
MAX_RETRIES = 5
MAX_RETRY_DELAY = 1800


def utc_now():
    return datetime.now(timezone.utc)


def iso_now():
    return utc_now().isoformat()


def parse_time(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def get_telegram_config():
    token = os.getenv(TELEGRAM_BOT_TOKEN_ENV)
    chat_id = os.getenv(TELEGRAM_CHAT_ID_ENV)

    if not token or not chat_id:
        logger.error("Telegram credentials missing")
        return None, None

    return token, chat_id


def telegram_request(endpoint, data=None, files=None):
    if not ENABLE_TELEGRAM:
        return {"ok": False, "error": "Telegram disabled"}

    token, chat_id = get_telegram_config()
    if not token or not chat_id:
        return {"ok": False, "error": "Missing Telegram credentials"}

    payload = dict(data or {})
    payload["chat_id"] = chat_id

    url = f"https://api.telegram.org/bot{token}/{endpoint}"

    try:
        response = requests.post(
            url,
            data=payload,
            files=files,
            timeout=API_TIMEOUT
        )
        response.raise_for_status()
        result = response.json()

        if not result.get("ok"):
            logger.error("Telegram API rejected request: %s", result)

        return result

    except requests.RequestException as exc:
        logger.warning("Telegram request failed: %s", exc)
        return {"ok": False, "error": str(exc)}

    except ValueError as exc:
        logger.error("Telegram invalid JSON response: %s", exc)
        return {"ok": False, "error": str(exc)}


# ------------------------------------------------------------
# EVENT CREATION — MAIN ENGINE COMPATIBILITY
# ------------------------------------------------------------

def create_delivery_event(
    event_id,
    trade_id,
    event_type,
    message,
    chart_path=None
):
    return {
        "event_id": str(event_id),
        "trade_id": str(trade_id) if trade_id is not None else None,
        "event_type": str(event_type).upper(),
        "message": str(message or ""),
        "chart_path": chart_path,
        "status": "PENDING",
        "message_id": None,
        "attempts": 0,
        "created_at": iso_now(),
        "sent_at": None,
        "next_retry_at": None,
        "last_error": None,
    }


# ------------------------------------------------------------
# RETRY CONTROL
# ------------------------------------------------------------

def should_retry(event):
    if not isinstance(event, dict):
        return False

    status = str(event.get("status", "")).upper()

    if status in ("SENT", "SENDING"):
        return False

    if status == "FAILED":
        return False

    attempts = int(event.get("attempts", 0) or 0)

    if attempts >= MAX_RETRIES:
        event["status"] = "FAILED"
        return False

    next_retry = parse_time(event.get("next_retry_at"))

    if next_retry and utc_now() < next_retry:
        return False

    return status in ("PENDING", "RETRY", "")


def _schedule_retry(event, error):
    attempts = int(event.get("attempts", 0) or 0)

    delay = min(
        2 ** max(attempts - 1, 0) * 30,
        MAX_RETRY_DELAY
    )

    event["status"] = (
        "FAILED" if attempts >= MAX_RETRIES else "RETRY"
    )
    event["last_error"] = str(error)
    event["next_retry_at"] = (
        utc_now() + timedelta(seconds=delay)
    ).isoformat()


# ------------------------------------------------------------
# SEND EVENT
# ------------------------------------------------------------

def deliver_event(event):
    if not isinstance(event, dict):
        return {"success": False, "error": "Invalid event"}

    if not should_retry(event):
        return {
            "success": False,
            "error": "Event is not eligible for delivery",
            "status": event.get("status")
        }

    event["status"] = "SENDING"
    event["attempts"] = int(event.get("attempts", 0) or 0) + 1

    message = str(event.get("message", ""))
    chart_path = event.get("chart_path")
    event_type = str(event.get("event_type", "")).upper()

    try:
        result = None

        if chart_path and os.path.isfile(str(chart_path)):
            with open(chart_path, "rb") as photo:
                result = telegram_request(
                    "sendPhoto",
                    data={
                        "caption": message[:1024],
                        "parse_mode": "HTML",
                    },
                    files={
                        "photo": (
                            os.path.basename(str(chart_path)),
                            photo,
                            "image/png"
                        )
                    }
                )

        else:
            result = telegram_request(
                "sendMessage",
                data={
                    "text": message,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                }
            )

        if result and result.get("ok"):
            message_data = result.get("result", {})

            event["status"] = "SENT"
            event["message_id"] = message_data.get("message_id")
            event["sent_at"] = iso_now()
            event["next_retry_at"] = None
            event["last_error"] = None

            logger.info(
                "Telegram event delivered: %s (%s)",
                event.get("event_id"),
                event_type
            )

            return {
                "success": True,
                "status": "SENT",
                "message_id": event["message_id"]
            }

        error = (
            result.get("error")
            or result.get("description")
            or "Telegram delivery failed"
        ) if result else "Empty Telegram response"

        _schedule_retry(event, error)

        return {
            "success": False,
            "status": event["status"],
            "error": str(error)
        }

    except Exception as exc:
        logger.exception("Telegram event delivery exception")
        _schedule_retry(event, exc)

        return {
            "success": False,
            "status": event["status"],
            "error": str(exc)
        }


# ------------------------------------------------------------
# UPDATE TRADE DELIVERY STATUS
# ------------------------------------------------------------

def update_trade_delivery(trade, event):
    if not isinstance(trade, dict) or not isinstance(event, dict):
        return trade

    event_type = str(event.get("event_type", "")).upper()
    status = str(event.get("status", "")).upper()

    prefix = {
        "SIGNAL": "signal",
        "RESULT": "result",
        "DAILY_REPORT": "daily_report",
    }.get(event_type, "telegram")

    trade[f"{prefix}_delivery_status"] = status
    trade[f"{prefix}_message_id"] = event.get("message_id")
    trade[f"{prefix}_event_id"] = event.get("event_id")

    if status == "SENT":
        trade[f"{prefix}_sent_at"] = event.get("sent_at")

    if event.get("last_error"):
        trade[f"{prefix}_last_error"] = event.get("last_error")

    return trade


# ------------------------------------------------------------
# LEGACY DIRECT SEND FUNCTIONS
# ------------------------------------------------------------

def format_signal_message(signal):
    direction = str(signal.get("direction", "")).upper()

    if direction not in ("BUY", "SELL"):
        raise ValueError("Invalid signal direction")

    entry = signal.get("entry", signal.get("entry_reference"))
    sl = signal.get("sl")
    tp1 = signal.get("tp1", signal.get("take_profit"))

    if entry is None or sl is None or tp1 is None:
        raise ValueError("Incomplete trade information")

    emoji = "🟢" if direction == "BUY" else "🔴"

    message = (
        f"{emoji} <b>PK BOT V9 SIGNAL</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Market:</b> {signal.get('symbol', 'UNKNOWN')}\n"
        f"⏱ <b>Timeframe:</b> {signal.get('timeframe', 'UNKNOWN')}\n"
        f"📌 <b>Direction:</b> {direction}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🎯 <b>Entry:</b> {float(entry):.8f}\n"
        f"🛑 <b>Stop Loss:</b> {float(sl):.8f}\n"
        f"🏁 <b>TP1:</b> {float(tp1):.8f}\n"
        f"📐 <b>Risk/Reward:</b> 1:3\n"
    )

    rvi = signal.get("rvi_main")
    if rvi is not None:
        message += f"📈 <b>RVI Main:</b> {float(rvi):.6f}\n"

    message += (
        "━━━━━━━━━━━━━━━━━━\n"
        "⚙️ <b>System:</b> PK BOT V9\n"
        "🔒 <b>Status:</b> Closed Candle Confirmed"
    )

    return message


def send_telegram_message(message):
    result = telegram_request(
        "sendMessage",
        data={
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
    )
    return bool(result.get("ok"))


def send_signal(signal):
    try:
        return send_telegram_message(format_signal_message(signal))
    except Exception:
        logger.exception("Signal sending failed")
        return False


def send_telegram_photo(image, caption=None):
    if image is None:
        return False

    try:
        if isinstance(image, (str, os.PathLike)):
            with open(image, "rb") as photo:
                result = telegram_request(
                    "sendPhoto",
                    data={
                        "caption": caption or "",
                        "parse_mode": "HTML",
                    },
                    files={
                        "photo": (
                            os.path.basename(str(image)),
                            photo,
                            "image/png"
                        )
                    }
                )
        else:
            if hasattr(image, "seek"):
                image.seek(0)

            result = telegram_request(
                "sendPhoto",
                data={
                    "caption": caption or "",
                    "parse_mode": "HTML",
                },
                files={
                    "photo": ("pk_v9_chart.png", image, "image/png")
                }
            )

        return bool(result.get("ok"))

    except Exception:
        logger.exception("Chart delivery error")
        return False


def send_signal_with_chart(signal, chart_buffer):
    try:
        message = format_signal_message(signal)

        if chart_buffer is None:
            return send_telegram_message(message)

        return send_telegram_photo(chart_buffer, caption=message)

    except Exception:
        logger.exception("Signal and chart delivery failed")
        return False


def check_telegram_connection():
    result = telegram_request("getMe")
    return bool(result.get("ok"))


send_message = send_telegram_message
send_photo = send_telegram_photo
send_trade_signal = send_signal
send_chart_signal = send_signal_with_chart
