
# ============================================================
# PK BOT V9 — TELEGRAM DELIVERY ENGINE
# Persistent Outbox | Confirmation | Unlimited Retry
# SIGNAL / RESULT / DAILY_REPORT
# ============================================================

import os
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

# Retry never permanently stops.
RETRY_ALERT_AFTER = 5
MAX_RETRY_DELAY = 1800
BASE_RETRY_DELAY = 30


# ============================================================
# TIME UTILITIES
# ============================================================

def utc_now():
    return datetime.now(timezone.utc)


def iso_now():
    return utc_now().isoformat()


def parse_time(value):

    if not value:
        return None

    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(timezone.utc)

    except (ValueError, TypeError):
        return None


# ============================================================
# TELEGRAM CONFIGURATION
# ============================================================

def get_telegram_config():

    token = os.getenv(TELEGRAM_BOT_TOKEN_ENV)
    chat_id = os.getenv(TELEGRAM_CHAT_ID_ENV)

    if not token:
        logger.error("TELEGRAM TOKEN MISSING")
        return None, None

    if not chat_id:
        logger.error("TELEGRAM CHAT ID MISSING")
        return None, None

    return token.strip(), chat_id.strip()


# ============================================================
# TELEGRAM API REQUEST
# ============================================================

def telegram_request(endpoint, data=None, files=None):

    if not ENABLE_TELEGRAM:
        return {
            "ok": False,
            "description": "Telegram disabled"
        }

    token, chat_id = get_telegram_config()

    if not token or not chat_id:
        return {
            "ok": False,
            "description": "Missing Telegram credentials"
        }

    payload = dict(data or {})

    if endpoint != "getMe":
        payload["chat_id"] = chat_id

    url = (
        f"https://api.telegram.org/"
        f"bot{token}/{endpoint}"
    )

    try:

        response = requests.post(
            url,
            data=payload,
            files=files,
            timeout=API_TIMEOUT
        )

        try:
            result = response.json()

        except ValueError:
            return {
                "ok": False,
                "description": "Invalid Telegram JSON response",
                "http_status": response.status_code,
                "response_text": response.text[:1000]
            }

        if not isinstance(result, dict):
            return {
                "ok": False,
                "description": "Invalid Telegram response structure",
                "http_status": response.status_code
            }

        result["http_status"] = response.status_code

        if response.status_code >= 400:
            result["ok"] = False

        if result.get("ok") is not True:
            logger.error(
                "Telegram API ERROR: %s",
                result.get("description", result)
            )

        return result

    except requests.Timeout as exc:

        logger.warning("Telegram TIMEOUT: %s", exc)

        return {
            "ok": False,
            "description": f"Telegram timeout: {exc}",
            "error_type": "TIMEOUT"
        }

    except requests.ConnectionError as exc:

        logger.warning("Telegram CONNECTION ERROR: %s", exc)

        return {
            "ok": False,
            "description": f"Connection error: {exc}",
            "error_type": "CONNECTION"
        }

    except requests.RequestException as exc:

        logger.exception("Telegram REQUEST ERROR")

        return {
            "ok": False,
            "description": str(exc),
            "error_type": "REQUEST"
        }

    except Exception as exc:

        logger.exception("Unexpected Telegram API error")

        return {
            "ok": False,
            "description": str(exc),
            "error_type": "UNKNOWN"
        }


# ============================================================
# EVENT CREATION
# ============================================================

def create_delivery_event(
    event_id,
    trade_id,
    event_type,
    message,
    chart_path=None
):

    return {
        "event_id": str(event_id),

        "trade_id": (
            str(trade_id)
            if trade_id is not None
            else None
        ),

        "event_type": str(event_type).upper(),

        "message": str(message or ""),

        "chart_path": chart_path,

        "status": "PENDING",

        "message_id": None,

        "attempts": 0,

        "created_at": iso_now(),

        "last_attempt_at": None,

        "sent_at": None,

        "next_retry_at": None,

        "last_error": None,

        "last_http_status": None,

        "last_response": None
    }


# ============================================================
# RETRY CONTROL
# ============================================================

def should_retry(event):

    if not isinstance(event, dict):
        return False

    status = str(
        event.get("status", "")
    ).upper()

    # Confirmed events must never be resent.
    if status == "SENT":
        return False

    next_retry = parse_time(
        event.get("next_retry_at")
    )

    if next_retry and utc_now() < next_retry:
        return False

    # Recover old FAILED and interrupted SENDING events.
    if status in ("FAILED", "SENDING"):
        logger.warning(
            "RECOVERING DELIVERY EVENT: %s | OLD STATUS: %s",
            event.get("event_id"),
            status
        )

        event["status"] = "RETRY"

        if status == "SENDING":
            event["last_error"] = (
                "Recovered interrupted delivery attempt"
            )

    return event.get("status") in (
        "PENDING",
        "RETRY",
        "FAILED",
        "SENDING",
        ""
    )


def _schedule_retry(event, error):

    attempts = int(
        event.get("attempts", 0) or 0
    )

    exponent = min(
        max(attempts - 1, 0),
        10
    )

    delay = min(
        BASE_RETRY_DELAY * (2 ** exponent),
        MAX_RETRY_DELAY
    )

    # IMPORTANT:
    # Never permanently mark an event FAILED.
    event["status"] = "RETRY"

    event["next_retry_at"] = (
        utc_now() + timedelta(seconds=delay)
    ).isoformat()

    event["last_error"] = str(error)

    logger.warning(
        "EVENT RETRY SCHEDULED | ID=%s | ATTEMPTS=%s | "
        "NEXT=%s | ERROR=%s",
        event.get("event_id"),
        attempts,
        event.get("next_retry_at"),
        error
    )

    if attempts >= RETRY_ALERT_AFTER:
        logger.error(
            "DELIVERY STILL FAILING AFTER %s ATTEMPTS: %s",
            attempts,
            event.get("event_id")
        )


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def _extract_message_id(result):

    if not isinstance(result, dict):
        return None

    if result.get("ok") is not True:
        return None

    message_data = result.get("result")

    if not isinstance(message_data, dict):
        return None

    message_id = message_data.get("message_id")

    if message_id is None:
        return None

    return message_id


def _get_api_error(result):

    if not isinstance(result, dict):
        return "Invalid Telegram API response"

    return str(
        result.get("description")
        or result.get("error")
        or "Telegram delivery not confirmed"
    )


# ============================================================
# MAIN DELIVERY ENGINE
# ============================================================

def deliver_event(event):

    if not isinstance(event, dict):
        return {
            "success": False,
            "status": "INVALID",
            "error": "Invalid event"
        }

    if not should_retry(event):
        return {
            "success": False,
            "status": event.get("status"),
            "message_id": event.get("message_id"),
            "error": "Event is not eligible for delivery"
        }

    event["status"] = "SENDING"

    event["attempts"] = (
        int(event.get("attempts", 0) or 0) + 1
    )

    event["last_attempt_at"] = iso_now()

    message = str(
        event.get("message", "")
    )

    chart_path = event.get("chart_path")

    event_type = str(
        event.get("event_type", "")
    ).upper()

    try:

        # ----------------------------------------------------
        # PHOTO DELIVERY
        # ----------------------------------------------------

        if chart_path and os.path.isfile(str(chart_path)):

            with open(chart_path, "rb") as photo:

                result = telegram_request(
                    "sendPhoto",

                    data={
                        "caption": message[:1024],
                        "parse_mode": "HTML"
                    },

                    files={
                        "photo": (
                            os.path.basename(str(chart_path)),
                            photo,
                            "image/png"
                        )
                    }
                )

        # ----------------------------------------------------
        # TEXT DELIVERY
        # ----------------------------------------------------

        else:

            result = telegram_request(
                "sendMessage",

                data={
                    "text": message,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True
                }
            )

        # ----------------------------------------------------
        # SAVE API RESPONSE
        # ----------------------------------------------------

        event["last_http_status"] = (
            result.get("http_status")
            if isinstance(result, dict)
            else None
        )

        event["last_response"] = (
            {
                "ok": result.get("ok"),
                "http_status": result.get("http_status"),
                "description": result.get("description")
            }
            if isinstance(result, dict)
            else None
        )

        # ----------------------------------------------------
        # CONFIRM DELIVERY
        # ----------------------------------------------------

        message_id = _extract_message_id(result)

        if message_id is not None:

            event["status"] = "SENT"

            event["message_id"] = message_id

            event["sent_at"] = iso_now()

            event["next_retry_at"] = None

            event["last_error"] = None

            logger.info(
                "TELEGRAM DELIVERY CONFIRMED | "
                "EVENT=%s | TYPE=%s | MESSAGE_ID=%s",
                event.get("event_id"),
                event_type,
                message_id
            )

            return {
                "success": True,
                "status": "SENT",
                "event_id": event.get("event_id"),
                "event_type": event_type,
                "message_id": message_id,
                "sent_at": event["sent_at"],
                "attempts": event["attempts"]
            }

        # ----------------------------------------------------
        # DELIVERY NOT CONFIRMED
        # ----------------------------------------------------

        error = _get_api_error(result)

        if (
            isinstance(result, dict)
            and result.get("ok") is True
        ):

            error = (
                "Telegram returned ok=True but no valid "
                "message_id. Delivery cannot be confirmed."
            )

        _schedule_retry(event, error)

        logger.error(
            "TELEGRAM DELIVERY NOT CONFIRMED | "
            "EVENT=%s | TYPE=%s | ERROR=%s",
            event.get("event_id"),
            event_type,
            error
        )

        return {
            "success": False,
            "status": "RETRY",
            "event_id": event.get("event_id"),
            "error": error,
            "attempts": event["attempts"],
            "next_retry_at": event.get("next_retry_at")
        }

    except Exception as exc:

        logger.exception("TELEGRAM DELIVERY EXCEPTION")

        _schedule_retry(event, str(exc))

        return {
            "success": False,
            "status": "RETRY",
            "event_id": event.get("event_id"),
            "error": str(exc),
            "attempts": event["attempts"],
            "next_retry_at": event.get("next_retry_at")
        }


# ============================================================
# TRADE DELIVERY STATUS UPDATE
# ============================================================

def update_trade_delivery(trade, event):

    if not isinstance(trade, dict):
        return trade

    if not isinstance(event, dict):
        return trade

    event_type = str(
        event.get("event_type", "")
    ).upper()

    status = str(
        event.get("status", "")
    ).upper()

    prefix = {
        "SIGNAL": "signal",
        "RESULT": "result",
        "DAILY_REPORT": "daily_report"
    }.get(event_type, "telegram")

    trade[f"{prefix}_delivery_status"] = status

    trade[f"{prefix}_message_id"] = (
        event.get("message_id")
    )

    trade[f"{prefix}_event_id"] = (
        event.get("event_id")
    )

    if status == "SENT":

        trade[f"{prefix}_sent_at"] = (
            event.get("sent_at")
        )

        trade.pop(
            f"{prefix}_last_error",
            None
        )

    elif event.get("last_error"):

        trade[f"{prefix}_last_error"] = (
            event.get("last_error")
        )

    return trade


# ============================================================
# LEGACY DIRECT SEND FUNCTIONS
# ============================================================

def format_signal_message(signal):

    direction = str(
        signal.get("direction", "")
    ).upper()

    if direction not in ("BUY", "SELL"):
        raise ValueError("Invalid signal direction")

    entry = signal.get(
        "entry",
        signal.get("entry_reference")
    )

    sl = signal.get("sl")

    tp1 = signal.get(
        "tp1",
        signal.get("take_profit")
    )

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
        message += (
            f"📈 <b>RVI Main:</b> {float(rvi):.6f}\n"
        )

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
            "text": str(message),
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }
    )

    return _extract_message_id(result) is not None


def send_signal(signal):

    try:
        message = format_signal_message(signal)
        return send_telegram_message(message)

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
                        "caption": (caption or "")[:1024],
                        "parse_mode": "HTML"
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
                    "caption": (caption or "")[:1024],
                    "parse_mode": "HTML"
                },

                files={
                    "photo": (
                        "pk_v9_chart.png",
                        image,
                        "image/png"
                    )
                }
            )

        return _extract_message_id(result) is not None

    except Exception:
        logger.exception("Chart delivery error")
        return False


def send_signal_with_chart(signal, chart_buffer):

    try:

        message = format_signal_message(signal)

        if chart_buffer is None:
            return send_telegram_message(message)

        return send_telegram_photo(
            chart_buffer,
            caption=message
        )

    except Exception:
        logger.exception("Signal and chart delivery failed")
        return False


# ============================================================
# TELEGRAM CONNECTION CHECK
# ============================================================

def check_telegram_connection():

    result = telegram_request("getMe")

    return (
        isinstance(result, dict)
        and result.get("ok") is True
        and isinstance(result.get("result"), dict)
        and bool(result["result"].get("id"))
    )


# ============================================================
# BACKWARD COMPATIBILITY
# ============================================================

send_message = send_telegram_message
send_photo = send_telegram_photo
send_trade_signal = send_signal
send_chart_signal = send_signal_with_chart

# ============================================================
# END PK BOT V9 TELEGRAM MODULE
# ============================================================
