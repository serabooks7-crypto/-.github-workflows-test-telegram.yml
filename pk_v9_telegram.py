
import os
import time
import requests
from datetime import datetime
from zoneinfo import ZoneInfo


# =====================================================
# PK BOT V9 - TELEGRAM DELIVERY ENGINE
# =====================================================

BD_TZ = ZoneInfo("Asia/Dhaka")

API_TIMEOUT = 25
MAX_RETRIES = 5

RETRY_BASE_SECONDS = 30

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


# =====================================================
# 1. TIME
# =====================================================

def current_time():

    return datetime.now(BD_TZ).isoformat()


# =====================================================
# 2. TELEGRAM API
# =====================================================

def telegram_request(method, payload, photo=None):

    if not TOKEN or not CHAT_ID:

        return {
            "success": False,
            "error": "Telegram credentials missing"
        }

    if photo and os.path.isfile(photo):

        url = (
            f"https://api.telegram.org/"
            f"bot{TOKEN}/sendPhoto"
        )

        try:

            with open(photo, "rb") as image_file:

                response = requests.post(
                    url,
                    data=payload,
                    files={
                        "photo": image_file
                    },
                    timeout=API_TIMEOUT
                )

        except Exception as error:

            return {
                "success": False,
                "error": str(error)
            }

    else:

        url = (
            f"https://api.telegram.org/"
            f"bot{TOKEN}/sendMessage"
        )

        try:

            response = requests.post(
                url,
                json=payload,
                timeout=API_TIMEOUT
            )

        except Exception as error:

            return {
                "success": False,
                "error": str(error)
            }

    try:

        result = response.json()

    except Exception:

        return {
            "success": False,
            "error": (
                f"Invalid Telegram response: "
                f"HTTP {response.status_code}"
            )
        }

    if (
        response.status_code == 200
        and result.get("ok") is True
    ):

        message = result.get(
            "result",
            {}
        )

        return {
            "success": True,
            "message_id": message.get("message_id"),
            "chat_id": message.get("chat", {}).get("id"),
            "sent_at": current_time()
        }

    return {
        "success": False,
        "error": result.get(
            "description",
            f"HTTP {response.status_code}"
        )
    }


# =====================================================
# 3. SEND SIGNAL
# =====================================================

def send_signal(message, chart_path=None):

    payload = {
        "chat_id": CHAT_ID,
        "caption": message,
        "parse_mode": "HTML"
    }

    if chart_path and os.path.isfile(chart_path):

        result = telegram_request(
            "sendPhoto",
            payload,
            photo=chart_path
        )

    else:

        payload["text"] = message

        payload.pop("caption", None)

        result = telegram_request(
            "sendMessage",
            payload
        )

    return result


# =====================================================
# 4. SEND RESULT
# =====================================================

def send_result(message):

    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }

    return telegram_request(
        "sendMessage",
        payload
    )


# =====================================================
# 5. SEND DAILY REPORT
# =====================================================

def send_daily_report(message):

    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }

    return telegram_request(
        "sendMessage",
        payload
    )


# =====================================================
# 6. DELIVERY STATUS
# =====================================================

def delivery_status(result):

    if result.get("success"):

        return {
            "status": "SENT",
            "message_id": result.get("message_id"),
            "sent_at": result.get("sent_at"),
            "error": None
        }

    return {
        "status": "FAILED",
        "message_id": None,
        "sent_at": None,
        "error": result.get("error")
    }


# =====================================================
# 7. RETRY DELAY
# =====================================================

def retry_delay(attempt):

    delay = (
        RETRY_BASE_SECONDS *
        (2 ** max(0, attempt - 1))
    )

    return min(delay, 1800)


# =====================================================
# 8. CREATE DELIVERY EVENT
# =====================================================

def create_delivery_event(
    event_id,
    trade_id,
    event_type,
    message,
    chart_path=None
):

    return {
        "event_id": str(event_id),
        "trade_id": str(trade_id),
        "event_type": str(event_type),

        "message": str(message),
        "chart_path": chart_path,

        "status": "PENDING",
        "message_id": None,

        "attempts": 0,
        "created_at": current_time(),
        "sent_at": None,
        "next_retry_at": None,

        "last_error": None
    }


# =====================================================
# 9. SEND OUTBOX EVENT
# =====================================================

def deliver_event(event):

    event["attempts"] = (
        int(event.get("attempts", 0)) + 1
    )

    event["status"] = "SENDING"

    if event.get("event_type") == "SIGNAL":

        result = send_signal(
            event["message"],
            event.get("chart_path")
        )

    elif event.get("event_type") == "RESULT":

        result = send_result(
            event["message"]
        )

    elif event.get("event_type") == "DAILY_REPORT":

        result = send_daily_report(
            event["message"]
        )

    else:

        result = {
            "success": False,
            "error": "Unknown event type"
        }

    if result.get("success"):

        event["status"] = "SENT"

        event["message_id"] = result.get(
            "message_id"
        )

        event["sent_at"] = result.get(
            "sent_at"
        )

        event["last_error"] = None

        event["next_retry_at"] = None

    else:

        event["status"] = "FAILED"

        event["last_error"] = result.get(
            "error"
        )

        event["next_retry_at"] = (
            time.time() +
            retry_delay(event["attempts"])
        )

    return event


# =====================================================
# 10. RETRY ELIGIBILITY
# =====================================================

def should_retry(event):

    if event.get("status") == "SENT":
        return False

    if int(event.get("attempts", 0)) >= MAX_RETRIES:
        return False

    next_retry = event.get("next_retry_at")

    if next_retry is None:
        return True

    return time.time() >= float(next_retry)


# =====================================================
# 11. TRADE DELIVERY STATUS UPDATE
# =====================================================

def update_trade_delivery(trade, event):

    event_type = event.get("event_type")

    status = event.get("status")

    if event_type == "SIGNAL":

        trade["telegram_delivery_status"] = status

        trade["telegram_message_id"] = (
            event.get("message_id")
        )

        trade["telegram_delivery_error"] = (
            event.get("last_error")
        )

    elif event_type == "RESULT":

        trade["result_delivery_status"] = status

        trade["result_message_id"] = (
            event.get("message_id")
        )

        trade["result_delivery_error"] = (
            event.get("last_error")
        )

    trade["last_delivery_update"] = current_time()

    return trade
