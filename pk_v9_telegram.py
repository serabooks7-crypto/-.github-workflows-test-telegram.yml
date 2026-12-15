
# ============================================================
# PK BOT V9 — TELEGRAM DELIVERY
# ============================================================

import os
import time
import logging
import requests

from pk_v9_config import (
    ENABLE_TELEGRAM,
    TELEGRAM_BOT_TOKEN_ENV,
    TELEGRAM_CHAT_ID_ENV,
)

logger = logging.getLogger(__name__)

API_TIMEOUT = 30
MAX_RETRIES = 3


# ------------------------------------------------------------
# TELEGRAM CONFIGURATION
# ------------------------------------------------------------

def get_telegram_config():

    token = os.getenv(TELEGRAM_BOT_TOKEN_ENV)
    chat_id = os.getenv(TELEGRAM_CHAT_ID_ENV)

    if not token or not chat_id:
        logger.error("Telegram credentials missing")
        return None, None

    return token, chat_id


# ------------------------------------------------------------
# API REQUEST
# ------------------------------------------------------------

def telegram_request(
    endpoint,
    data=None,
    files=None
):

    if not ENABLE_TELEGRAM:
        return {
            "ok": False,
            "error": "Telegram disabled"
        }

    token, chat_id = get_telegram_config()

    if not token or not chat_id:
        return {
            "ok": False,
            "error": "Missing Telegram credentials"
        }

    url = (
        f"https://api.telegram.org/bot{token}/{endpoint}"
    )

    if data is None:
        data = {}

    data["chat_id"] = chat_id

    for attempt in range(MAX_RETRIES):

        try:

            response = requests.post(
                url,
                data=data,
                files=files,
                timeout=API_TIMEOUT
            )

            response.raise_for_status()

            result = response.json()

            if result.get("ok"):
                return result

            logger.error(
                "Telegram API error: %s",
                result
            )

            return result

        except requests.RequestException as error:

            logger.warning(
                "Telegram attempt %s failed: %s",
                attempt + 1,
                error
            )

            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)

        except ValueError as error:

            logger.error(
                "Telegram invalid response: %s",
                error
            )

            return {
                "ok": False,
                "error": str(error)
            }

    return {
        "ok": False,
        "error": "Telegram delivery failed after retries"
    }


# ------------------------------------------------------------
# MESSAGE FORMATTER
# ------------------------------------------------------------

def format_signal_message(signal):

    direction = str(
        signal.get("direction", "")
    ).upper()

    symbol = signal.get("symbol", "UNKNOWN")
    timeframe = signal.get("timeframe", "UNKNOWN")

    entry = signal.get(
        "entry",
        signal.get("entry_reference")
    )

    sl = signal.get("sl")
    tp1 = signal.get("tp1")

    rvi = signal.get("rvi_main")

    if direction not in ("BUY", "SELL"):
        raise ValueError("Invalid signal direction")

    if entry is None or sl is None or tp1 is None:
        raise ValueError("Incomplete trade information")

    emoji = "🟢" if direction == "BUY" else "🔴"

    message = (
        f"{emoji} <b>PK BOT V9 SIGNAL</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Market:</b> {symbol}\n"
        f"⏱ <b>Timeframe:</b> {timeframe}\n"
        f"📌 <b>Direction:</b> {direction}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🎯 <b>Entry:</b> {float(entry):.8f}\n"
        f"🛑 <b>Stop Loss:</b> {float(sl):.8f}\n"
        f"🏁 <b>TP1:</b> {float(tp1):.8f}\n"
        f"📐 <b>Risk/Reward:</b> 1:3\n"
    )

    if rvi is not None:
        message += (
            f"📈 <b>RVI Main:</b> {float(rvi):.6f}\n"
        )

    message += (
        f"━━━━━━━━━━━━━━━━━━\n"
        f"⚙️ <b>System:</b> PK BOT V9\n"
        f"🔒 <b>Status:</b> Closed Candle Confirmed"
    )

    return message


# ------------------------------------------------------------
# SEND TEXT MESSAGE
# ------------------------------------------------------------

def send_telegram_message(message):

    result = telegram_request(
        "sendMessage",
        data={
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
    )

    if result.get("ok"):
        logger.info("Telegram message delivered")
        return True

    logger.error(
        "Telegram message delivery failed: %s",
        result.get("error", result)
    )

    return False


# ------------------------------------------------------------
# SEND SIGNAL
# ------------------------------------------------------------

def send_signal(signal):

    try:

        message = format_signal_message(signal)

        return send_telegram_message(message)

    except Exception:

        logger.exception("Signal sending failed")

        return False


# ------------------------------------------------------------
# SEND CHART
# ------------------------------------------------------------

def send_telegram_photo(
    image,
    caption=None
):

    if image is None:
        logger.error("Chart image is empty")
        return False

    try:

        if hasattr(image, "seek"):
            image.seek(0)

        result = telegram_request(
            "sendPhoto",
            data={
                "caption": caption or "",
                "parse_mode": "HTML",
            },
            files={
                "photo": (
                    "pk_v9_chart.png",
                    image,
                    "image/png"
                )
            }
        )

        if result.get("ok"):
            logger.info("Telegram chart delivered")
            return True

        logger.error(
            "Telegram chart delivery failed: %s",
            result
        )

        return False

    except Exception:

        logger.exception("Chart delivery error")

        return False


# ------------------------------------------------------------
# SEND SIGNAL + CHART
# ------------------------------------------------------------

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

        logger.exception(
            "Signal and chart delivery failed"
        )

        return False


# ------------------------------------------------------------
# DELIVERY STATUS
# ------------------------------------------------------------

def check_telegram_connection():

    result = telegram_request("getMe")

    if result.get("ok"):

        logger.info("Telegram bot connection successful")
        return True

    logger.error("Telegram bot connection unsuccessful")

    return False


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

send_message = send_telegram_message
send_photo = send_telegram_photo
send_trade_signal = send_signal
send_chart_signal = send_signal_with_chart
