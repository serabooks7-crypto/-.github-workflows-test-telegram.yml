
"""
PK BOT V9 - Telegram Integration
Uses existing V6.4 GitHub Secrets.
"""

import os
import requests


TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

BASE_URL = f"https://api.telegram.org/bot{TOKEN}"


def send_message(message):

    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram secrets missing")

    response = requests.post(
        f"{BASE_URL}/sendMessage",
        data={
            "chat_id": CHAT_ID,
            "text": message,
            "disable_web_page_preview": True
        },
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(str(result))

    return True


def send_photo(image_path, caption):

    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram secrets missing")

    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)

    with open(image_path, "rb") as photo:

        response = requests.post(
            f"{BASE_URL}/sendPhoto",
            data={
                "chat_id": CHAT_ID,
                "caption": caption
            },
            files={"photo": photo},
            timeout=45
        )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(str(result))

    return True


def send_signal(trade, chart_path=None):

    message = (
        f"PK BOT V9\n"
        f"{trade['direction']} | {trade['symbol']}\n"
        f"Timeframe: {trade['timeframe']}\n"
        f"Entry: {trade['entry']}\n"
        f"Stop Loss: {trade['stop_loss']}\n"
        f"Take Profit: {trade['take_profit']}\n"
        f"Risk Reward: 1:4\n"
        f"Status: {trade.get('status', 'ACTIVE')}"
    )

    if chart_path and os.path.isfile(chart_path):
        return send_photo(chart_path, message)

    return send_message(message)


def send_result(trade):

    message = (
        f"PK BOT V9 RESULT\n"
        f"Pair: {trade['symbol']}\n"
        f"Timeframe: {trade['timeframe']}\n"
        f"Direction: {trade['direction']}\n"
        f"Result: {trade['status']}\n"
        f"Entry: {trade['entry']}\n"
        f"SL: {trade['stop_loss']}\n"
        f"TP: {trade['take_profit']}"
    )

    return send_message(message)
