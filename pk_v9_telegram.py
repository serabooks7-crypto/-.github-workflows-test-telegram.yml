
"""
PK BOT V9 - Telegram Integration
Supports text and TradingView-style chart images.
"""

import os
import requests

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

BASE_URL = f"https://api.telegram.org/bot{TOKEN}"


def _check_secrets():
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram secrets missing")


def send_message(message):
    _check_secrets()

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
    _check_secrets()

    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(str(image_path))

    with open(image_path, "rb") as photo:
        response = requests.post(
            f"{BASE_URL}/sendPhoto",
            data={
                "chat_id": CHAT_ID,
                "caption": caption[:1024]
            },
            files={"photo": photo},
            timeout=60
        )

    response.raise_for_status()
    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(str(result))

    return True


def send_signal(trade, chart_path=None):
    direction = trade["direction"]

    message = (
        "PK BOT V9\n\n"
        f"Market: {trade['symbol']}\n"
        f"Timeframe: {trade['timeframe']}\n"
        f"Signal: {direction}\n\n"
        f"Entry: {float(trade['entry']):.5f}\n"
        f"Stop Loss: {float(trade['sl']):.5f}\n"
        f"Take Profit: {float(trade['tp']):.5f}\n"
        "Risk:Reward: 1:3\n\n"
        f"RVI Main: {float(trade['rvi_main']):.4f}\n"
        f"RVI Signal: {float(trade['rvi_signal']):.4f}\n"
        "RVI Zone Source: Signal Line\n"
        f"SL Method: Confirmed Swing "
        f"{'Low' if direction == 'BUY' else 'High'}\n"
        f"Candle (BST): {trade['signal_time']}\n\n"
        "Chart Drawings (Visual Only):\n"
        "Classic OB | Shadow OB | EQH/EQL\n"
        "Liquidity Sweep | Trendlines\n\n"
        "Drawing does NOT affect entry logic."
    )

    if chart_path and os.path.isfile(chart_path):
        try:
            return send_photo(chart_path, message)
        except Exception as error:
            print("PHOTO SEND ERROR:", str(error))
            print("FALLBACK: Sending text signal")

    return send_message(message)


def send_result(trade):
    message = (
        "PK BOT V9 RESULT\n"
        f"Pair: {trade['symbol']}\n"
        f"Timeframe: {trade['timeframe']}\n"
        f"Direction: {trade['direction']}\n"
        f"Result: {trade['status']}\n"
        f"Entry: {trade['entry']}\n"
        f"SL: {trade.get('sl', trade.get('stop_loss'))}\n"
        f"TP: {trade.get('tp', trade.get('take_profit'))}"
    )

    return send_message(message)
