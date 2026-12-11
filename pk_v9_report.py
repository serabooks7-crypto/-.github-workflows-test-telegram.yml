
"""
PK BOT V9 - Daily Performance Report
"""

from datetime import datetime
from zoneinfo import ZoneInfo


def generate_daily_report(trades):

    tz = ZoneInfo("Asia/Dhaka")
    now = datetime.now(tz)

    total = len(trades)

    wins = sum(
        1 for t in trades
        if t.get("status") == "TP_HIT"
    )

    losses = sum(
        1 for t in trades
        if t.get("status") == "SL_HIT"
    )

    active = sum(
        1 for t in trades
        if t.get("status") == "ACTIVE"
    )

    ambiguous = sum(
        1 for t in trades
        if t.get("status") == "AMBIGUOUS"
    )

    completed = wins + losses

    win_rate = (
        wins / completed * 100
        if completed else 0
    )

    net_r = (wins * 4) - losses

    report = (
        "PK BOT V9 - DAILY REPORT\n"
        "========================\n"
        f"Date: {now.strftime('%d-%m-%Y')}\n"
        f"Time: {now.strftime('%I:%M %p')}\n\n"
        f"Total Signals: {total}\n"
        f"BUY: {sum(1 for t in trades if t.get('direction') == 'BUY')}\n"
        f"SELL: {sum(1 for t in trades if t.get('direction') == 'SELL')}\n\n"
        f"TP Hit: {wins}\n"
        f"SL Hit: {losses}\n"
        f"Active: {active}\n"
        f"Ambiguous: {ambiguous}\n\n"
        f"Win Rate: {win_rate:.2f}%\n"
        f"Net R: {net_r:+.1f}R\n"
        "========================"
    )

    return report


def send_daily_report(trades, telegram_sender):

    report = generate_daily_report(trades)

    telegram_sender(report)

    return report
