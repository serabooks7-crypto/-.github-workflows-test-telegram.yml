
from datetime import datetime
from zoneinfo import ZoneInfo


TZ = ZoneInfo("Asia/Dhaka")


def build_daily_report(state, now=None):

    if now is None:
        now = datetime.now(TZ)

    trades = state.get("trades", [])

    total = len(trades)
    active = 0
    wins = 0
    losses = 0
    ambiguous = 0
    realized_r = 0.0

    for trade in trades:

        status = str(
            trade.get("status", "")
        ).upper()

        if status == "ACTIVE":
            active += 1

        elif status in ("TP1", "TP_HIT"):

            wins += 1

            realized_r += float(
                trade.get(
                    "realized_r",
                    trade.get("realized_pnl", 3.0)
                )
            )

        elif status in ("SL", "SL_HIT"):

            losses += 1

            realized_r += float(
                trade.get(
                    "realized_r",
                    trade.get("realized_pnl", -1.0)
                )
            )

        elif status in ("CLOSED", "AMBIGUOUS"):
            ambiguous += 1

    completed = wins + losses

    win_rate = (
        (wins / completed) * 100
        if completed > 0
        else 0.0
    )

    report = (
        "<b>PK BOT V9 - DAILY REPORT</b>\n"
        "\n"
        f"Date: {now.strftime('%Y-%m-%d')}\n"
        f"Time: {now.strftime('%H:%M:%S')} (Bangladesh)\n"
        "\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "<b>TRADE SUMMARY</b>\n"
        "━━━━━━━━━━━━━━━━━━\n"
        f"Total Trades: {total}\n"
        f"Active Trades: {active}\n"
        f"TP1 Wins: {wins}\n"
        f"SL Losses: {losses}\n"
        f"Ambiguous: {ambiguous}\n"
        "\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "<b>PERFORMANCE</b>\n"
        "━━━━━━━━━━━━━━━━━━\n"
        f"Win Rate: {win_rate:.2f}%\n"
        f"Total Realized R: {realized_r:+.2f}R\n"
        "\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "Risk Reward: 1:3\n"
        "Stop Loss: Confirmed Swing 2+2\n"
        "Target: TP1 Only\n"
        "Timezone: Asia/Dhaka\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "\n"
        "<i>PK BOT V9 - Automated Daily Summary</i>"
    )

    return report
