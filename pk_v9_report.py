# =========================================================
# DAILY REPORT INTEGRATION - ROBUST MIDNIGHT DELIVERY
# =========================================================

def daily_report(state):

    now = now_bangladesh()
    today = now.strftime("%Y-%m-%d")

    # One report per Bangladesh calendar day.
    if state.get("last_report_date") == today:
        return

    # GitHub Actions may start late.
    # Catch up during the first hour after midnight.
    if now.hour != 0:
        return

    report_id = "DAILY-" + today

    # Prevent duplicate report events in the outbox.
    existing_report = any(
        item.get("trade_id") == report_id
        and item.get("event_type") == "DAILY_REPORT"
        for item in state.get("outbox", [])
    )

    if existing_report:
        state["last_report_date"] = today
        save_state(state)
        return

    report_trades = []

    for original in state.get("trades", []):

        trade = dict(original)

        status = trade.get("status", "").upper()

        if status == "ACTIVE":
            trade["status"] = "ACTIVE"

        elif status == "TP_HIT":

            trade["status"] = "TP1"

            trade["realized_pnl"] = float(
                trade.get("realized_r", 0)
            )

            trade["tp1"] = trade.get(
                "tp1",
                trade.get("tp")
            )

        elif status == "SL_HIT":

            trade["status"] = "SL"

            trade["realized_pnl"] = float(
                trade.get("realized_r", 0)
            )

        elif status == "AMBIGUOUS":

            trade["status"] = "CLOSED"

        else:
            continue

        # Never include TP2 in report data.
        trade.pop("tp2", None)

        report_trades.append(trade)

    report_state = dict(state)
    report_state["trades"] = report_trades

    message = build_daily_report(
        report_state,
        now=now
    )

    message = message.replace(
        "Realized PNL:",
        "Realized R:"
    )

    message = message.replace(
        "Floating PNL: +0.00",
        "Floating PNL: Not calculated"
    )

    message = message.replace(
        "Floating PNL: -0.00",
        "Floating PNL: Not calculated"
    )

    message = message.replace(
        "Total PNL:",
        "Total Realized R:"
    )

    queue_event(
        state,
        report_id,
        "DAILY_REPORT",
        message
    )

    state["last_report_date"] = today

    save_state(state)

    print(
        "DAILY REPORT QUEUED:",
        today,
        "Bangladesh Time:",
        now.strftime("%H:%M:%S")
    )
