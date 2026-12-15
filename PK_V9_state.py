
# ============================================================
# PK BOT V9 — STATE MANAGEMENT
# ============================================================

import os
import json
import logging
import tempfile

from datetime import datetime, timezone

from pk_v9_config import STATE_FILE

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
# DEFAULT STATE
# ------------------------------------------------------------

def default_state():

    return {
        "version": "9.0",
        "updated_at": None,
        "active_trades": [],
        "closed_trades": [],
        "sent_signals": [],
        "scan_count": 0,
    }


# ------------------------------------------------------------
# LOAD STATE
# ------------------------------------------------------------

def load_state(path=STATE_FILE):

    if not os.path.exists(path):
        return default_state()

    try:

        with open(path, "r", encoding="utf-8") as file:
            state = json.load(file)

        if not isinstance(state, dict):
            return default_state()

        default = default_state()

        for key, value in default.items():
            state.setdefault(key, value)

        return state

    except (json.JSONDecodeError, OSError):

        logger.exception("Unable to load state")

        return default_state()


# ------------------------------------------------------------
# SAVE STATE
# ------------------------------------------------------------

def save_state(state, path=STATE_FILE):

    if not isinstance(state, dict):
        raise ValueError("State must be a dictionary")

    state = state.copy()

    state["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    directory = os.path.dirname(path) or "."

    os.makedirs(directory, exist_ok=True)

    temp_path = None

    try:

        fd, temp_path = tempfile.mkstemp(
            prefix="pk_v9_",
            suffix=".tmp",
            dir=directory
        )

        with os.fdopen(
            fd,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                state,
                file,
                indent=2,
                ensure_ascii=False,
                default=str
            )

        os.replace(temp_path, path)

        return True

    except Exception:

        logger.exception("Unable to save state")

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        return False


# ------------------------------------------------------------
# SIGNAL IDENTIFIER
# ------------------------------------------------------------

def signal_identifier(signal):

    return "|".join([
        str(signal.get("symbol", "")),
        str(signal.get("timeframe", "")),
        str(signal.get("direction", "")),
        str(signal.get("signal_time", "")),
    ])


# ------------------------------------------------------------
# DUPLICATE SIGNAL CHECK
# ------------------------------------------------------------

def is_duplicate_signal(state, signal):

    identifier = signal_identifier(signal)

    sent = state.get("sent_signals", [])

    return identifier in sent


# ------------------------------------------------------------
# REGISTER SIGNAL
# ------------------------------------------------------------

def register_signal(state, signal):

    if is_duplicate_signal(state, signal):
        return False

    clean_signal = signal.copy()

    clean_signal.pop("tp2", None)
    clean_signal.pop("TP2", None)

    state.setdefault("active_trades", []).append(
        clean_signal
    )

    state.setdefault("sent_signals", []).append(
        signal_identifier(clean_signal)
    )

    # Keep recent identifiers only.

    state["sent_signals"] = (
        state["sent_signals"][-5000:]
    )

    return True


# ------------------------------------------------------------
# UPDATE ACTIVE TRADES
# ------------------------------------------------------------

def update_active_trades(state, trades):

    state["active_trades"] = [
        trade
        for trade in trades
        if trade.get("status") == "ACTIVE"
    ]

    newly_closed = [
        trade
        for trade in trades
        if trade.get("status") in ("SL_HIT", "TP1_HIT")
    ]

    closed = state.setdefault("closed_trades", [])

    existing = {
        signal_identifier(trade)
        for trade in closed
    }

    for trade in newly_closed:

        identifier = signal_identifier(trade)

        if identifier not in existing:

            clean_trade = trade.copy()

            clean_trade.pop("tp2", None)
            clean_trade.pop("TP2", None)

            closed.append(clean_trade)

            existing.add(identifier)

    state["closed_trades"] = closed[-2000:]

    return state


# ------------------------------------------------------------
# INCREMENT SCAN COUNT
# ------------------------------------------------------------

def increment_scan_count(state):

    state["scan_count"] = (
        int(state.get("scan_count", 0)) + 1
    )

    return state["scan_count"]


# ------------------------------------------------------------
# GET ACTIVE TRADES
# ------------------------------------------------------------

def get_active_trades(state):

    return state.get("active_trades", [])


# ------------------------------------------------------------
# GET CLOSED TRADES
# ------------------------------------------------------------

def get_closed_trades(state):

    return state.get("closed_trades", [])


# ------------------------------------------------------------
# RESET STATE
# ------------------------------------------------------------

def reset_state(path=STATE_FILE):

    state = default_state()

    save_state(state, path)

    return state


# ------------------------------------------------------------
# COMPATIBILITY ALIASES
# ------------------------------------------------------------

load_bot_state = load_state
save_bot_state = save_state
