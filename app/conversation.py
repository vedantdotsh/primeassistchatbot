"""
conversation.py — Multi-turn conversation engine for PrimeAssist
=============================================================
Manages session state so the bot can ask follow-up questions
(e.g. "please provide your order number") and look up answers
in the SQLite database.
"""

import sqlite3, pathlib, re
from typing import Optional

DB_PATH = pathlib.Path(__file__).resolve().parent.parent / "db" / "primeassist.db"

# Intents that need a follow-up lookup
NEEDS_ORDER_ID   = {"track_order", "cancel_order", "get_refund", "track_refund",
                    "check_cancellation_fee"}
NEEDS_EMAIL      = {"recover_password", "change_shipping_address", "switch_account",
                    "registration_problems", "delete_account", "edit_account"}


def _get_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


# ── DB lookup helpers ─────────────────────────────────────────────────────────

def lookup_order(order_id: str) -> Optional[dict]:
    con = _get_db()
    row = con.execute("SELECT * FROM orders WHERE order_id = ? COLLATE NOCASE",
                      (order_id.strip(),)).fetchone()
    con.close()
    return dict(row) if row else None


def lookup_refund_by_order(order_id: str) -> Optional[dict]:
    con = _get_db()
    row = con.execute("SELECT * FROM refunds WHERE order_id = ? COLLATE NOCASE",
                      (order_id.strip(),)).fetchone()
    con.close()
    return dict(row) if row else None


def lookup_account(email: str) -> Optional[dict]:
    con = _get_db()
    row = con.execute("SELECT * FROM accounts WHERE email = ? COLLATE NOCASE",
                      (email.strip(),)).fetchone()
    con.close()
    return dict(row) if row else None


def lookup_orders_by_email(email: str) -> list[dict]:
    con = _get_db()
    rows = con.execute("SELECT * FROM orders WHERE email = ? COLLATE NOCASE",
                       (email.strip(),)).fetchall()
    con.close()
    return [dict(r) for r in rows]


# ── Format helpers ────────────────────────────────────────────────────────────

def _fmt_order(o: dict) -> str:
    lines = [
        f"**Order {o['order_id']}**",
        f"Product: {o['product']}",
        f"Status: {o['status']}",
    ]
    if o.get("tracking"):
        lines.append(f"Tracking: {o['tracking']}")
    lines.append(f"Order date: {o['order_date']}")
    if o.get("est_delivery"):
        lines.append(f"Estimated delivery: {o['est_delivery']}")
    return "\n".join(lines)


def _fmt_refund(r: dict) -> str:
    lines = [
        f"**Refund {r['refund_id']}** (for order {r['order_id']})",
        f"Amount: ${r['amount']:.2f}",
        f"Status: {r['status']}",
        f"Requested: {r['requested_date']}",
    ]
    if r.get("processed_date"):
        lines.append(f"Processed: {r['processed_date']}")
    else:
        lines.append("Processing date: Pending")
    return "\n".join(lines)


def _fmt_account(a: dict) -> str:
    return "\n".join([
        f"**Account for {a['name']}**",
        f"Email: {a['email']}",
        f"Phone: {a['phone'] or 'N/A'}",
        f"Shipping address: {a['shipping_address'] or 'Not set'}",
        f"Member since: {a['member_since']}",
    ])


# ── Extract IDs from user text ────────────────────────────────────────────────

def _extract_order_id(text: str) -> Optional[str]:
    """Try to find an order ID like ORD-1234 or just a number."""
    m = re.search(r"(ORD[- ]?\d{3,})", text, re.IGNORECASE)
    if m:
        # Normalise to ORD-XXXX
        raw = m.group(1).upper().replace(" ", "-")
        if not raw.startswith("ORD-"):
            raw = "ORD-" + raw[3:]
        return raw
    # Bare number
    m = re.search(r"\b(\d{4,})\b", text)
    if m:
        return f"ORD-{m.group(1)}"
    return None


def _extract_email(text: str) -> Optional[str]:
    m = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    return m.group(0).lower() if m else None


# ── Session state ─────────────────────────────────────────────────────────────

# Only an unanswered lookup needs state. Its intent determines the expected field.
_pending: dict[str, tuple[str, float]] = {}


def respond(session_id, user_msg, matcher, *, minimum_confidence=0.0):
    """Classify a new request or continue the intent that prompted a follow-up."""
    pending = _pending.get(session_id)
    if pending:
        intent, confidence = pending
        if user_msg.strip().casefold() == "start over":
            _pending.pop(session_id, None)
            return "What can I help you with?", intent, confidence
        return _lookup(session_id, user_msg, intent, retry=True), intent, confidence

    intent, rnn_response, confidence = matcher.predict(user_msg)
    if confidence < 0.75:
        msg_lower = user_msg.lower()
        keyword_rules = [
            (r"\b(where|track|status|eta)\b.*\b(order|package|shipment|delivery)\b", "track_order"),
            (r"\b(order|package|shipment|delivery)\b.*\b(where|track|status|eta)\b", "track_order"),
            (r"\b(where|status).*\brefund\b",  "track_refund"),
            (r"\brefund\b.*\b(where|status)\b", "track_refund"),
            (r"\b(cancel)\b.*\border\b",       "cancel_order"),
            (r"\border\b.*\b(cancel)\b",       "cancel_order"),
            (r"\b(recover|forgot|reset)\b.*\bpassword\b",   "recover_password"),
            (r"\bpassword\b.*\b(recover|forgot|reset)\b",   "recover_password"),
        ]
        for pattern, corrected_intent in keyword_rules:
            if re.search(pattern, msg_lower):
                intent = corrected_intent
                rnn_response = matcher.intent_responses.get(intent, rnn_response)
                confidence = 0.85  # mark as keyword-assisted
                break

    if confidence < minimum_confidence:
        return "I'm not sure I understand. Could you rephrase your question?", intent, confidence
    if intent in NEEDS_ORDER_ID or intent in NEEDS_EMAIL:
        _pending[session_id] = (intent, confidence)
        return _lookup(session_id, user_msg, intent, retry=False), intent, confidence
    return rnn_response, intent, confidence


def _lookup(session_id, text, intent, *, retry):
    if intent in NEEDS_ORDER_ID:
        order_id = _extract_order_id(text)
        if order_id:
            return _handle_order_lookup(session_id, intent, order_id)
        if retry:
            return "Please provide an order number like ORD-1003 or say 'start over'."
        prompts = {
            "track_order":            "I'd be happy to help you track your order! Could you please provide your **order number**? (e.g. ORD-1003)",
            "cancel_order":           "I can help you with the cancellation. Could you please provide your **order number**?",
            "get_refund":             "I'll look into a refund for you. Could you please provide your **order number**?",
            "track_refund":           "Let me check the refund status. Could you please provide your **order number**?",
            "check_cancellation_fee": "I can check the cancellation fee. Could you please provide your **order number**?",
        }
        return prompts.get(intent, "Could you please provide your **order number**?")

    email = _extract_email(text)
    if email:
        return _handle_email_lookup(session_id, intent, email)
    if retry:
        return "Please provide your registered email address or say 'start over'."
    prompts = {
        "recover_password":       "I can help you recover your password! Could you please provide your **registered email address**?",
        "change_shipping_address":"Sure! Could you please provide your **email address** so I can look up your account?",
        "switch_account":         "I can help you switch accounts. Could you provide your **email address**?",
        "delete_account":         "I can assist with account deletion. Could you please provide your **email address**?",
        "edit_account":           "To edit your account, could you please provide your **email address**?",
        "registration_problems":  "Let me look into that. Could you provide your **email address**?",
    }
    return prompts.get(intent, "Could you please provide your **email address**?")


def _handle_order_lookup(session_id: str, intent: str, order_id: str) -> str:
    order = lookup_order(order_id)
    if not order:
        return (f"I couldn't find order **{order_id}** in our system. "
                "Please double-check the order number and try again, or say 'start over'.")
    _pending.pop(session_id, None)

    if intent == "track_order":
        return f"Here are the details for your order:\n\n{_fmt_order(order)}"

    if intent == "cancel_order":
        if order["status"] in ("Delivered", "Cancelled"):
            return (f"Order **{order_id}** is already **{order['status']}** "
                    "and cannot be cancelled.")
        return (f"Order **{order_id}** ({order['product']}) is currently "
                f"**{order['status']}**.\n\n"
                "Please contact our support team to request cancellation.")

    if intent in ("get_refund", "track_refund", "check_cancellation_fee"):
        refund = lookup_refund_by_order(order_id)
        if refund:
            return (f"Here is the refund information for order "
                    f"**{order_id}**:\n\n{_fmt_refund(refund)}")
        return (f"There is no refund on record for order **{order_id}** "
                f"({order['product']}, status: {order['status']}). "
                "Would you like to request one?")

    return f"Here are the details:\n\n{_fmt_order(order)}"


def _handle_email_lookup(session_id: str, intent: str, email: str) -> str:
    account = lookup_account(email)
    if not account:
        return (f"I couldn't find an account with email **{email}**. "
                "Check the registered email address and try again, or say 'start over'.")
    _pending.pop(session_id, None)

    if intent == "recover_password":
        return "Use the password reset option on the sign-in page. This chat cannot send a reset link."

    if intent == "change_shipping_address":
        return (f"Your current shipping address is:\n"
                f"**{account['shipping_address'] or 'Not set'}**\n\n"
                "To update it, please provide your new address.")

    if intent in ("switch_account", "edit_account", "delete_account"):
        return (f"Here is your account information:\n\n"
                f"{_fmt_account(account)}\n\n"
                "How would you like to proceed?")

    return f"Here is your account:\n\n{_fmt_account(account)}"
