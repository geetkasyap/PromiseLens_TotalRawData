"""Deterministic reminder scheduler consuming PromiseLens v1.0 JSON events.

Never sends messages, marks items read, or mutates external state.
Produces structured local reminder actions or review holds for an app layer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Any


@dataclass
class ReminderAction:
    action: str  # SCHEDULE | HOLD_FOR_REVIEW | UPDATE | CANCEL | MARK_CLAIMED | COMPLETE | BLOCK | UNBLOCK | DELEGATE | IGNORE
    target_id: str | None
    owner_id: str
    task: str
    trigger_at: str | None
    due_display: str | None
    review_required: bool
    reason: str


DEFAULT_WINDOWS = {
    "morning": "09:00",
    "afternoon": "14:00",
    "evening": "18:00",
    "night": "21:00",
    "after_lunch": "14:00",
    "eod": "18:00",
    "eow": "17:00",
}


def resolve_trigger_time(due: dict[str, Any], lead_minutes: int = 15, policy: dict[str, str] | None = None) -> tuple[str | None, str]:
    kind = due.get("kind")
    if kind == "EXACT" and due.get("datetime"):
        dt = datetime.fromisoformat(due["datetime"].replace("Z", "+00:00"))
        trig = dt - timedelta(minutes=lead_minutes)
        return trig.isoformat(), "exact_with_lead"
    if kind == "TIME_WINDOW" and due.get("date") and due.get("window"):
        if policy and policy.get(due["window"]):
            return f"{due['date']}T{policy[due['window']]}:00", "policy_window"
        return None, f"unconfigured_window:{due['window']}"
    if kind == "DATE_ONLY" and due.get("date"):
        return None, "date_only_needs_user_time"
    if kind in {"AMBIGUOUS", "RELATIVE_EVENT", "UNSPECIFIED"}:
        return None, f"non_exact:{kind.lower()}"
    return None, "missing_due"


def schedule_events(payload: dict[str, Any], current_user_id: str, policy: dict[str, str] | None = None) -> list[dict[str, Any]]:
    actions: list[ReminderAction] = []
    for ev in payload.get("events", []):
        op = ev["operation"]
        owner = ev["owner_id"]
        if owner != current_user_id and op == "CREATE":
            # Tracked separately as delegated/other-party item, NOT a user reminder!
            actions.append(ReminderAction("IGNORE", ev.get("target_commitment_id"), owner, ev["task"], None, ev["due"].get("expression"), False, "not_owned_by_current_user"))
            continue
        trig, reason = resolve_trigger_time(ev["due"], policy=policy)
        needs_review = bool(ev["review_required"]) or (op == "CREATE" and trig is None)
        if op == "CREATE":
            act = "HOLD_FOR_REVIEW" if needs_review else "SCHEDULE"
        elif op == "UPDATE":
            act = "UPDATE"
        elif op == "PROPOSE_UPDATE":
            act = "HOLD_FOR_REVIEW"
            needs_review = True
        elif op == "CANCEL":
            act = "CANCEL"
        elif op == "MARK_CLAIMED_COMPLETE":
            act = "MARK_CLAIMED"
        elif op == "CONFIRM_COMPLETE":
            act = "COMPLETE"
        elif op == "MARK_BLOCKED":
            act = "BLOCK"
        elif op == "MARK_UNBLOCKED":
            act = "UNBLOCK"
        elif op in {"PROPOSE_DELEGATION", "CONFIRM_DELEGATION"}:
            act = "HOLD_FOR_REVIEW" if op == "PROPOSE_DELEGATION" else "DELEGATE"
        else:
            act = "HOLD_FOR_REVIEW"
        actions.append(ReminderAction(act, ev.get("target_commitment_id"), owner, ev["task"], trig, ev["due"].get("expression"), needs_review, reason))
    return [asdict(a) for a in actions]


if __name__ == "__main__":
    sample = {
        "schema_version": "1.0",
        "events": [
            {
                "operation": "CREATE",
                "target_commitment_id": None,
                "owner_id": "u1",
                "recipient_ids": ["u2"],
                "task": "Send the performance report",
                "commitment_type": "FIRM",
                "state": "PENDING",
                "due": {"kind": "EXACT", "datetime": "2026-12-19T15:00:00+05:30", "date": "2026-12-19", "window": None, "expression": "3 PM", "timezone": "Asia/Kolkata"},
                "conditions": [],
                "evidence_message_ids": ["m1", "m2"],
                "review_required": False,
            }
        ],
    }
    print(json.dumps(schedule_events(sample, "u1"), indent=2))
