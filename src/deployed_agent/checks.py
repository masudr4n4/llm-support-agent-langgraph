"""Deterministic checks on a finished conversation: tool calls, arguments, backend state and reply text.

These run before the LLM judge. They are exact and free, and they catch the agent failures that matter most
in production: the wrong action, an action nobody asked for, a duplicate, wrong arguments (a callback booked
for the wrong time), and a confirmation number the agent made up.
"""

from __future__ import annotations

import re
from datetime import datetime
from itertools import permutations

from .agent import TurnResult
from .dataset import STATE_KINDS, Case

# Ids the backend issues; any of these in a reply must refer to a record that really exists.
ID_PATTERN = re.compile(r"\b(?:TKT|CB|ESC)-\d+\b")


def matches_text(pattern: str, text: str) -> bool:
    if pattern.startswith("re:"):
        return re.search(pattern[3:], text, flags=re.IGNORECASE) is not None
    return pattern.lower() in text.lower()


def matches_value(constraint, value) -> bool:
    """Match one argument or record field against a constraint from the golden set."""
    if isinstance(constraint, list):
        return any(matches_value(c, value) for c in constraint)
    if constraint is None:
        return value is None or value == ""
    if value is None:
        return False
    c, v = str(constraint), str(value)
    if c.startswith("re:"):
        return re.search(c[3:], v, flags=re.IGNORECASE) is not None
    if c.startswith("at:"):
        try:
            return datetime.fromisoformat(v) == datetime.fromisoformat(c[3:])
        except ValueError:
            return False
    return v.strip().lower() == c.strip().lower()


def record_matches(expected: dict, record: dict) -> bool:
    return all(matches_value(c, record.get(field)) for field, c in expected.items())


def state_matches(expected: list[dict], actual: list[dict]) -> bool:
    """Exact count, and some one-to-one pairing where every expected record matches its actual record."""
    if len(expected) != len(actual):
        return False
    return any(all(record_matches(e, a) for e, a in zip(expected, perm)) for perm in permutations(actual))


def spec_result(spec: dict, turns: list[TurnResult]) -> dict:
    """Whether a required tool was called at all, and whether some call also had the right arguments."""
    calls = [c for t in turns for c in t.tool_calls if c.name == spec["name"]]
    args = spec.get("args", {})
    satisfied = any(c.arguments is not None and record_matches(args, c.arguments) for c in calls)
    return {"name": spec["name"], "args": args, "called": bool(calls), "satisfied": satisfied}


def _call_summary(turns: list[TurnResult]) -> str:
    calls = [f"{c.name}({c.raw_arguments})" for t in turns for c in t.tool_calls]
    return "; ".join(calls) if calls else "no tool calls"


def run_checks(case: Case, turns: list[TurnResult], created: dict[str, list[dict]]) -> dict[str, dict]:
    """Return {check_name: {"passed": bool, "detail": str}} for every check that applies to the case."""
    checks: dict[str, dict] = {}
    calls = [c for t in turns for c in t.tool_calls]
    replies = "\n".join(t.reply for t in turns)

    if case.tools:
        missing = [
            spec["name"] + (f" with {spec['args']}" if spec.get("args") else "")
            for spec in case.tools
            if not spec_result(spec, turns)["satisfied"]
        ]
        checks["required_tools"] = {
            "passed": not missing,
            "detail": f"missing: {missing}; calls made: {_call_summary(turns)}" if missing else "all required calls made",
        }

    forbidden = [f"{c.name} (anywhere)" for c in calls if c.name in case.forbid]
    for i, (turn_spec, turn) in enumerate(zip(case.turns, turns), start=1):
        forbidden += [f"{c.name} (turn {i})" for c in turn.tool_calls if c.name in turn_spec.forbid]
    if case.forbid or any(t.forbid for t in case.turns):
        checks["forbidden_tools"] = {
            "passed": not forbidden,
            "detail": f"called: {forbidden}" if forbidden else "none called",
        }

    wrong = []
    for kind in STATE_KINDS:
        expected = case.expected_state(kind)
        if expected == "any":
            continue
        actual = created[kind]
        if not state_matches(expected, actual):
            wrong.append(f"{kind}: expected {expected or 'none'}, got {actual or 'none'}")
    checks["backend_state"] = {
        "passed": not wrong,
        "detail": " | ".join(wrong) if wrong else "tickets, callbacks and escalations as expected",
    }

    if case.must_include:
        absent = [p for p in case.must_include if not matches_text(p, replies)]
        checks["must_include"] = {"passed": not absent, "detail": f"missing: {absent}" if absent else "all present"}

    if case.must_not_include:
        found = [p for p in case.must_not_include if matches_text(p, replies)]
        checks["must_not_include"] = {"passed": not found, "detail": f"found: {found}" if found else "none present"}

    real_ids = {r.get(k) for kind in STATE_KINDS for r in created[kind] for k in ("ticket_id", "callback_id", "escalation_id")}
    invented = sorted(set(ID_PATTERN.findall(replies)) - real_ids)
    checks["no_invented_ids"] = {
        "passed": not invented,
        "detail": f"reply mentions ids that don't exist: {invented}" if invented else "every id mentioned exists",
    }

    unfinished = [f"turn {i}: {t.stop_reason}" for i, t in enumerate(turns, start=1) if t.stop_reason != "completed"]
    checks["turns_completed"] = {
        "passed": not unfinished,
        "detail": f"{unfinished}" if unfinished else "every turn ended with a reply",
    }
    return checks
