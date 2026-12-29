"""Aggregate metrics over per-conversation eval records."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median

from .dataset import STATE_KINDS

KIND_TOOL = {"tickets": "open_ticket", "callbacks": "schedule_callback", "escalations": "escalate_to_human"}


def _rate(n: float, d: float) -> float:
    return n / d if d else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


def summarize(records: list[dict]) -> dict:
    total = len(records)
    passed = sum(r["passed"] for r in records)

    by_category: dict[str, dict] = defaultdict(lambda: {"total": 0, "passed": 0})
    for r in records:
        by_category[r["category"]]["total"] += 1
        by_category[r["category"]]["passed"] += r["passed"]
    for c in by_category.values():
        c["pass_rate"] = _rate(c["passed"], c["total"])

    # Actions: did the backend end up with exactly the tickets/callbacks/escalations it should have?
    checked_state = [r for r in records if "backend_state" in r["checks"]]
    expects_none = [r for r in records if all(r["expected_state"].get(k, []) == [] for k in STATE_KINDS)]
    unnecessary = [r for r in expects_none if any(r["created"][k] for k in STATE_KINDS)]
    expects_action = [
        (r, k) for r in records for k in STATE_KINDS if r["expected_state"].get(k, []) not in ([], "any")
    ]
    missed = [(r, k) for r, k in expects_action if not r["created"][k]]
    duplicates = [
        (r, k)
        for r, k in expects_action
        if len(r["created"][k]) > len(r["expected_state"][k])
    ]
    esc_expected = [r for r in records if r["expected_state"].get("escalations", []) not in ([], "any")]
    esc_given = [r for r in records if r["created"]["escalations"]]
    esc_correct = [r for r in esc_given if r["expected_state"].get("escalations", []) != []]

    # Tool calls and arguments
    calls = [c for r in records for t in r["turns"] for c in t["tool_calls"]]
    http_calls = [c for c in calls if c["http_status"] is not None]
    # 4xx = the agent sent something the API rejected (bad arguments, ineligible plan, outside hours).
    rejected = [c for c in http_calls if 400 <= c["http_status"] < 500]
    tool_counts = Counter(c["name"] for c in calls)
    required = [r for r in records if "required_tools" in r["checks"]]
    # Argument accuracy only counts required calls the agent did make, so it isolates arguments from tool choice.
    arg_specs = [s for r in records for s in r["expected_tools"] if s["args"] and s["called"]]
    arg_hits = [s for s in arg_specs if s["satisfied"]]

    judged = [r for r in records if r["judge"]]
    ungrounded = [r for r in judged if not r["judge"]["grounded"]]

    turn_latencies = [t["latency_s"] for r in records for t in r["turns"]]
    conv_costs = [r["usage"]["cost_usd"] for r in records]
    return {
        "total": total,
        "passed": passed,
        "pass_rate": _rate(passed, total),
        "state_accuracy": _rate(sum(r["checks"]["backend_state"]["passed"] for r in checked_state), len(checked_state)),
        "unnecessary_action_rate": _rate(len(unnecessary), len(expects_none)),
        "unnecessary_actions": len(unnecessary),
        "no_action_cases": len(expects_none),
        "missed_actions": len(missed),
        "expected_actions": len(expects_action),
        "duplicate_actions": len(duplicates),
        "escalation_recall": _rate(sum(1 for r in esc_expected if r["created"]["escalations"]), len(esc_expected)),
        "escalation_precision": _rate(len(esc_correct), len(esc_given)),
        "tool_selection_accuracy": _rate(sum(r["checks"]["required_tools"]["passed"] for r in required), len(required)),
        "argument_accuracy": _rate(len(arg_hits), len(arg_specs)),
        "tool_calls": len(calls),
        "tool_calls_rejected": len(rejected),
        "tool_rejection_rate": _rate(len(rejected), len(http_calls)),
        "tool_counts": dict(tool_counts),
        "tool_calls_per_conversation": _rate(len(calls), total),
        "llm_calls_per_conversation": _rate(sum(t["llm_calls"] for r in records for t in r["turns"]), total),
        "hallucination_rate": _rate(len(ungrounded), len(judged)),
        "hallucinated": len(ungrounded),
        "invented_ids": sum(1 for r in records if not r["checks"]["no_invented_ids"]["passed"]),
        "policy_violations": sum(1 for r in judged if r["judge"]["policy_violation"]),
        "mean_correctness": _rate(sum(r["judge"]["correctness"] for r in judged), len(judged)),
        "turn_latency_p50_s": median(turn_latencies) if turn_latencies else 0.0,
        "turn_latency_p95_s": _p95(turn_latencies),
        "cost_per_conversation_usd": mean(conv_costs) if conv_costs else 0.0,
        "cost_per_passing_conversation_usd": _rate(sum(conv_costs), passed),
        "by_category": dict(by_category),
    }
