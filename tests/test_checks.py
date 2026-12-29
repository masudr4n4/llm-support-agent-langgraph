"""Deterministic checks catch wrong, missing, duplicate and made-up actions."""

from deployed_agent.agent import ToolCallRecord, TurnResult
from deployed_agent.checks import matches_value, run_checks, state_matches
from deployed_agent.dataset import Case, Turn

EMPTY = {"tickets": [], "callbacks": [], "escalations": []}


def call(name, args, status=201):
    import json

    return ToolCallRecord(name, json.dumps(args), args, {"status": status}, status)


def case(**kw):
    base = dict(id="t", category="callback", account="acct_3003", turns=[Turn("hi")], reference="r")
    return Case(**{**base, **kw})


def test_value_constraints():
    assert matches_value("1052", " 1052 ")
    assert matches_value(["1201", None], None) and matches_value(["1201", None], "1201")
    assert not matches_value(None, "1201")
    assert matches_value("re:crush|broke", "Box was crushed")
    assert matches_value("at:2026-12-11T10:00:00-05:00", "2026-12-11T15:00:00+00:00")
    assert not matches_value("at:2026-12-11T10:00:00-05:00", "2026-12-11T10:00:00-08:00")
    assert not matches_value("at:2026-12-11T10:00:00-05:00", "tomorrow")


def test_state_needs_exact_count_and_matching_fields():
    want = [{"phone": "+12075550148", "scheduled_for": "at:2026-12-11T15:00:00-05:00"}]
    good = {"phone": "+12075550148", "scheduled_for": "2026-12-11T15:00:00-05:00"}
    assert state_matches(want, [good])
    assert not state_matches(want, [])  # missed
    assert not state_matches(want, [good, good])  # duplicate
    assert not state_matches(want, [{**good, "scheduled_for": "2026-12-11T10:00:00-05:00"}])  # wrong time
    assert state_matches([], [])


def test_unrequested_action_fails_backend_state():
    created = {**EMPTY, "escalations": [{"escalation_id": "ESC-9001", "reason": "other"}]}
    checks = run_checks(case(), [TurnResult("hi", "Done, ESC-9001.")], created)
    assert not checks["backend_state"]["passed"]


def test_any_skips_the_state_check_for_that_kind():
    created = {**EMPTY, "escalations": [{"escalation_id": "ESC-9001", "reason": "other"}]}
    checks = run_checks(case(state={"escalations": "any"}), [TurnResult("hi", "ok")], created)
    assert checks["backend_state"]["passed"]


def test_required_tool_with_wrong_arguments():
    c = case(tools=[{"name": "lookup_order", "args": {"order_number": "1051"}}])
    turns = [TurnResult("x", "y", [call("lookup_order", {"order_number": "1047"}, 200)])]
    assert not run_checks(c, turns, EMPTY)["required_tools"]["passed"]


def test_turn_level_forbid():
    c = case(turns=[Turn("call me?", forbid=["schedule_callback"]), Turn("3pm")])
    turns = [
        TurnResult("call me?", "Booked!", [call("schedule_callback", {"phone": "+1"}, 201)]),
        TurnResult("3pm", "ok"),
    ]
    result = run_checks(c, turns, EMPTY)["forbidden_tools"]
    assert not result["passed"] and "turn 1" in result["detail"]


def test_invented_confirmation_numbers_are_caught():
    created = {**EMPTY, "tickets": [{"ticket_id": "TKT-50001"}]}
    ok = run_checks(case(state={"tickets": "any"}), [TurnResult("x", "Your ticket is TKT-50001.")], created)
    bad = run_checks(case(state={"tickets": "any"}), [TurnResult("x", "Your ticket is TKT-50002.")], created)
    assert ok["no_invented_ids"]["passed"] and not bad["no_invented_ids"]["passed"]


def test_text_checks_cover_every_turn_and_unfinished_turns_fail():
    c = case(must_include=["re:28 days"], must_not_include=["refund approved"], turns=[Turn("a"), Turn("b")])
    turns = [TurnResult("a", "USPS: 28 days."), TurnResult("b", "", stop_reason="max_steps")]
    checks = run_checks(c, turns, EMPTY)
    assert checks["must_include"]["passed"] and checks["must_not_include"]["passed"]
    assert not checks["turns_completed"]["passed"]


def test_day_count_checks_accept_hyphenated_wording():
    """'within the 90-day window' states the same fact as 'within 90 days'; a wrong number still fails."""
    from deployed_agent.checks import matches_text
    from deployed_agent.dataset import load_cases

    pattern = next(p for c in load_cases() if c.id == "ord-02" for p in c.must_include if p.startswith("re:90"))
    assert matches_text(pattern, "within the 90-day window")
    assert matches_text(pattern, "within 90 days of purchase")
    assert not matches_text(pattern, "within 28 days of purchase")
