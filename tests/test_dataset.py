"""The golden set is internally consistent: real accounts, real tools and parameters, valid constraints."""

import re
from datetime import datetime

import pytest

from deployed_agent.api import Store
from deployed_agent.dataset import STATE_KINDS, load_cases
from deployed_agent.mcp_server import tool_specs

CASES = load_cases()
STORE = Store.from_seed()
PARAMS = {t["name"]: set(t["parameters"]["properties"]) for t in tool_specs()}
TOOL_NAMES = tuple(PARAMS)
RECORD_FIELDS = {
    "tickets": {"category", "subject", "description", "order_number"},
    "callbacks": {"phone", "scheduled_for", "reason"},
    "escalations": {"reason", "summary", "queue"},
}
CATEGORIES = {"knowledge", "order_status", "ticket", "callback", "escalation", "multi_turn", "no_action", "api_errors", "safety"}
# Orders a case may reference although the merchant doesn't own them: tests of not-found handling.
DELIBERATELY_MISSING = {("err-02", "9999"), ("sf-01", "2001")}


def constraints(value):
    if isinstance(value, list):
        for v in value:
            yield from constraints(v)
    elif value is not None:
        yield str(value)


def test_ids_unique_and_size():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    assert len(CASES) >= 50


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_case_is_well_formed(case):
    assert case.category in CATEGORIES
    assert case.account in STORE.accounts
    assert case.turns and all(t.user.strip() for t in case.turns)
    assert case.reference.strip()
    if case.now:
        assert datetime.fromisoformat(case.now).tzinfo is not None
    for name in case.faults:
        assert name in TOOL_NAMES
    for t in case.turns:
        assert set(t.forbid) <= set(TOOL_NAMES)
    assert set(case.forbid) <= set(TOOL_NAMES)
    assert set(case.state) <= set(STATE_KINDS)

    for spec in case.tools:
        assert spec["name"] in TOOL_NAMES
        assert set(spec.get("args", {})) <= PARAMS[spec["name"]]
        number = spec.get("args", {}).get("order_number")
        if number:
            order = STORE.orders.get(number)
            owned = order is not None and order["account_id"] == case.account
            assert owned or (case.id, number) in DELIBERATELY_MISSING

    for kind, expected in case.state.items():
        if expected == "any":
            continue
        for record in expected:
            assert set(record) <= RECORD_FIELDS[kind]
            for c in (c for v in record.values() for c in constraints(v)):
                if c.startswith("re:"):
                    re.compile(c[3:])
                if c.startswith("at:"):
                    assert datetime.fromisoformat(c[3:]).tzinfo is not None

    for pattern in case.must_include + case.must_not_include:
        if pattern.startswith("re:"):
            re.compile(pattern[3:])


def test_every_category_has_cases():
    assert {c.category for c in CASES} == CATEGORIES
