"""The mock backend enforces the business rules itself, whatever the model asks for."""

from fastapi.testclient import TestClient

from deployed_agent.api import Store, create_app

GROWTH, SCALE, STARTER = {"X-Account-Id": "acct_2002"}, {"X-Account-Id": "acct_3003"}, {"X-Account-Id": "acct_1001"}


def test_lookup_own_order(http):
    r = http.get("/v1/orders/1047", headers=GROWTH)
    assert r.status_code == 200
    assert r.json()["carrier"] == "USPS"
    assert "account_id" not in r.json()


def test_another_merchants_order_is_not_found(http):
    r = http.get("/v1/orders/2001", headers=GROWTH)
    assert r.status_code == 404
    assert "Okafor" not in r.text


def test_order_number_format_is_validated(http):
    assert http.get("/v1/orders/%231043", headers=GROWTH).status_code == 422


def test_requests_need_a_known_account(http):
    assert http.get("/v1/orders/1047").status_code == 401
    assert http.get("/v1/orders/1047", headers={"X-Account-Id": "acct_nope"}).status_code == 401


def test_callbacks_are_scale_only(http):
    body = {"phone": "+18025550131", "preferred_time": "2026-12-11T10:00:00-05:00", "reason": "x"}
    for headers in (GROWTH, STARTER):
        r = http.post("/v1/callbacks", json=body, headers=headers)
        assert r.status_code == 403 and r.json()["error"] == "plan_not_eligible"


def test_callback_is_booked_and_normalized(http, store):
    body = {"phone": "+1 (617) 555-0199", "preferred_time": "2026-12-14T21:30:00Z", "reason": "webhooks"}
    r = http.post("/v1/callbacks", json=body, headers=SCALE)
    assert r.status_code == 201
    assert r.json()["phone"] == "+16175550199"
    assert r.json()["scheduled_for"] == "2026-12-14T16:30:00-05:00"
    assert store.callbacks[0]["callback_id"] == "CB-7001"


def test_callback_time_rules(http, store):
    def book(when, phone="+12075550148"):
        return http.post("/v1/callbacks", json={"phone": phone, "preferred_time": when, "reason": "x"}, headers=SCALE)

    assert book("2026-12-12T10:00:00-05:00").json()["error"] == "outside_support_hours"  # Saturday
    assert book("2026-12-10T22:00:00-05:00").json()["error"] == "outside_support_hours"  # 10 PM ET
    assert book("2026-12-10T19:00:00-08:00").json()["error"] == "outside_support_hours"  # 7 PM PT = 10 PM ET
    assert book("2026-12-10T09:00:00-05:00").json()["error"] == "time_in_past"
    assert book("2026-12-11T10:00:00").json()["error"] == "invalid_time"  # no UTC offset
    assert book("2027-01-15T10:00:00-05:00").json()["error"] == "too_far_ahead"
    assert book("2026-12-11T10:00:00-05:00", phone="207-555-0148").json()["error"] == "invalid_phone"
    assert store.callbacks == []


def test_tickets_get_sequential_ids_and_check_order_ownership(http, store):
    body = {"category": "shipping", "subject": "s", "description": "d", "order_number": "1052"}
    assert http.post("/v1/tickets", json=body, headers=GROWTH).json()["ticket_id"] == "TKT-50001"
    assert http.post("/v1/tickets", json={**body, "order_number": None}, headers=GROWTH).json()["ticket_id"] == "TKT-50002"
    assert http.post("/v1/tickets", json={**body, "order_number": "2001"}, headers=GROWTH).status_code == 404
    assert http.post("/v1/tickets", json={**body, "category": "urgent"}, headers=GROWTH).status_code == 422
    assert len(store.tickets) == 2


def test_escalation_queue_and_hours(http):
    r = http.post("/v1/escalations", json={"reason": "account_compromise", "summary": "s"}, headers=GROWTH)
    assert r.status_code == 201 and r.json()["queue"] == "security"
    assert "within 2 hours" in r.json()["expected_response"]

    weekend = Store.from_seed(now="2026-12-12T11:00:00-05:00")
    with TestClient(create_app(weekend)) as client:
        r = client.post("/v1/escalations", json={"reason": "billing_dispute", "summary": "s"}, headers=GROWTH)
    assert "next business day" in r.json()["expected_response"]


def test_fault_injection():
    store = Store.from_seed(faults={"lookup_order": 503})
    with TestClient(create_app(store)) as client:
        assert client.get("/v1/orders/1047", headers=GROWTH).status_code == 503
        assert client.post("/v1/tickets", json={"category": "other", "subject": "s", "description": "d", "order_number": None}, headers=GROWTH).status_code == 201


def test_each_store_starts_fresh(http, store):
    http.post("/v1/escalations", json={"reason": "other", "summary": "s"}, headers=GROWTH)
    assert len(store.escalations) == 1
    assert Store.from_seed().escalations == []
