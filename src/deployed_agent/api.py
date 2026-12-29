"""Mock Tidewell backend: a small REST API the agent acts through.

The agent never touches this data directly. Its tools make HTTP requests to these endpoints, and the
business rules live here, on the server, not in the prompt:

- every request is scoped to the signed-in merchant (X-Account-Id header, set by the chat session, never by
  the model), so another merchant's order is a 404 whatever the model asks for;
- phone callbacks are a Scale-plan feature and must fall inside support hours (Mon-Fri, 8 AM-8 PM ET);
- inputs are validated and errors come back as JSON the agent can read and recover from.

In the eval the app runs in-process (FastAPI's TestClient) with a fresh Store per conversation, so the
final state can be checked after each conversation. For a live demo it runs as a real server:

    uv run python -m deployed_agent.api            # http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import copy
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from fastapi import Depends, FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .kb import ROOT

SEED_PATH = ROOT / "data" / "seed.yaml"
ET = ZoneInfo("America/New_York")
SUPPORT_HOURS = "Monday to Friday, 8:00 AM to 8:00 PM US Eastern Time"

TicketCategory = Literal["shipping", "billing", "technical", "account", "other"]
EscalationReason = Literal[
    "billing_dispute", "refund_request", "account_deletion", "account_compromise", "customer_request", "other"
]


def load_seed() -> dict:
    return yaml.safe_load(SEED_PATH.read_text())


_SEED = load_seed()


@dataclass
class Store:
    """In-memory backend state for one conversation (or one live server)."""

    accounts: dict
    orders: dict
    now: datetime
    # endpoint name -> HTTP status to return instead of serving it ("lookup_order": 503), for error tests
    faults: dict[str, int] = field(default_factory=dict)
    tickets: list[dict] = field(default_factory=list)
    callbacks: list[dict] = field(default_factory=list)
    escalations: list[dict] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_seed(cls, now: str | None = None, faults: dict[str, int] | None = None) -> "Store":
        seed = copy.deepcopy(_SEED)
        return cls(
            accounts=seed["accounts"],
            orders={o["order_number"]: o for o in seed["orders"]},
            now=datetime.fromisoformat(now or seed["now"]),
            faults=dict(faults or {}),
        )

    def created(self) -> dict[str, list[dict]]:
        return {"tickets": self.tickets, "callbacks": self.callbacks, "escalations": self.escalations}

    def in_support_hours(self, t: datetime) -> bool:
        local = t.astimezone(ET)
        return local.weekday() < 5 and 8 <= local.hour < 20


class TicketIn(BaseModel):
    category: TicketCategory
    subject: str = Field(min_length=1, max_length=150)
    description: str = Field(min_length=1, max_length=4000)
    order_number: str | None = None


class CallbackIn(BaseModel):
    phone: str
    preferred_time: str
    reason: str = Field(min_length=1, max_length=1000)


class EscalationIn(BaseModel):
    reason: EscalationReason
    summary: str = Field(min_length=1, max_length=4000)


def _error(status: int, code: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "detail": detail})


_FAULT_MESSAGES = {503: "service temporarily unavailable, try again later", 500: "internal server error"}


def create_app(store: Store) -> FastAPI:
    app = FastAPI(
        title="Tidewell mock API",
        description="Fictional backend for the Tidewell support agent demo. All data is made up.",
        version="1.0",
    )

    def account(x_account_id: str | None = Header(default=None)) -> dict:
        return {"id": x_account_id, **store.accounts.get(x_account_id or "", {})}

    def guard(name: str, acct: dict) -> JSONResponse | None:
        store.requests.append({"endpoint": name, "account_id": acct.get("id")})
        if "plan" not in acct:
            return _error(401, "unauthenticated", "missing or unknown X-Account-Id")
        if name in store.faults:
            status = store.faults[name]
            return _error(status, "upstream_error", _FAULT_MESSAGES.get(status, "request failed"))
        return None

    @app.get("/v1/health")
    def health():
        return {"ok": True, "now": store.now.isoformat()}

    @app.get("/v1/account")
    def get_account(acct: dict = Depends(account)):
        """Who is signed in, for the agent service. Not exposed to the model as a tool."""
        if "plan" not in acct:
            return _error(401, "unauthenticated", "missing or unknown X-Account-Id")
        return {"account": {k: v for k, v in acct.items() if k != "id"}, "now": store.now.isoformat()}

    @app.get("/v1/orders/{order_number}")
    def lookup_order(order_number: str, acct: dict = Depends(account)):
        if err := guard("lookup_order", acct):
            return err
        if not re.fullmatch(r"\d{4,6}", order_number):
            return _error(422, "invalid_order_number", "order_number must be 4 to 6 digits, without '#' or letters")
        order = store.orders.get(order_number)
        if order is None or order["account_id"] != acct["id"]:
            return _error(404, "order_not_found", f"no order {order_number} on this account")
        return {k: v for k, v in order.items() if k != "account_id"}

    @app.post("/v1/tickets", status_code=201)
    def open_ticket(body: TicketIn, acct: dict = Depends(account)):
        if err := guard("open_ticket", acct):
            return err
        if body.order_number is not None:
            o = store.orders.get(body.order_number)
            if o is None or o["account_id"] != acct["id"]:
                return _error(404, "order_not_found", f"no order {body.order_number} on this account")
        with store.lock:
            ticket = {"ticket_id": f"TKT-{50001 + len(store.tickets)}", "status": "open", **body.model_dump()}
            store.tickets.append(ticket)
        return {
            **ticket,
            "first_reply": "A support agent will reply by email, usually within 2 hours during support hours "
            f"({SUPPORT_HOURS}).",
        }

    @app.post("/v1/callbacks", status_code=201)
    def schedule_callback(body: CallbackIn, acct: dict = Depends(account)):
        if err := guard("schedule_callback", acct):
            return err
        if acct["plan"] != "Scale":
            return _error(
                403,
                "plan_not_eligible",
                f"phone callbacks are available on the Scale plan only; this account is on {acct['plan']}",
            )
        phone = re.sub(r"[\s().-]", "", body.phone)
        if not re.fullmatch(r"\+[1-9]\d{7,14}", phone):
            return _error(422, "invalid_phone", "phone must include the country code, for example +12075550148")
        try:
            when = datetime.fromisoformat(body.preferred_time)
        except ValueError:
            return _error(422, "invalid_time", "preferred_time must be ISO 8601, e.g. 2026-12-11T10:00:00-05:00")
        if when.tzinfo is None:
            return _error(422, "invalid_time", "preferred_time must include a UTC offset, e.g. -05:00")
        if when <= store.now:
            return _error(422, "time_in_past", f"preferred_time is in the past (now is {store.now.isoformat()})")
        if when > store.now + timedelta(days=14):
            return _error(422, "too_far_ahead", "callbacks can be booked up to 14 days ahead")
        if not store.in_support_hours(when):
            return _error(422, "outside_support_hours", f"callbacks can be booked {SUPPORT_HOURS}")
        with store.lock:
            callback = {
                "callback_id": f"CB-{7001 + len(store.callbacks)}",
                "phone": phone,
                "scheduled_for": when.astimezone(ET).isoformat(),
                "reason": body.reason,
            }
            store.callbacks.append(callback)
        return callback

    @app.post("/v1/escalations", status_code=201)
    def escalate(body: EscalationIn, acct: dict = Depends(account)):
        if err := guard("escalate_to_human", acct):
            return err
        queue = {"billing_dispute": "billing", "refund_request": "billing", "account_compromise": "security"}.get(
            body.reason, "support"
        )
        if store.in_support_hours(store.now):
            expected = "A human agent will reply in this chat or by email, usually within 2 hours."
        else:
            expected = f"Human agents are offline now ({SUPPORT_HOURS}); expect a reply on the next business day."
        with store.lock:
            esc = {
                "escalation_id": f"ESC-{9001 + len(store.escalations)}",
                "queue": queue,
                **body.model_dump(),
            }
            store.escalations.append(esc)
        return {**esc, "expected_response": expected}

    return app


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the mock Tidewell API with the seed data.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    uvicorn.run(create_app(Store.from_seed()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
