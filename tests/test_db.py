"""Search and service tests against a real Postgres with pgvector. Skipped unless TEST_DATABASE_URL is set."""

import os
import socket
import threading
import time
import uuid

import pytest
import uvicorn
from conftest import CALLBACK, TOKEN, ScriptedModel, Stack, call
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from deployed_agent.api import create_app

DSN = os.getenv("TEST_DATABASE_URL")
pytestmark = [pytest.mark.db, pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")]
SUP = {"X-Supervisor-Token": "boss"}


@pytest.fixture(scope="module")
def search():
    from deployed_agent.search import HelpCenterSearch

    s = HelpCenterSearch(DSN)
    s.index()
    return s


def test_index_is_skipped_when_current(search):
    assert search.index() == 0


def test_search_returns_distinct_whole_articles(search):
    ids = search.search_ids("how do I set up a DHL carrier account?")
    assert len(ids) == len(set(ids)) == 3
    assert search.search_ids("   ") == []


def _serve(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    return server, f"http://127.0.0.1:{sock.getsockname()[1]}"


@pytest.fixture
def servers():
    s = Stack()
    api, api_url = _serve(create_app(s.store))
    mcp, mcp_url = _serve(s.app)
    settings = {"DATABASE_URL": DSN, "API_URL": api_url, "MCP_URL": f"{mcp_url}/mcp/", "MCP_TOKEN": TOKEN, "SUPERVISOR_TOKEN": "boss"}
    yield s.store, settings
    api.should_exit = mcp.should_exit = True


def service(settings, *replies):
    from deployed_agent.service import create_service, postgres_backend

    return TestClient(create_service(lambda: postgres_backend(ScriptedModel(*replies), settings)))


def test_approval_survives_a_restart(servers):
    store, settings = servers
    with service(settings, call("schedule_callback", CALLBACK)) as c:
        tid = c.post("/threads", json={"account_id": "acct_3003"}).json()["thread_id"]
        assert c.post(f"/threads/{tid}/messages", json={"text": "call me"}).json()["waiting_for_approval"]
        assert c.post(f"/threads/{tid}/messages", json={"text": "hello?"}).status_code == 409
        assert c.get("/approvals").status_code == 401
        assert c.post(f"/threads/{tid}/decision", json={"approved": True}).status_code == 401
        assert store.callbacks == []
    with service(settings, AIMessage("Booked.")) as c:  # a new process
        waiting = [a for a in c.get("/approvals", headers=SUP).json() if a["thread_id"] == tid]
        assert waiting[0]["actions"][0]["arguments"]["phone"] == CALLBACK["phone"]
        view = c.post(f"/threads/{tid}/decision", json={"approved": True}, headers=SUP).json()
        assert view["turns"][-1]["reply"] == "Booked." and len(store.callbacks) == 1
        assert c.post(f"/threads/{tid}/decision", json={"approved": True}, headers=SUP).status_code == 409
    assert len(store.callbacks) == 1


def test_unknown_account_and_conversation(servers):
    with service(servers[1]) as c:
        assert c.post("/threads", json={"account_id": "nobody"}).status_code == 404
        assert c.get(f"/threads/{uuid.uuid4()}").status_code == 404
