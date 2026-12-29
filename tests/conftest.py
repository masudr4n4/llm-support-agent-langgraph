import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deployed_agent.agent import Session, build_graph, mcp_tools
from deployed_agent.api import Store, create_app
from deployed_agent.kb import Retriever
from deployed_agent.mcp_server import create_mcp_app

TOKEN = "test-token"


class ScriptedModel:
    """Returns prepared replies in order and records what it was shown."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0)


def call(name, args, id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])


class Stack:
    """The real API and MCP server, connected in memory: real MCP protocol, no ports."""

    def __init__(self, account="acct_3003", faults=None):
        self.store = Store.from_seed(faults=faults)
        self.account = account
        self.session = Session(account, self.store.accounts[account], self.store.now)
        retriever = Retriever()

        async def search(q):
            return [a.as_dict() for a in retriever.search(q)]

        api = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.store)), base_url="http://api")
        self.app = create_mcp_app(api, search, TOKEN)

    def client(self, headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://mcp", headers=headers, timeout=timeout, auth=auth
        )

    async def tools(self, token=TOKEN):
        return await mcp_tools("http://mcp/mcp/", token, self.account, self.client)

    async def graph(self, model, saver=None, **kw):
        return build_graph(model, await self.tools(), self.session, saver or InMemorySaver(), **kw)

    def running(self):
        return self.app.router.lifespan_context(self.app)


CALLBACK = {"phone": "+12075550148", "preferred_time": "2026-12-11T15:00:00-05:00", "reason": "DHL account"}
CFG = {"configurable": {"thread_id": "t1"}}


@pytest.fixture
def store():
    return Store.from_seed()


@pytest.fixture
def http(store):
    with TestClient(create_app(store)) as client:
        yield client
