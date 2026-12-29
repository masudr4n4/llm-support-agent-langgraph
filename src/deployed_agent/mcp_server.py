"""MCP server: the only way the agent reaches Tidewell's backend.

It exposes five tools over streamable HTTP. Tool descriptions come from prompts/tools.yaml. Four tools forward to
the REST API, which enforces the business rules; search_help_center runs a pgvector search.

The merchant's identity arrives as an HTTP header set by the agent service. It is not a tool argument, so the model
can neither see nor change it. A shared token stops other callers from choosing an identity.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
from collections.abc import Awaitable, Callable
from urllib.parse import quote

import httpx
import mcp.types as types
import yaml
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from .kb import ROOT

Search = Callable[[str], Awaitable[list[dict]]]
POST_ROUTES = {
    "open_ticket": "/v1/tickets",
    "schedule_callback": "/v1/callbacks",
    "escalate_to_human": "/v1/escalations",
}


def tool_specs() -> list[dict]:
    return yaml.safe_load((ROOT / "prompts" / "tools.yaml").read_text())


async def _forward(api: httpx.AsyncClient, account_id: str, method: str, path: str, body: dict | None = None) -> dict:
    try:
        r = await api.request(method, path, json=body, headers={"X-Account-Id": account_id})
    except httpx.HTTPError as e:
        return {"status": None, "error": "network_error", "detail": type(e).__name__}
    try:
        payload = r.json()
    except ValueError:
        payload = {"raw": r.text[:500]}
    return {"status": r.status_code, "body": payload}


def build_server(api: httpx.AsyncClient, search: Search) -> Server:
    server: Server = Server("tidewell-tools")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(name=s["name"], description=s["description"].strip(), inputSchema=s["parameters"])
            for s in tool_specs()
        ]

    # The REST API validates arguments and returns errors the agent can read, so they aren't rejected here first.
    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
        account_id = server.request_context.request.headers.get("x-account-id", "")
        if name == "search_help_center":
            result = {"articles": await search(str(arguments.get("query", "")))}
        elif name == "lookup_order":
            number = quote(str(arguments.get("order_number", "")).strip(), safe="")
            result = await _forward(api, account_id, "GET", f"/v1/orders/{number}")
        elif name in POST_ROUTES:
            result = await _forward(api, account_id, "POST", POST_ROUTES[name], arguments)
        else:
            result = {"error": "unknown_tool", "detail": f"no tool named {name}"}
        return [types.TextContent(type="text", text=json.dumps(result))]

    return server


def create_mcp_app(api: httpx.AsyncClient, search: Search, token: str) -> Starlette:
    if not token:
        raise ValueError("the MCP server needs a shared token")
    manager = StreamableHTTPSessionManager(app=build_server(api, search), stateless=True, json_response=True)

    async def handle(scope, receive, send):
        headers = dict(scope["headers"])
        given = headers.get(b"authorization", b"")
        if not hmac.compare_digest(given, f"Bearer {token}".encode()):
            await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
            return
        await manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        async with manager.run():
            yield

    async def health(_request):
        return JSONResponse({"ok": True})

    return Starlette(routes=[Route("/health", health), Mount("/mcp", app=handle)], lifespan=lifespan)


def main() -> None:
    import uvicorn

    from .search import HelpCenterSearch

    api = httpx.AsyncClient(base_url=os.environ["API_URL"], timeout=10)
    search = HelpCenterSearch(os.environ["DATABASE_URL"])
    search.index()
    app = create_mcp_app(api, search.search, os.environ["MCP_TOKEN"])
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8001")))


if __name__ == "__main__":
    main()
