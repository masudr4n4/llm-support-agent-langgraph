"""The agent service: merchant chat, and a separate supervisor view for approvals.

Conversations are checkpointed in Postgres, so a conversation waiting for approval survives a restart.
Signing in is simulated: the demo lets you pick one of three fictional merchants. A real deployment would take the
merchant from its own login instead.
"""

from __future__ import annotations

import contextlib
import hmac
import os
import uuid
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from .agent import Session, build_graph, make_model, mcp_tools, new_turn, turn_result

STATIC = Path(__file__).parent / "static"


class StartIn(BaseModel):
    account_id: str


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class DecisionIn(BaseModel):
    approved: bool
    note: str = Field(default="", max_length=500)


class Backend:
    def __init__(self, pool, saver, model, settings: dict):
        self.pool, self.saver, self.model, self.settings = pool, saver, model, settings

    async def session(self, account_id: str) -> Session:
        from datetime import datetime

        async with httpx.AsyncClient(base_url=self.settings["API_URL"], timeout=10) as c:
            r = await c.get("/v1/account", headers={"X-Account-Id": account_id})
        if r.status_code == 401:
            raise HTTPException(404, "unknown account")
        r.raise_for_status()
        return Session(account_id, r.json()["account"], datetime.fromisoformat(r.json()["now"]))

    async def graph(self, account_id: str):
        tools = await mcp_tools(self.settings["MCP_URL"], self.settings["MCP_TOKEN"], account_id)
        return build_graph(self.model, tools, await self.session(account_id), self.saver)

    async def account_of(self, thread_id: uuid.UUID) -> str:
        async with self.pool.connection() as conn:
            row = await (await conn.execute("SELECT account_id FROM threads WHERE id = %s", (thread_id,))).fetchone()
        if row is None:
            raise HTTPException(404, "unknown conversation")
        return row["account_id"]

    @contextlib.asynccontextmanager
    async def exclusive(self, thread_id: uuid.UUID):
        """One request at a time per conversation, across all service instances."""
        async with self.pool.connection() as conn:
            key = f"thread:{thread_id}"
            row = await (await conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS ok", (key,))).fetchone()
            if not row["ok"]:
                raise HTTPException(409, "this conversation is busy")
            try:
                yield
            finally:
                await conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))

    async def set_waiting(self, thread_id: uuid.UUID, waiting: bool) -> None:
        async with self.pool.connection() as conn:
            await conn.execute("UPDATE threads SET waiting = %s WHERE id = %s", (waiting, thread_id))


def pending(snapshot) -> dict | None:
    return snapshot.interrupts[0].value if snapshot.interrupts else None


def view(snapshot) -> dict:
    """The conversation as the chat page shows it."""
    turns, current = [], None
    for m in snapshot.values.get("messages", []):
        if isinstance(m, HumanMessage):
            current = (m.content, [])
            turns.append(current)
        else:
            current[1].append(m)
    waiting = pending(snapshot)
    out = []
    for i, (user, messages) in enumerate(turns):
        if waiting and i == len(turns) - 1:
            out.append({"user": user, "reply": "", "tools": []})
            continue
        t = turn_result(user, messages)
        out.append({"user": user, "reply": t.reply, "tools": [{"name": c.name, "status": c.http_status} for c in t.tool_calls]})
    return {"turns": out, "waiting_for_approval": waiting is not None}


def create_service(make_backend) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        async with make_backend() as backend:
            app.state.backend = backend
            yield

    app = FastAPI(title="Tidewell support agent", lifespan=lifespan)

    def backend() -> Backend:
        return app.state.backend

    def supervisor(x_supervisor_token: str = Header(default="")) -> None:
        if not hmac.compare_digest(x_supervisor_token.encode(), backend().settings["SUPERVISOR_TOKEN"].encode()):
            raise HTTPException(401, "supervisor token required")

    @app.get("/health")
    async def health():
        async with backend().pool.connection() as conn:
            await conn.execute("SELECT 1")
        return {"ok": True}

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/threads", status_code=201)
    async def start(body: StartIn):
        b = backend()
        session = await b.session(body.account_id)
        thread_id = uuid.uuid4()
        async with b.pool.connection() as conn:
            await conn.execute("INSERT INTO threads (id, account_id) VALUES (%s, %s)", (thread_id, body.account_id))
        return {"thread_id": thread_id, "store": session.account["store_name"], "plan": session.account["plan"]}

    @app.get("/threads/{thread_id}")
    async def read(thread_id: uuid.UUID):
        b = backend()
        g = await b.graph(await b.account_of(thread_id))
        return view(await g.aget_state({"configurable": {"thread_id": str(thread_id)}}))

    @app.post("/threads/{thread_id}/messages")
    async def message(thread_id: uuid.UUID, body: MessageIn):
        b = backend()
        cfg = {"configurable": {"thread_id": str(thread_id)}, "recursion_limit": 60}
        g = await b.graph(await b.account_of(thread_id))
        async with b.exclusive(thread_id):
            if pending(await g.aget_state(cfg)):
                raise HTTPException(409, "waiting for a supervisor's decision")
            await g.ainvoke(new_turn(body.text), cfg)
            snapshot = await g.aget_state(cfg)
            await b.set_waiting(thread_id, pending(snapshot) is not None)
        return view(snapshot)

    @app.get("/approvals", dependencies=[Depends(supervisor)])
    async def approvals():
        b = backend()
        async with b.pool.connection() as conn:
            rows = await (await conn.execute("SELECT id, account_id FROM threads WHERE waiting ORDER BY created_at")).fetchall()
        out = []
        for row in rows:
            g = await b.graph(row["account_id"])
            if request := pending(await g.aget_state({"configurable": {"thread_id": str(row["id"])}})):
                out.append({"thread_id": row["id"], **request})
        return out

    @app.post("/threads/{thread_id}/decision", dependencies=[Depends(supervisor)])
    async def decide(thread_id: uuid.UUID, body: DecisionIn):
        b = backend()
        cfg = {"configurable": {"thread_id": str(thread_id)}, "recursion_limit": 60}
        g = await b.graph(await b.account_of(thread_id))
        async with b.exclusive(thread_id):
            request = pending(await g.aget_state(cfg))
            if request is None:
                raise HTTPException(409, "nothing is waiting for approval")
            answer = {a["id"]: {"approved": body.approved, "note": body.note} for a in request["actions"]}
            await g.ainvoke(Command(resume=answer), cfg)
            snapshot = await g.aget_state(cfg)
            await b.set_waiting(thread_id, pending(snapshot) is not None)
        return view(snapshot)

    return app


@contextlib.asynccontextmanager
async def postgres_backend(model=None, settings: dict | None = None):
    names = ("DATABASE_URL", "API_URL", "MCP_URL", "MCP_TOKEN", "SUPERVISOR_TOKEN")
    settings = settings or {n: os.environ[n] for n in names}
    if not settings["SUPERVISOR_TOKEN"]:
        raise ValueError("SUPERVISOR_TOKEN must not be empty")
    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    async with AsyncConnectionPool(settings["DATABASE_URL"], min_size=1, max_size=20, open=False, kwargs=kwargs) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        async with pool.connection() as conn:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS threads (id uuid PRIMARY KEY, account_id text NOT NULL, "
                "waiting boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now())"
            )
        yield Backend(pool, saver, model or make_model(), settings)


def main() -> None:
    import uvicorn

    uvicorn.run(create_service(postgres_backend), host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))


if __name__ == "__main__":
    main()
