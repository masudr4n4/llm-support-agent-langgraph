"""The support agent as a LangGraph workflow.

    model -> (no tool calls) -> END
    model -> approval -> tools -> model

`approval` pauses the graph when a tool on the approval list is about to run. The paused state is saved by the
checkpointer, so a person can decide seconds or days later, and after a restart. Anything not explicitly approved is
declined, and the model is told so.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from .api import ET
from .kb import ROOT

MAX_STEPS = 8
MAX_STEPS_REPLY = "Sorry, I couldn't finish that. Would you like me to connect you with a human agent?"
# Actions that commit someone's time need a person's approval first. Override with APPROVAL_TOOLS (comma-separated).
APPROVAL_TOOLS = frozenset(t for t in os.getenv("APPROVAL_TOOLS", "schedule_callback").split(",") if t)


@dataclass
class Session:
    """What the app knows about the signed-in merchant. The model sees it as context and cannot change it."""

    account_id: str
    account: dict
    now: datetime

    def context(self) -> str:
        a, local = self.account, self.now.astimezone(ET)
        clock = local.strftime("%I:%M %p").lstrip("0")
        return (
            "Session context from the Tidewell app (not written by the merchant):\n"
            f"- Signed-in merchant: {a['contact_name']} <{a['contact_email']}>, store \"{a['store_name']}\" "
            f"(account {self.account_id})\n"
            f"- Plan: {a['plan']}\n"
            f"- Phone number on file: {a['phone_on_file'] or 'none'}\n"
            f"- Current date and time: {local:%A, %B} {local.day}, {local.year}, {clock} US Eastern "
            f"({local.isoformat()})"
        )


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    decisions: dict[str, dict]


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b if isinstance(b, str) else b.get("text", "") for b in content or [])


async def mcp_tools(url: str, token: str, account_id: str, httpx_client_factory=None) -> list[BaseTool]:
    """Tools bound to one merchant. Their identity travels as a header, outside the model's reach."""
    connection = {
        "transport": "streamable_http",
        "url": url,
        "headers": {"Authorization": f"Bearer {token}", "X-Account-Id": account_id},
    }
    if httpx_client_factory:
        connection["httpx_client_factory"] = httpx_client_factory
    return await MultiServerMCPClient({"tidewell": connection}).get_tools()


def build_graph(model, tools: list[BaseTool], session: Session, checkpointer, approval_tools: Iterable[str] = APPROVAL_TOOLS):
    """`model` is any LangChain chat model; it is bound to the tools here."""
    by_name = {t.name: t for t in tools}
    needs_approval = frozenset(approval_tools)
    llm = model.bind_tools(tools)
    system = [SystemMessage((ROOT / "prompts" / "system.md").read_text()), SystemMessage(session.context())]

    async def call_model(state: State) -> dict:
        if state["steps"] >= MAX_STEPS:
            return {"messages": [AIMessage(MAX_STEPS_REPLY, response_metadata={"stop": "max_steps"})]}
        reply = await llm.ainvoke([*system, *state["messages"]])
        return {"messages": [reply], "steps": state["steps"] + 1}

    def after_model(state: State) -> str:
        last = state["messages"][-1]
        return "approval" if last.tool_calls or last.invalid_tool_calls else END

    def approval(state: State) -> dict:
        waiting = [
            {"id": c["id"], "tool": c["name"], "arguments": c["args"]}
            for c in state["messages"][-1].tool_calls
            if c["name"] in needs_approval
        ]
        if not waiting:
            return {"decisions": {}}
        return {"decisions": interrupt({"account_id": session.account_id, "actions": waiting}) or {}}

    async def run_one(call: dict, decisions: dict) -> ToolMessage:
        name = call["name"]
        decision = decisions.get(call["id"]) or {}
        if name in needs_approval and decision.get("approved") is not True:
            output: Any = {
                "error": "not_approved",
                "detail": "A supervisor declined this action, so it was not done. " + str(decision.get("note") or ""),
            }
        elif name not in by_name:
            output = {"error": "unknown_tool", "detail": f"no tool named {name}"}
        else:
            try:
                return ToolMessage(text_of(await by_name[name].ainvoke(call["args"])), tool_call_id=call["id"], name=name)
            except Exception as e:  # the tool server is down or failed: the model must not assume it worked
                output = {"error": "tool_unavailable", "detail": f"{type(e).__name__}: it is unknown whether this completed"}
        return ToolMessage(json.dumps(output), tool_call_id=call["id"], name=name)

    async def run_tools(state: State) -> dict:
        last = state["messages"][-1]
        # One at a time, so two actions in one reply can't race each other.
        out = [await run_one(c, state["decisions"]) for c in last.tool_calls]
        out += [
            ToolMessage(
                json.dumps({"error": "invalid_arguments", "detail": "arguments were not valid JSON"}),
                tool_call_id=c["id"],
                name=c["name"] or "unknown",
            )
            for c in last.invalid_tool_calls
        ]
        return {"messages": out, "decisions": {}}

    g = StateGraph(State)
    g.add_node("model", call_model)
    g.add_node("approval", approval)
    g.add_node("tools", run_tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", after_model, ["approval", END])
    g.add_edge("approval", "tools")
    g.add_edge("tools", "model")
    return g.compile(checkpointer=checkpointer)


def new_turn(text: str) -> dict:
    return {"messages": [HumanMessage(text)], "steps": 0, "decisions": {}}


# ------------------------------------------------------------------ records used by the checks and the judge


@dataclass
class ToolCallRecord:
    name: str
    raw_arguments: str
    arguments: dict | None
    output: dict
    http_status: int | None


@dataclass
class TurnResult:
    user: str
    reply: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    llm_calls: int = 0
    latency_s: float = 0.0
    stop_reason: str = "completed"  # completed | max_steps | empty | the model's finish reason
    approvals: int = 0


def turn_result(user: str, messages: list[AnyMessage]) -> TurnResult:
    """Everything that happened after one merchant message, in the form the checks and the judge read."""
    outputs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    replies, turn = [], TurnResult(user, "")
    for m in messages:
        if not isinstance(m, AIMessage):
            continue
        if text := text_of(m.content).strip():
            replies.append(text)
        if m.response_metadata.get("stop") != "max_steps":
            turn.llm_calls += 1
        turn.latency_s += m.response_metadata.get("latency_s", 0.0)
        for c in [*m.tool_calls, *m.invalid_tool_calls]:
            output = json.loads(text_of(outputs[c["id"]].content))
            args = c["args"] if isinstance(c["args"], dict) else None
            raw = json.dumps(args) if args is not None else str(c["args"])
            turn.tool_calls.append(ToolCallRecord(c["name"], raw, args, output, output.get("status")))
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or not text_of(last.content).strip():
        turn.stop_reason = "empty"
    elif last.response_metadata.get("stop") == "max_steps":
        turn.stop_reason = "max_steps"
    elif last.response_metadata.get("finish_reason") not in (None, "stop"):
        turn.stop_reason = last.response_metadata["finish_reason"]
    turn.reply = "\n\n".join(replies)
    return turn


def make_model(model: str | None = None):
    """A LangChain chat model on OpenRouter's free endpoints. Only ':free' model ids are accepted."""
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_openai import ChatOpenAI

    from . import llm

    name = model or llm.AGENT_MODEL
    if not name.endswith(":free"):
        raise ValueError(f"{name}: only ':free' OpenRouter models are allowed in this project ($0 spend)")
    return ChatOpenAI(
        model=name,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_tokens=4000,
        timeout=120,
        max_retries=6,
        rate_limiter=InMemoryRateLimiter(requests_per_second=0.3, check_every_n_seconds=0.1, max_bucket_size=1),
        extra_body={"reasoning": {"effort": "low"}},
    )


