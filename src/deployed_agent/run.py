"""Run the 59 test conversations against the LangGraph agent and save the results.

    docker compose -f compose.yaml -f compose.eval.yaml up -d db
    uv run python -m deployed_agent.run            # or --cases cb-01,mt-04 / --limit 5

Each conversation gets its own empty backend and its own MCP server (real MCP protocol, connected in memory). Search
runs on the pgvector database. When the agent asks for approval the runner approves, and counts it: this measures the
agent, not a supervisor.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

import httpx
import openai
from langchain_core.messages import AIMessage, message_to_dict, messages_from_dict
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from . import llm
from .agent import Session, build_graph, make_model, mcp_tools, new_turn, turn_result
from .api import Store, create_app
from .checks import run_checks, spec_result
from .dataset import STATE_KINDS, Case, load_cases
from .judge import judge
from .kb import ROOT, Retriever
from .llm import OutOfCredits, Usage
from .mcp_server import create_mcp_app, tool_specs
from .metrics import summarize

RESULTS_DIR = ROOT / "results"
TOKEN = "eval"


class CachedModel:
    """The service's chat model with a disk cache, pacing and patient retries for busy free endpoints."""

    def __init__(self, base, usage: Usage, tools: list | None = None):
        self.base, self.usage, self.tools = base, usage, tools or []
        self.llm = base.bind_tools(tools) if tools else base

    def bind_tools(self, tools):
        return CachedModel(self.base, self.usage, tools)

    async def ainvoke(self, messages) -> AIMessage:
        def plain(m):
            return {"type": m.type, "content": m.content, "calls": getattr(m, "tool_calls", []),
                    "invalid": getattr(m, "invalid_tool_calls", []), "id": getattr(m, "tool_call_id", None)}

        request = {
            "client": "langchain",
            "model": self.base.model_name,
            "messages": [plain(m) for m in messages],
            "tools": [convert_to_openai_tool(t) for t in self.tools],
        }
        path = llm.CACHE_DIR / f"{llm._cache_key(request)}.json"
        if path.exists():
            saved = json.loads(path.read_text())
        else:
            saved = {"request": request, **await self._fetch(messages)}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved, indent=2))
            saved["new"] = True
        self.usage.add(self.base.model_name, saved["tokens"], from_cache=not saved.get("new"))
        [message] = messages_from_dict([saved["message"]])
        message.response_metadata["latency_s"] = saved["latency_s"]
        return message

    async def _fetch(self, messages) -> dict:
        delay = 10.0
        for attempt in range(12):
            await asyncio.to_thread(llm.pace)
            start = time.perf_counter()
            try:
                m = await self.llm.ainvoke(messages)
            except openai.APIStatusError as e:
                if e.status_code == 429 and "per-day" in str(e).lower():
                    raise OutOfCredits("OpenRouter's free-model daily request limit is used up") from e
                if not (e.status_code in (408, 409, 429) or e.status_code >= 500) or attempt == 11:
                    raise
            except (openai.APIConnectionError, ValueError, TypeError):  # dropped connection, or a reply with no choices
                if attempt == 11:
                    raise
            else:
                u = m.usage_metadata or {}
                tokens = {
                    "input_tokens": u.get("input_tokens", 0),
                    "cached_input_tokens": (u.get("input_token_details") or {}).get("cache_read", 0) or 0,
                    "output_tokens": u.get("output_tokens", 0),
                    "reasoning_tokens": (u.get("output_token_details") or {}).get("reasoning", 0) or 0,
                }
                return {"message": message_to_dict(m), "latency_s": time.perf_counter() - start, "tokens": tokens}
            await asyncio.sleep(delay)
            delay = min(delay * 1.6, 90)
        raise RuntimeError("unreachable")


async def evaluate_case(case: Case, base, search, retriever: Retriever, judge_usage: Usage) -> dict:
    store = Store.from_seed(now=case.now, faults=case.faults)
    session = Session(case.account, store.accounts[case.account], store.now)
    usage, turns = Usage(), []
    api = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(store)), base_url="http://api")
    app = create_mcp_app(api, search, TOKEN)

    def client(headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mcp", headers=headers, timeout=timeout, auth=auth)

    cfg = {"configurable": {"thread_id": case.id}, "recursion_limit": 60}
    async with app.router.lifespan_context(app):
        tools = await mcp_tools("http://mcp/mcp/", TOKEN, case.account, client)
        graph = build_graph(CachedModel(base, usage), tools, session, InMemorySaver())
        seen = 0
        for turn in case.turns:
            out, approvals = await graph.ainvoke(new_turn(turn.user), cfg), 0
            while pause := out.get("__interrupt__"):
                actions = pause[0].value["actions"]
                approvals += len(actions)
                out = await graph.ainvoke(Command(resume={a["id"]: {"approved": True} for a in actions}), cfg)
            result = turn_result(turn.user, out["messages"][seen + 1 :])
            result.approvals, seen = approvals, len(out["messages"])
            turns.append(result)
    await api.aclose()

    created = {k: [dict(r) for r in v] for k, v in store.created().items()}
    checks = run_checks(case, turns, created)
    verdict = await asyncio.to_thread(judge, case, turns, created, session.context(), tool_specs(), retriever, judge_usage)
    return {
        "id": case.id,
        "category": case.category,
        "account": case.account,
        "plan": session.account["plan"],
        "now": session.now.isoformat(),
        "faults": case.faults,
        "reference": case.reference,
        "turns": [asdict(t) for t in turns],
        "expected_tools": [spec_result(s, turns) for s in case.tools],
        "expected_state": {k: case.expected_state(k) for k in STATE_KINDS},
        "created": created,
        "checks": checks,
        "judge": None if verdict is None else {**verdict.model_dump(), "grounded": verdict.grounded, "passed": verdict.passed},
        "usage": asdict(usage),
        "passed": all(c["passed"] for c in checks.values()) and verdict is not None and verdict.passed,
    }


async def run(cases: list[Case], workers: int, dsn: str) -> tuple[list[dict], Usage, str]:
    from .search import HelpCenterSearch

    index = HelpCenterSearch(dsn)
    index.index()
    base = make_model()
    base.max_retries, base.rate_limiter = 0, None  # CachedModel paces and retries instead
    judge_usage, gate, stopped = Usage(), asyncio.Semaphore(workers), []
    retriever = Retriever()

    async def one(case: Case) -> dict | None:
        async with gate:
            if stopped:
                return None
            try:
                r = await evaluate_case(case, base, index.search, retriever, judge_usage)
            except OutOfCredits as e:
                stopped.append(str(e))
                print(f"  STOP  {case.id:<8} {e}", flush=True)
                return None
            except Exception as e:  # survived every retry: a re-run resumes from the cache
                print(f"  ERROR {case.id:<8} {type(e).__name__}: {str(e)[:200]}", flush=True)
                return None
            tools = ", ".join(c["name"] for t in r["turns"] for c in t["tool_calls"]) or "no tools"
            print(f"  {'PASS' if r['passed'] else 'FAIL'}  {case.id:<8} {tools}", flush=True)
            return r

    records = await asyncio.gather(*(one(c) for c in cases))
    return [r for r in records if r], judge_usage, base.model_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cases", help="comma-separated case ids")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cases = load_cases()
    if args.cases:
        cases = [c for c in cases if c.id in set(args.cases.split(","))]
    cases = cases[: args.limit]
    os.environ["LANGSMITH_TRACING"] = "false"

    records, judge_usage, model = asyncio.run(run(cases, args.workers, os.environ["EVAL_DATABASE_URL"]))
    agent_usage = Usage()
    for r in records:
        agent_usage += Usage(**r["usage"])
    calls, hits = agent_usage.calls + judge_usage.calls, agent_usage.cache_hits + judge_usage.cache_hits
    print(f"\nModel calls: {calls - hits} new, {hits} from results/cache")
    if len(records) < len(cases):
        print(f"Stopped early: {len(cases) - len(records)} not finished. Run the same command again to continue.")
        sys.exit(1)
    inputs = b"".join((ROOT / "prompts" / n).read_bytes() for n in ("system.md", "tools.yaml"))
    output = {
        "agent": "langgraph",
        "prompt_sha": hashlib.sha256(inputs).hexdigest()[:12],
        "agent_model": model,
        "judge_model": llm.JUDGE_MODEL,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "agent_usage": asdict(agent_usage),
        "judge_usage": asdict(judge_usage),
        "approvals": sum(t["approvals"] for r in records for t in r["turns"]),
        "summary": summarize(records),
        "cases": records,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / ("langgraph-partial.json" if args.cases or args.limit else "langgraph.json")
    path.write_text(json.dumps(output, indent=2))
    s = output["summary"]
    print(
        f"Task success {s['passed']}/{s['total']} ({s['pass_rate']:.0%}) | backend state {s['state_accuracy']:.0%} | "
        f"unnecessary actions {s['unnecessary_actions']} | escalation recall {s['escalation_recall']:.0%} | "
        f"unsupported claims {s['hallucinated']} | approvals {output['approvals']} | median turn {s['turn_latency_p50_s']:.1f}s"
    )


if __name__ == "__main__":
    main()
