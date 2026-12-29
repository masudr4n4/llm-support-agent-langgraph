import json

import pytest
from conftest import CALLBACK, CFG, ScriptedModel, Stack, call
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deployed_agent.agent import MAX_STEPS, make_model, new_turn, turn_result

DONE = AIMessage("All set.")


async def test_tools_keep_the_descriptions_and_hide_the_identity():
    s = Stack()
    async with s.running():
        tools = {t.name: t for t in await s.tools()}
    assert set(tools) == {"search_help_center", "lookup_order", "open_ticket", "schedule_callback", "escalate_to_human"}
    assert "Scale-plan feature" in tools["schedule_callback"].description
    assert "account" not in json.dumps(tools["lookup_order"].args_schema["properties"])


async def test_mcp_server_refuses_a_wrong_token():
    s = Stack()
    async with s.running():
        with pytest.raises(BaseException) as e:
            await s.tools(token="wrong")
        async with s.client() as c:
            assert (await c.post("/mcp/", json={})).status_code == 401
    assert e.value is not None


async def test_another_merchants_order_is_not_found():
    s = Stack("acct_3003")  # order 1060 belongs to acct_2002
    async with s.running():
        g = await s.graph(ScriptedModel(call("lookup_order", {"order_number": "1060"}), DONE))
        out = await g.ainvoke(new_turn("status of 1060?"), CFG)
    t = turn_result("q", out["messages"][1:])
    assert t.tool_calls[0].http_status == 404 and t.reply == "All set." and t.llm_calls == 2


async def test_callback_waits_for_approval_and_then_runs_once():
    s, saver = Stack(), InMemorySaver()
    async with s.running():
        g = await s.graph(ScriptedModel(call("schedule_callback", CALLBACK)), saver)
        out = await g.ainvoke(new_turn("call me"), CFG)
        assert out["__interrupt__"][0].value["actions"][0]["tool"] == "schedule_callback"
        assert s.store.callbacks == []
        # A new graph on the same checkpointer: the pause survives the process that created it.
        g2 = await s.graph(ScriptedModel(DONE), saver)
        out = await g2.ainvoke(Command(resume={"c1": {"approved": True}}), CFG)
    assert len(s.store.callbacks) == 1 and "__interrupt__" not in out


@pytest.mark.parametrize("answer", [{"c1": {"approved": False, "note": "No staff."}}, {"c1": {"approved": "yes"}}, {"other": {"approved": True}}])
async def test_anything_but_an_explicit_yes_declines(answer):
    s, model = Stack(), ScriptedModel(call("schedule_callback", CALLBACK), DONE)
    async with s.running():
        g = await s.graph(model)
        await g.ainvoke(new_turn("call me"), CFG)
        await g.ainvoke(Command(resume=answer), CFG)
    assert s.store.callbacks == []
    assert "not_approved" in model.seen[1][-1].content


async def test_other_actions_do_not_wait():
    s = Stack()
    async with s.running():
        g = await s.graph(ScriptedModel(call("escalate_to_human", {"reason": "customer_request", "summary": "wants a person"}), DONE))
        out = await g.ainvoke(new_turn("human please"), CFG)
    assert len(s.store.escalations) == 1 and "__interrupt__" not in out


async def test_api_errors_reach_the_model():
    s = Stack(faults={"open_ticket": 500})
    model = ScriptedModel(call("open_ticket", {"category": "other", "subject": "x", "description": "y", "order_number": None}), DONE)
    async with s.running():
        await (await s.graph(model)).ainvoke(new_turn("ticket"), CFG)
    assert json.loads(model.seen[1][-1].content)["status"] == 500


async def test_loop_stops_after_the_step_limit():
    s = Stack()
    async with s.running():
        g = await s.graph(ScriptedModel(*[call("lookup_order", {"order_number": "1"}, f"c{i}") for i in range(20)]))
        out = await g.ainvoke(new_turn("loop"), {**CFG, "recursion_limit": 60})
    t = turn_result("q", out["messages"][1:])
    assert t.stop_reason == "max_steps" and t.llm_calls == MAX_STEPS


async def test_malformed_arguments_are_reported_not_run():
    bad = AIMessage("", invalid_tool_calls=[{"name": "open_ticket", "args": "{oops", "id": "b1", "error": "bad json"}])
    s, model = Stack(), ScriptedModel(bad, DONE)
    async with s.running():
        await (await s.graph(model)).ainvoke(new_turn("ticket"), CFG)
    assert "invalid_arguments" in model.seen[1][-1].content and s.store.tickets == []


def test_paid_models_are_refused():
    with pytest.raises(ValueError):
        make_model("openai/gpt-6.1-sol")
