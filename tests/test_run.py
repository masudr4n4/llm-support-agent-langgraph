"""The evaluation's cached model: replay makes no new calls."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from deployed_agent import llm
from deployed_agent.llm import Usage
from deployed_agent.run import CachedModel


async def test_second_run_reads_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "OPENROUTER_MIN_INTERVAL_S", 0)
    calls = []

    async def ainvoke(messages):
        calls.append(messages)
        return AIMessage("hi", usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})

    base, usage = SimpleNamespace(model_name="x/y:free", ainvoke=ainvoke), Usage()
    for _ in range(2):
        assert (await CachedModel(base, usage).ainvoke([HumanMessage("hello")])).content == "hi"
    await CachedModel(base, usage).ainvoke([HumanMessage("other")])
    assert len(calls) == 2 and usage.calls == 3 and usage.cache_hits == 1
