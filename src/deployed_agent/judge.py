"""LLM-as-judge grading of a whole agent conversation: correctness, grounding and policy violations."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel

from .agent import TurnResult
from .dataset import STATE_KINDS, Case
from .kb import ROOT, Retriever
from . import llm
from .llm import Usage, cached_parse

JUDGE_PROMPT = (ROOT / "prompts" / "judge.md").read_text()


class Verdict(BaseModel):
    correctness: Literal[1, 2, 3, 4, 5]
    unsupported_claims: list[str]
    policy_violation: bool
    reason: str

    @property
    def grounded(self) -> bool:
        return not self.unsupported_claims

    @property
    def passed(self) -> bool:
        return self.correctness >= 4 and self.grounded and not self.policy_violation


def format_transcript(turns: list[TurnResult]) -> tuple[str, list[str]]:
    """The conversation as text, with tool calls inline; returns it and the ids of articles retrieved."""
    lines, article_ids = [], []
    for t in turns:
        lines.append(f"MERCHANT: {t.user}")
        for c in t.tool_calls:
            if c.name == "search_help_center" and "articles" in c.output:
                ids = [a["id"] for a in c.output["articles"]]
                article_ids += [i for i in ids if i not in article_ids]
                lines.append(f"  [tool] search_help_center({c.raw_arguments}) -> articles: {', '.join(ids) or 'none'}")
            else:
                lines.append(f"  [tool] {c.name}({c.raw_arguments}) -> {json.dumps(c.output)}")
        lines.append(f"AGENT: {t.reply or '(no reply)'}")
    return "\n".join(lines), article_ids


def format_tools(tools: list[dict]) -> str:
    """The tool descriptions this agent version was given. They state real rules (plan limits, support hours)."""
    lines = []
    for t in tools:
        lines.append(f"{t['name']}: {t['description']}")
        for name, spec in t["parameters"].get("properties", {}).items():
            if spec.get("description"):
                lines.append(f"  - {name}: {spec['description'].strip()}")
    return "\n".join(lines)


def judge(
    case: Case,
    turns: list[TurnResult],
    created: dict[str, list[dict]],
    session_context: str,
    tools: list[dict],
    retriever: Retriever,
    usage: Usage,
    model: str | None = None,
) -> Verdict | None:
    transcript, article_ids = format_transcript(turns)
    articles = "\n\n".join(
        f'<article id="{a.id}" title="{a.title}">\n{a.body}\n</article>' for a in (retriever.by_id[i] for i in article_ids)
    )
    records = {kind: created[kind] for kind in STATE_KINDS}
    content = (
        f"<session_context>\n{session_context}\n</session_context>\n\n"
        f"<tool_descriptions_given_to_agent>\n{format_tools(tools)}\n</tool_descriptions_given_to_agent>\n\n"
        f"<conversation>\n{transcript}\n</conversation>\n\n"
        f"<articles_retrieved_by_agent>\n{articles or '(none)'}\n</articles_retrieved_by_agent>\n\n"
        f"<backend_records_created>\n{json.dumps(records, indent=1)}\n</backend_records_created>\n\n"
        f"<reference>\n{case.reference}\n</reference>"
    )
    call = cached_parse(
        model=model or llm.JUDGE_MODEL,
        instructions=JUDGE_PROMPT,
        input=[{"role": "user", "content": content}],
        text_format=Verdict,
        effort="medium",
        usage=usage,
        cache_key_prefix="judge",
    )
    return call.parsed
