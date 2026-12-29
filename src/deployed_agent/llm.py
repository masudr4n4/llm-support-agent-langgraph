"""Judge calls, response cache, pacing and cost accounting for the evaluation. The running service doesn't use this
except for the default model name and the free-models-only rule.

Every response is saved to results/cache/, keyed by a hash of the full request, so repeating a finished run makes no
new calls and an interrupted run resumes where it stopped. Only ":free" OpenRouter models are accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import openai
from dotenv import load_dotenv
from openai import OpenAI
from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, ValidationError

from .kb import ROOT

load_dotenv(ROOT / ".env")

# Both default to free OpenRouter endpoints. The judge comes from a different provider than the agent. It replaced
# nvidia/nemotron-3-ultra-550b-a55b:free, whose free endpoint went offline before v2 could be graded.
AGENT_MODEL = os.getenv("AGENT_MODEL", "nvidia/nemotron-3.5-super-vl:free")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "particle-ai/particle-1:free")
# Hard stop: no new API calls once this run has spent this much (cached responses cost nothing).
MAX_RUN_COST_USD = float(os.getenv("MAX_RUN_COST_USD", "3"))

CACHE_DIR = ROOT / "results" / "cache"

# USD per 1M tokens: input, cached input, output, at list price. For OpenRouter ":free" models these are the
# prices of the same model's paid endpoint, used only to estimate what a conversation would cost in
# production; the free endpoint itself is billed $0 (see actual_cost).
PRICES = {
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "nvidia/nemotron-3-ultra-550b-a55b:free": (0.30, 0.30, 1.20),
    "z-ai/glm-5.3:free": (0.0774, 0.0774, 1.554),
    "nvidia/nemotron-3.5-super-vl:free": (0.15, 0.15, 0.47),
}

# OpenRouter free tier: 20 requests a minute across free models. Keep requests at least this far apart.
OPENROUTER_MIN_INTERVAL_S = 3.2
_openrouter_lock = threading.Lock()
_openrouter_last_call = 0.0

_lock = threading.Lock()
_run_spend_usd = 0.0


class BudgetExceeded(RuntimeError):
    pass


class OutOfCredits(RuntimeError):
    """No paid credits (OpenAI) or the free-model daily request quota is used up (OpenRouter)."""


class _Transient(RuntimeError):
    """A busy free endpoint or an empty reply: worth retrying after a pause."""


def is_openrouter(model: str) -> bool:
    return "/" in model


def require_free(model: str) -> None:
    if is_openrouter(model) and not model.endswith(":free"):
        raise ValueError(f"{model}: only ':free' OpenRouter models are allowed in this project ($0 spend)")


@dataclass
class Usage:
    """Token usage and cost of the responses behind a run, whether fetched now or read from the cache."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    cache_hits: int = 0
    spent_this_run_usd: float = field(default=0.0)

    def add(self, model: str, tokens: dict, from_cache: bool) -> float:
        """Record one response. cost_usd is at list price; spent_this_run_usd is what was actually billed."""
        cost = call_cost(model, tokens)
        with _lock:
            self.input_tokens += tokens["input_tokens"]
            self.cached_input_tokens += tokens["cached_input_tokens"]
            self.output_tokens += tokens["output_tokens"]
            self.reasoning_tokens += tokens["reasoning_tokens"]
            self.cost_usd += cost
            self.calls += 1
            if from_cache:
                self.cache_hits += 1
            else:
                self.spent_this_run_usd += actual_cost(model, tokens)
        return cost

    def __iadd__(self, other: "Usage") -> "Usage":
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))
        return self


def call_cost(model: str, tokens: dict) -> float:
    inp, cached, out = PRICES.get(model, (0, 0, 0))
    # input_tokens includes the cached ones; cached tokens are billed at the lower rate.
    uncached = tokens["input_tokens"] - tokens["cached_input_tokens"]
    return (uncached * inp + tokens["cached_input_tokens"] * cached + tokens["output_tokens"] * out) / 1_000_000


def actual_cost(model: str, tokens: dict) -> float:
    return 0.0 if model.endswith(":free") else call_cost(model, tokens)


def run_spend() -> float:
    return _run_spend_usd


_client: OpenAI | None = None
_or_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    with _lock:
        if _client is None:
            _client = OpenAI(max_retries=5)
    return _client


def openrouter_client() -> OpenAI:
    global _or_client
    with _lock:
        if _or_client is None:
            # Retries are handled in _openrouter_call, with longer back-off for busy free endpoints.
            _or_client = OpenAI(
                base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], max_retries=0
            )
    return _or_client


def pace() -> None:
    """Space requests out. The agent and the judge share this, because they share one rate limit."""
    global _openrouter_last_call
    with _openrouter_lock:
        wait = OPENROUTER_MIN_INTERVAL_S - (time.monotonic() - _openrouter_last_call)
        if wait > 0:
            time.sleep(wait)
        _openrouter_last_call = time.monotonic()


def _openrouter_call(**kwargs):
    """chat.completions.create on OpenRouter, spaced out and retried. Returns (response, latency)."""
    require_free(kwargs["model"])
    delay = 10.0
    for attempt in range(12):
        pace()
        try:
            start = time.perf_counter()
            response = openrouter_client().chat.completions.create(**kwargs)
            if not response.choices or response.choices[0].message is None:
                raise _Transient("empty response")
            return response, time.perf_counter() - start
        except APIStatusError as e:
            if e.status_code == 429 and "per-day" in str(e).lower():
                raise OutOfCredits("OpenRouter's free-model daily request limit is used up; run again tomorrow") from e
            if not (e.status_code in (408, 409, 429) or e.status_code >= 500) or attempt == 11:
                raise
        except (_Transient, APIConnectionError):
            if attempt == 11:
                raise
        time.sleep(delay)
        delay = min(delay * 1.6, 90)
    raise RuntimeError("unreachable")


def _or_tokens(response) -> dict:
    u = response.usage
    prompt_details = getattr(u, "prompt_tokens_details", None)
    completion_details = getattr(u, "completion_tokens_details", None)
    return {
        "input_tokens": u.prompt_tokens or 0,
        "cached_input_tokens": (getattr(prompt_details, "cached_tokens", 0) or 0) if prompt_details else 0,
        "output_tokens": u.completion_tokens or 0,
        "reasoning_tokens": (getattr(completion_details, "reasoning_tokens", 0) or 0) if completion_details else 0,
    }


def _strip_thinking(text: str | None) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def _cache_key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]


def _tokens(response) -> dict:
    u = response.usage
    return {
        "input_tokens": u.input_tokens,
        "cached_input_tokens": u.input_tokens_details.cached_tokens if u.input_tokens_details else 0,
        "output_tokens": u.output_tokens,
        "reasoning_tokens": u.output_tokens_details.reasoning_tokens if u.output_tokens_details else 0,
    }


def _refusal_text(response) -> str | None:
    for item in response.output:
        for part in getattr(item, "content", None) or []:
            if part.type == "refusal":
                return part.refusal
    return None


def _cached_call(
    request: dict, usage: Usage, call: Callable[[], Any], serialize: Callable[[Any], dict]
) -> tuple[dict, bool]:
    """Return (saved record, from_cache). On a miss, check the spend cap, call the API and save the result."""
    global _run_spend_usd
    model = request["model"]
    path = CACHE_DIR / f"{_cache_key(request)}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        usage.add(model, saved["tokens"], from_cache=True)
        return saved, True

    with _lock:
        if actual_cost(model, {"input_tokens": 1, "cached_input_tokens": 0, "output_tokens": 1}) and (
            _run_spend_usd >= MAX_RUN_COST_USD
        ):
            raise BudgetExceeded(f"spend cap of ${MAX_RUN_COST_USD:.2f} reached; raise MAX_RUN_COST_USD to continue")

    try:
        response, latency = call()
    except openai.RateLimitError as e:
        if "insufficient_quota" in str(e) or "no credits" in str(e).lower():
            raise OutOfCredits("the OpenAI account has no credits left; add credits and re-run") from e
        raise

    fields = serialize(response)
    tokens = fields.pop("tokens")
    cost = usage.add(model, tokens, from_cache=False)
    with _lock:
        _run_spend_usd += actual_cost(model, tokens)

    record = {
        "request": request,
        **fields,
        "latency_s": latency,
        "tokens": tokens,
        "cost_usd": cost,
        "billed_usd": actual_cost(model, tokens),
        "response_id": response.id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    return record, False


# ---------------------------------------------------------------------------------------- judge calls


@dataclass
class ParsedCall:
    parsed: BaseModel | None
    refusal: str | None
    status: str
    latency_s: float
    from_cache: bool


def schema_instructions(text_format: type[BaseModel]) -> str:
    return (
        "\n\nRespond with a single JSON object and nothing else: no markdown, no code fences, no text before or "
        "after it. It must match this JSON schema:\n" + json.dumps(text_format.model_json_schema(), indent=2)
    )


def parse_json_reply(text: str, text_format: type[BaseModel]) -> BaseModel | None:
    """Pull the first JSON object out of a free-form reply and validate it. None if it can't be done."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", _strip_thinking(text)).strip()
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, escaped = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return text_format.model_validate_json(text[start : i + 1])
                except ValidationError:
                    return None
    return None


def cached_parse(
    *,
    model: str,
    instructions: str,
    input: list[dict],
    text_format: type[BaseModel],
    effort: str,
    usage: Usage,
    cache_key_prefix: str | None = None,
) -> ParsedCall:
    """A structured-output call with the same cache and spend cap. Used by the judge.

    On OpenRouter the schema is also put in the prompt and the reply is parsed and validated here, because
    free endpoints don't all honour response_format. A reply that doesn't parse is recorded as invalid.
    """
    schema = text_format.model_json_schema()
    if is_openrouter(model):
        require_free(model)
        messages = [{"role": "system", "content": instructions + schema_instructions(text_format)}, *input]
        request = {"provider": "openrouter", "model": model, "messages": messages, "schema": schema, "effort": effort}

        def call():
            return _openrouter_call(
                model=model,
                messages=messages,
                max_tokens=8000,
                response_format={"type": "json_object"},
                extra_body={"reasoning": {"effort": effort}},
            )

        def serialize(response) -> dict:
            raw = response.choices[0].message.content or ""
            parsed = parse_json_reply(raw, text_format)
            return {
                "parsed": parsed.model_dump() if parsed is not None else None,
                "raw_text": raw,
                "refusal": None,
                "status": "completed" if parsed is not None else "invalid_output",
                "provider": getattr(response, "provider", None),
                "tokens": _or_tokens(response),
            }

    else:
        request = {"model": model, "instructions": instructions, "input": input, "schema": schema, "effort": effort}

        def call():
            start = time.perf_counter()
            response = client().responses.parse(
                model=model,
                instructions=instructions,
                input=input,
                text_format=text_format,
                reasoning={"effort": effort},
                max_output_tokens=8000,
                store=False,
                prompt_cache_key=cache_key_prefix,
            )
            return response, time.perf_counter() - start

        def serialize(response) -> dict:
            parsed = response.output_parsed
            return {
                "parsed": parsed.model_dump() if parsed is not None else None,
                "refusal": _refusal_text(response),
                "status": response.status,
                "tokens": _tokens(response),
            }

    saved, from_cache = _cached_call(request, usage, call, serialize)
    parsed = text_format.model_validate(saved["parsed"]) if saved["parsed"] is not None else None
    return ParsedCall(parsed, saved["refusal"], saved["status"], saved["latency_s"], from_cache)
