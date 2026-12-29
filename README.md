# Tidewell support agent, deployed: LangGraph, MCP, pgvector and Docker

A customer-support AI agent packaged as a system you can start with one command. It answers from a help center, looks up orders, opens tickets, escalates to people and books phone callbacks. **A callback waits until a supervisor approves it**, and that wait survives a restart.

This is a rebuild of my [first version](https://github.com/masudr4n4/llm-support-agent), which used a hand-written agent loop and in-process keyword search. The model, system prompt, tool descriptions, business rules and 59 test conversations are the same, so the two can be compared.

> **Result:** 56 of 59 conversations passed, against 57 of 59 for the original. The rebuild adds human approval, durable state and isolated services. It did not improve answer quality, and it was not faster.

Tidewell is a fictional company. I built this as an independent project; it is not client work.

## Architecture

```mermaid
flowchart LR
    M[Merchant chat] --> A
    H[Supervisor] -->|approve or decline| A
    subgraph Docker Compose
      A[Agent service<br/>FastAPI + LangGraph] -->|MCP over HTTP| T[MCP server<br/>5 tools]
      T -->|REST| B[Tidewell API<br/>business rules]
      T -->|vector search| D[(Postgres<br/>+ pgvector)]
      A -->|saved conversations| D
    end
    A --> L[LLM on OpenRouter]
```

Only the agent service is published, on localhost. The database, API and MCP server are on an internal Docker network with no internet access.

The LangGraph workflow:

```mermaid
flowchart LR
    S((start)) --> model
    model -->|no tool calls| E((end))
    model -->|tool calls| approval
    approval -->|pauses if a listed tool is about to run| tools
    tools --> model
```

## Design decisions

- **The model never handles identity.** The merchant's account travels from the agent service to the MCP server as a header. It isn't a tool argument, so a prompt injection can't change it.
- **Approval fails closed.** Only an explicit yes for that exact action runs it. Anything else is declined, and the agent is told it didn't happen. `APPROVAL_TOOLS` sets which tools need approval.
- **Waiting costs nothing.** The paused workflow is saved in Postgres. I replaced the agent container while a callback was waiting, then approved it, and it was booked once.
- **Business rules stay in the API**, not in the prompt: callbacks are for one plan only, on weekdays, within support hours.
- **Search runs locally.** Articles are embedded inside the container with a small open model, so search makes no API calls.

## Run it

You need Docker, Python 3 and a free [OpenRouter](https://openrouter.ai) API key.

```bash
scripts/setup-env.sh
```

This creates `.env` with random local passwords. Add your key as `OPENROUTER_API_KEY`, then:

```bash
docker compose up --build
```

Open http://localhost:8080 and ask for a callback "tomorrow at 3pm". Approve it on the right with the `SUPERVISOR_TOKEN` from `.env`.

## Results

Agent `nvidia/nemotron-3.5-super-vl:free`, judge `particle-ai/particle-1:free`, one run of each version, December 2026.

| Metric | Original v2 | LangGraph |
|---|---:|---:|
| Task success | 57/59 (97%) | 56/59 (95%) |
| Right backend state at the end | 100% | 98% |
| Actions taken when none was expected | 0 of 36 | 0 of 36 |
| Escalation recall | 100% | 100% |
| API calls rejected by the backend | 5 | 4 |
| Conversations with an unsupported claim | 2 | 2 |
| Policy violations | 0 | 0 |
| Median time per reply | 7.7 s | 8.8 s |

One or two conversations either way is within what a single run can show, so I don't read this as either version being better. Free endpoints vary in speed, so the times are only a rough guide.

**Now passing:** `kb-03` and `err-03`, the two the original failed.

**Now failing:**
- `mt-02`: asked to open a ticket about a damaged package, the agent collected the details, then asked permission again instead of opening it. This is a real failure, and the only one that left the backend in the wrong state.
- `ord-09`: it offered to help contact UPS, which it has no tool to do.
- `tk-05`: it opened the right ticket, and the judge marked "front door" in the ticket as made up. A missing quote in `data/seed.yaml`, inherited from the first version, garbles that detail in the order data. The agent read it correctly. I left the data and the score unchanged so both versions face the same test.

I made no changes after seeing the scores. In this run approvals were granted automatically (8 of them), because it measures the agent rather than a supervisor.

## Tests

```bash
uv run pytest -q
```

They run offline and cover the API rules, approval (approve, decline, malformed answers), the MCP token, tool failures, the step limit and a release gate on the results above. Search and restart tests also need Postgres:

```bash
docker compose -f compose.yaml -f compose.eval.yaml up -d db
```

Then set `TEST_DATABASE_URL` to that database. `uv run python -m deployed_agent.run` repeats the evaluation (set `EVAL_DATABASE_URL`), and `uv run python -m deployed_agent.compare` prints the comparison. Model responses are saved in `results/cache/`, so a repeat makes no new model calls.

## Limitations

- **Sign-in is simulated.** The demo lets you pick a merchant, and conversation ids aren't tied to a login. Real use needs your own authentication, and a personal login for each supervisor instead of one shared token.
- **The API is a mock** that keeps its records in memory, so its tickets and callbacks disappear when it restarts.
- **A crash at exactly the wrong moment could repeat an action.** If the service dies after the API acts but before the result is saved, the step may run again. A real API should accept an idempotency key.
- **Not load tested, and not deployed to a cloud.** It has only run on one machine.
- **The evaluation is small.** One run per version, 59 conversations that the prompt had already been tuned on, and an LLM judge that hasn't been checked against human grades.
- **The evaluation connects the services in memory** using the real MCP protocol and the real pgvector database. The Docker network path was checked by hand.

Built by Md Masud Rana. MIT license.
