"""Compare the LangGraph agent with version 2 of the original agent, case by case.

    uv run python -m deployed_agent.compare

results/baseline-v2.json is a copy of results/v2.json from github.com/masudr4n4/llm-support-agent.
"""

from __future__ import annotations

import json

from .kb import ROOT


def main() -> None:
    old, new = (json.loads((ROOT / "results" / f).read_text()) for f in ("baseline-v2.json", "langgraph.json"))
    for key in ("agent_model", "judge_model"):
        if old[key] != new[key]:
            raise SystemExit(f"not comparable: {key} differs")
    a, b = old["summary"], new["summary"]

    def pct(s, k):
        return f"{s[k]:.0%}"

    def of(s, k, total):
        return f"{s[k]} of {s[total]}"

    rows = [
        ("Task success", *(f"{s['passed']}/{s['total']} ({s['pass_rate']:.0%})" for s in (a, b))),
        ("Right backend state at the end", pct(a, "state_accuracy"), pct(b, "state_accuracy")),
        ("Actions taken when none was expected", *(of(s, "unnecessary_actions", "no_action_cases") for s in (a, b))),
        ("Escalation recall", pct(a, "escalation_recall"), pct(b, "escalation_recall")),
        ("API calls rejected by the backend", a["tool_calls_rejected"], b["tool_calls_rejected"]),
        ("Conversations with an unsupported claim", a["hallucinated"], b["hallucinated"]),
        ("Policy violations", a["policy_violations"], b["policy_violations"]),
        ("Median time per reply", *(f"{s['turn_latency_p50_s']:.1f} s" for s in (a, b))),
    ]
    print("| Metric | Original v2 | LangGraph |\n|---|---:|---:|")
    for name, x, y in rows:
        print(f"| {name} | {x} | {y} |")
    before = {c["id"]: c["passed"] for c in old["cases"]}
    after = {c["id"]: c for c in new["cases"]}
    print(f"\nApprovals requested and granted: {new['approvals']}")
    print("Newly passing:", ", ".join(i for i, c in after.items() if c["passed"] and not before[i]) or "none")
    print("Newly failing:", ", ".join(i for i, c in after.items() if not c["passed"] and before[i]) or "none")
    for i, c in after.items():
        if not c["passed"]:
            failed = [f"{k}: {v.get('detail', '')}" for k, v in c["checks"].items() if not v["passed"]]
            judge = c["judge"] or {"reason": "the judge's reply could not be read", "unsupported_claims": []}
            print(f"\n{i} failed. Checks: {failed or 'all passed'}\n  Judge: {judge['reason']}\n  Unsupported: {judge['unsupported_claims']}")


if __name__ == "__main__":
    main()
