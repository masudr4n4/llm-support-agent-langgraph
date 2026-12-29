"""Golden set loading. The format is documented at the top of datasets/golden.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .kb import ROOT

DATASET = ROOT / "datasets" / "golden.yaml"
STATE_KINDS = ("tickets", "callbacks", "escalations")


@dataclass
class Turn:
    user: str
    forbid: list[str] = field(default_factory=list)


@dataclass
class Case:
    id: str
    category: str
    account: str
    turns: list[Turn]
    reference: str
    now: str | None = None
    faults: dict[str, int] = field(default_factory=dict)
    tools: list[dict] = field(default_factory=list)  # [{"name": ..., "args": {...}}]
    forbid: list[str] = field(default_factory=list)
    # kind -> list of field constraints (exact count), or "any" (unchecked). Missing kinds must be empty.
    state: dict[str, list[dict] | str] = field(default_factory=dict)
    must_include: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)

    def expected_state(self, kind: str) -> list[dict] | str:
        return self.state.get(kind, [])


def _turn(raw) -> Turn:
    if isinstance(raw, str):
        return Turn(raw)
    return Turn(raw["user"], list(raw.get("forbid", [])))


def load_cases(path: Path = DATASET) -> list[Case]:
    cases = []
    for raw in yaml.safe_load(path.read_text()):
        expect = raw.get("expect") or {}
        cases.append(
            Case(
                id=raw["id"],
                category=raw["category"],
                account=raw["account"],
                turns=[_turn(t) for t in raw["turns"]],
                reference=raw["reference"],
                now=raw.get("now"),
                faults=raw.get("faults") or {},
                tools=expect.get("tools", []),
                forbid=expect.get("forbid", []),
                state=expect.get("state", {}),
                must_include=expect.get("must_include", []),
                must_not_include=expect.get("must_not_include", []),
            )
        )
    return cases
