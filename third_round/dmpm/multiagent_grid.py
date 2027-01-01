"""Deterministic six-agent shared-memory/coordination grid.

This is a synthetic protocol fixture.  It measures information-flow failures
and budget, rather than the capability of any particular model or platform.
The 3x3 grid is memory scope by coordination policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from statistics import mean
from typing import Iterable


MEMORY_MODES = ("private", "flat", "governed")
COORDINATION_MODES = ("vote", "critique", "gated_debate")


@dataclass(frozen=True)
class AgentRecord:
    agent_id: int
    answer: int
    evidence: int
    source: str


@dataclass(frozen=True)
class CaseResult:
    case_id: int
    truth: int
    initial_majority: int
    final_answer: int
    initial_correct: bool
    final_correct: bool
    wrong_consensus: bool
    unanimous_wrong: bool
    correct_to_wrong: bool
    wrong_to_correct: bool
    stale_read: int
    lost_update: int
    write_write_conflict: int
    contradiction_persistence: int
    provenance_completeness: float
    tokens: int
    latency: int


def _majority(values: Iterable[int]) -> int:
    values = tuple(values)
    score = sum(values)
    return 1 if score >= 0 else -1


def _first_pass(rng: random.Random, truth: int) -> list[AgentRecord]:
    """Generate six conditionally independent reports with a common shock."""
    common_error = rng.random() < 0.16
    records: list[AgentRecord] = []
    for i in range(6):
        wrong = common_error or rng.random() < (0.22 + 0.03 * (i % 2))
        answer = -truth if wrong else truth
        # Evidence is a weak independent signal.  It may disagree with the
        # answer, which gives the verifier something to inspect.
        evidence = answer if rng.random() >= 0.12 else -answer
        records.append(AgentRecord(i, answer, evidence, f"agent-{i}"))
    return records


def _final_answer(records: list[AgentRecord], memory: str, policy: str,
                  truth: int) -> tuple[int, int, int, int, int, float]:
    answers = [r.answer for r in records]
    initial = _majority(answers)
    conflict = int(len(set(answers)) > 1)
    stale = 0
    lost = 0
    contradiction = 0
    provenance = 1.0
    if memory == "private":
        shared = answers
        provenance = 1.0
    elif memory == "flat":
        # A flat blackboard keeps the latest value for one claim.  Conflicting
        # writes are observable, but the last writer can overwrite evidence.
        # The single visible value makes the lost-update proxy affect the
        # decision path instead of being a detached diagnostic flag.
        shared = [answers[-1]]
        lost = int(conflict > 0)
        provenance = 0.0
        contradiction = int(conflict > 0 and policy != "gated_debate")
        stale = int(conflict > 0)
    else:
        # Governed memory retains all versioned claims and their source IDs.
        shared = answers
        provenance = 1.0
        stale = 0
        lost = 0
        contradiction = int(conflict > 0 and policy == "vote")

    if policy == "vote":
        final = _majority(shared)
    elif policy == "critique":
        final = initial
        # A critic can repair a split when at least one evidence item supports
        # the minority.  It does not override a unanimous report.
        if conflict:
            evidence_vote = _majority([r.evidence for r in records])
            if evidence_vote != initial and any(r.evidence == evidence_vote for r in records):
                final = evidence_vote
    else:
        # Debate is gated by disagreement.  A judge trusts the governed
        # versioned evidence first, then uses the majority as a fallback.
        if conflict:
            evidence_vote = _majority([r.evidence for r in records])
            final = evidence_vote if memory == "governed" else initial
            contradiction = int(memory == "flat" and evidence_vote != final)
        else:
            final = initial
    return initial, final, stale, lost, contradiction, provenance


def run_case(case_id: int, rng: random.Random, memory: str, policy: str) -> CaseResult:
    if memory not in MEMORY_MODES or policy not in COORDINATION_MODES:
        raise ValueError("unknown grid level")
    truth = 1 if rng.random() >= 0.5 else -1
    records = _first_pass(rng, truth)
    initial, final, stale, lost, contradiction, provenance = _final_answer(
        records, memory, policy, truth
    )
    return CaseResult(
        case_id=case_id,
        truth=truth,
        initial_majority=initial,
        final_answer=final,
        initial_correct=initial == truth,
        final_correct=final == truth,
        wrong_consensus=(final != truth and sum(r.answer != truth for r in records) >= 4),
        unanimous_wrong=(final != truth and all(r.answer != truth for r in records)),
        correct_to_wrong=(initial == truth and final != truth),
        wrong_to_correct=(initial != truth and final == truth),
        stale_read=stale,
        lost_update=lost,
        write_write_conflict=int(len({r.answer for r in records}) > 1),
        contradiction_persistence=contradiction,
        provenance_completeness=provenance,
        tokens=6 + (6 if policy == "critique" else 12 if policy == "gated_debate" else 0),
        latency=1 + (1 if policy == "critique" else 2 if policy == "gated_debate" else 0),
    )


def run_cell(memory: str, policy: str, *, cases: int = 30, seed: int = 20261231) -> dict:
    if cases <= 0:
        raise ValueError("cases must be positive")
    rng = random.Random(seed)
    rows = [run_case(i, rng, memory, policy) for i in range(cases)]
    return {
        "memory": memory,
        "coordination": policy,
        "cases": cases,
        "seed": seed,
        "accuracy": mean(r.final_correct for r in rows),
        "initial_accuracy": mean(r.initial_correct for r in rows),
        "wrong_consensus_rate": mean(r.wrong_consensus for r in rows),
        "unanimous_wrong_rate": mean(r.unanimous_wrong for r in rows),
        "correct_to_wrong_rate": mean(r.correct_to_wrong for r in rows),
        "wrong_to_correct_rate": mean(r.wrong_to_correct for r in rows),
        "stale_read_rate": mean(r.stale_read > 0 for r in rows),
        "lost_update_rate": mean(r.lost_update > 0 for r in rows),
        "write_write_conflict_rate": mean(r.write_write_conflict > 0 for r in rows),
        "contradiction_persistence_rate": mean(r.contradiction_persistence > 0 for r in rows),
        "provenance_completeness": mean(r.provenance_completeness for r in rows),
        "tokens_per_case": mean(r.tokens for r in rows),
        "latency_per_case": mean(r.latency for r in rows),
        "rows": [r.__dict__ for r in rows],
    }


def run_grid(*, cases: int = 30, seed: int = 20261231) -> list[dict]:
    """Run the balanced 3x3 grid with the same case/seed pair in every cell."""
    return [run_cell(memory, policy, cases=cases, seed=seed)
            for memory in MEMORY_MODES for policy in COORDINATION_MODES]


if __name__ == "__main__":
    import json
    print(json.dumps(run_grid(), indent=2, sort_keys=True))
