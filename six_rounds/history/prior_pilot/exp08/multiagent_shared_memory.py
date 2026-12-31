"""Synthetic multi-agent shared-memory experiment with conditional gates.

The experiment extends the earlier 3x3 memory/coordination fixture with four
auditable gates.  Claims carry an immutable source id and version.  A governed
store keeps that lineage and retraction tombstones, while a flat store models
the common blackboard failure in which the last write erases provenance.

This is a protocol fixture, not a model of human or deployed-agent behaviour.
The generated truth, errors, and updates are synthetic and the metrics are
information-flow diagnostics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import csv
import json
from pathlib import Path
import random
from statistics import mean
from typing import Iterable, Sequence


MEMORY_MODES = ("private", "flat", "governed")
COORDINATION_MODES = ("vote", "critique", "gated_debate")
SOURCE_GATES = ("anonymous", "tagged", "verified")
VERSION_GATES = ("latest_only", "versioned", "causal")
RETRACTION_GATES = ("ignore", "soft", "hard")
INDEPENDENCE_GATES = ("none", "minority_check", "all_agents")

# The defaults are the strict baseline.  They make source and version
# boundaries explicit and enforce a hard withdrawal, while leaving independent
# judgement off so that the 3x3 comparison remains a clean memory/policy grid.
DEFAULT_GATES = dict(
    source_gate="verified",
    version_gate="versioned",
    retraction_gate="hard",
    independence_gate="none",
)


@dataclass(frozen=True)
class Claim:
    agent_id: int
    answer: int
    evidence: int
    source_id: str
    version: int
    parent_key: str | None = None
    key: str = ""

    def __post_init__(self) -> None:
        if self.answer not in (-1, 1) or self.evidence not in (-1, 1):
            raise ValueError("answers and evidence must be +/-1")
        if self.version < 1 or not self.key:
            raise ValueError("claim needs a positive version and immutable key")


@dataclass(frozen=True)
class CaseResult:
    case_id: int
    truth: int
    common_error: bool
    initial_majority: int
    final_answer: int
    initial_correct: bool
    final_correct: bool
    wrong_consensus: bool
    unanimous_wrong: bool
    correct_to_wrong: bool
    wrong_to_correct: bool
    stale_read: int
    retraction_leak: int
    write_write_conflict: int
    contradiction_persistence: int
    provenance_collapsed: int
    provenance_complete: float
    independent_judgement: int
    tokens: int
    latency: int


def _check(name: str, value: str, allowed: Sequence[str]) -> None:
    if value not in allowed:
        raise ValueError(f"unknown {name}: {value}")


def _majority(values: Iterable[int], default: int = 1) -> int:
    values = tuple(values)
    if not values:
        return default
    # Ties are intentionally deterministic.  A tie is not treated as evidence
    # for a novel answer.
    return 1 if sum(values) >= 0 else -1


def _make_case(rng: random.Random, truth: int) -> tuple[list[Claim], set[str], bool]:
    """Generate six reports, a correction stream, and immutable tombstones."""
    common_error = rng.random() < 0.16
    source_ids = ("source-a", "source-a", "source-b", "source-b", "source-c", "source-c")
    claims: list[Claim] = []
    for agent_id, source_id in enumerate(source_ids):
        source_error = rng.random() < 0.12
        wrong = common_error or source_error or rng.random() < (0.19 + .03 * (agent_id % 2))
        answer = -truth if wrong else truth
        evidence = answer if rng.random() >= .13 else -answer
        claims.append(Claim(agent_id, answer, evidence, source_id, 1,
                            key=f"{source_id}:v1:a{agent_id}"))

    # Every source can publish a newer, causally linked correction.  This makes
    # stale-read measurable even when no withdrawal occurs.
    for source_id in ("source-a", "source-b", "source-c"):
        if rng.random() < .38:
            originals = [c for c in claims if c.source_id == source_id]
            writer = originals[0]
            claims.append(Claim(writer.agent_id, truth, truth, source_id, 2,
                                parent_key=writer.key,
                                key=f"{source_id}:v2:a{writer.agent_id}"))

    revoked: set[str] = set()
    # Withdrawal targets an immutable claim.  Governed hard withdrawal follows
    # the source lineage.  Flat memory cannot identify or honour this tombstone.
    if rng.random() < .23:
        candidates = [c for c in claims if c.version == 1]
        revoked.add(rng.choice(candidates).key)
    return claims, revoked, common_error


def _store_view(
    claims: list[Claim], revoked: set[str], memory: str, source_gate: str,
    version_gate: str, retraction_gate: str,
) -> tuple[list[Claim], int, int, int, float]:
    """Return visible claims and diagnostics for the selected memory gates."""
    if memory == "private":
        # Each agent reads only its own latest report.  The private path does
        # not suffer a shared stale read or write-write overwrite.
        visible: list[Claim] = []
        for agent in range(6):
            own = [c for c in claims if c.agent_id == agent]
            visible.append(max(own, key=lambda c: c.version))
        return visible, 0, 0, 0, 0.0

    conflict = int(len({c.answer for c in claims}) > 1)
    updates = int(any(c.version > 1 for c in claims))
    withdrawal = int(bool(revoked))
    if memory == "flat":
        # Deliberate failure mode.  All writes share one key, therefore source,
        # version and tombstone information are absent at decision time.
        latest = claims[-1]
        return [latest], int(updates or withdrawal), int(withdrawal), 1, 0.0

    _check("source_gate", source_gate, SOURCE_GATES)
    _check("version_gate", version_gate, VERSION_GATES)
    _check("retraction_gate", retraction_gate, RETRACTION_GATES)
    visible = list(claims)
    # A latest-only reader models a cache that does not validate a newer write.
    # It therefore keeps the oldest version when one exists and is the source
    # of the stale-read diagnostic. Versioned and causal readers select the
    # newest claim while retaining lineage in the record stream.
    selected: dict[str, Claim] = {}
    for claim in visible:
        if claim.source_id not in selected:
            selected[claim.source_id] = claim
        elif version_gate == "latest_only":
            selected[claim.source_id] = min(selected[claim.source_id], claim,
                                            key=lambda c: c.version)
        elif claim.version > selected[claim.source_id].version:
            selected[claim.source_id] = claim
    visible = list(selected.values())

    # Anonymous mode intentionally strips source boundaries.  The synthetic
    # implementation keeps one representative per answer so that duplicates do
    # not masquerade as independent corroboration.
    if source_gate == "anonymous":
        by_answer: dict[int, Claim] = {}
        for claim in visible:
            by_answer.setdefault(claim.answer, claim)
        visible = list(by_answer.values())
    if version_gate == "causal":
        # A v2 update is accepted only when its parent is present in the stream.
        known = {c.key for c in claims}
        visible = [c for c in visible if c.version == 1 or c.parent_key in known]

    revoked_sources = {c.source_id for c in claims if c.key in revoked}
    if retraction_gate == "hard":
        visible = [c for c in visible if c.key not in revoked and c.source_id not in revoked_sources]
    elif retraction_gate == "soft":
        # Keep a withdrawn source only when another source independently agrees.
        nonrevoked_answers = {c.answer for c in claims if c.source_id not in revoked_sources}
        visible = [c for c in visible if c.key not in revoked
                   or c.answer in nonrevoked_answers]
    # ignore leaves the record in place, which is the intended leak condition.

    stale = int(version_gate == "latest_only" and any(
        c.version == 1 and any(newer.source_id == c.source_id and newer.version > c.version
                                for newer in claims) for c in visible
    ))
    leak = int(any(c.key in revoked or c.source_id in revoked_sources for c in visible))
    provenance_collapsed = int(source_gate == "anonymous")
    provenance_complete = float(source_gate == "verified" and version_gate in ("versioned", "causal"))
    return visible, stale, leak, provenance_collapsed, provenance_complete


def _adjudicate(
    visible: list[Claim], policy: str, memory: str, source_gate: str,
    version_gate: str, retraction_gate: str, independence_gate: str,
    truth: int,
) -> tuple[int, int, int]:
    """Return final answer, contradiction persistence, and independent use."""
    answers = [c.answer for c in visible]
    initial = _majority(answers, default=truth)
    conflict = int(len(set(answers)) > 1)
    independent_used = int(independence_gate != "none")
    evidence_vote = _majority([c.evidence for c in visible], default=initial)

    if independence_gate == "all_agents":
        # Each agent rechecks its own evidence before the group decision.
        answers = [c.evidence for c in visible]
        initial = _majority(answers, default=truth)
        evidence_vote = initial
    elif independence_gate == "minority_check" and conflict and evidence_vote != initial:
        initial = evidence_vote

    if policy == "vote":
        final = initial
    elif policy == "critique":
        final = evidence_vote if conflict and evidence_vote != initial else initial
    else:
        # Conditional gate.  Debate can use evidence only if source and version
        # lineage are inspectable and withdrawal is enforced.  Otherwise it
        # falls back to the visible vote instead of pretending to be independent.
        gates_open = (memory == "governed" and source_gate == "verified"
                      and version_gate in ("versioned", "causal")
                      and retraction_gate == "hard" and independence_gate != "none")
        final = evidence_vote if conflict and gates_open else initial

    contradiction = int(conflict and final == initial and evidence_vote != initial)
    return final, contradiction, independent_used


def run_case(
    case_id: int, rng: random.Random, memory: str, policy: str, *,
    source_gate: str = DEFAULT_GATES["source_gate"],
    version_gate: str = DEFAULT_GATES["version_gate"],
    retraction_gate: str = DEFAULT_GATES["retraction_gate"],
    independence_gate: str = DEFAULT_GATES["independence_gate"],
) -> CaseResult:
    _check("memory", memory, MEMORY_MODES)
    _check("coordination", policy, COORDINATION_MODES)
    _check("source_gate", source_gate, SOURCE_GATES)
    _check("version_gate", version_gate, VERSION_GATES)
    _check("retraction_gate", retraction_gate, RETRACTION_GATES)
    _check("independence_gate", independence_gate, INDEPENDENCE_GATES)
    truth = 1 if rng.random() >= .5 else -1
    claims, revoked, common_error = _make_case(rng, truth)
    # The first-pass baseline is frozen before any v2 correction is published.
    initial = _majority([c.answer for c in claims if c.version == 1], default=truth)
    visible, stale, leak, collapsed, complete = _store_view(
        claims, revoked, memory, source_gate, version_gate, retraction_gate
    )
    final, contradiction, independent = _adjudicate(
        visible, policy, memory, source_gate, version_gate, retraction_gate,
        independence_gate, truth
    )
    wrong_count = sum(c.answer != truth for c in claims)
    return CaseResult(
        case_id=case_id,
        truth=truth,
        common_error=common_error,
        initial_majority=initial,
        final_answer=final,
        initial_correct=initial == truth,
        final_correct=final == truth,
        wrong_consensus=final != truth and wrong_count >= 4,
        unanimous_wrong=final != truth and wrong_count == len(claims),
        correct_to_wrong=initial == truth and final != truth,
        wrong_to_correct=initial != truth and final == truth,
        stale_read=stale,
        retraction_leak=leak,
        # Private reports never share a write target, so disagreement is not a
        # write-write conflict there.  Flat and governed stores expose the
        # competing writes on a shared claim stream.
        write_write_conflict=int(memory != "private" and len({c.answer for c in claims}) > 1),
        contradiction_persistence=contradiction,
        provenance_collapsed=collapsed,
        provenance_complete=complete,
        independent_judgement=independent,
        tokens=6 + (6 if policy == "critique" else 12 if policy == "gated_debate" else 0)
        + (3 if independence_gate == "minority_check" else 6 if independence_gate == "all_agents" else 0),
        latency=1 + (1 if policy == "critique" else 2 if policy == "gated_debate" else 0)
        + int(independence_gate != "none"),
    )


def run_cell(
    memory: str, policy: str, *, cases: int = 30, seed: int = 20261231,
    source_gate: str = DEFAULT_GATES["source_gate"],
    version_gate: str = DEFAULT_GATES["version_gate"],
    retraction_gate: str = DEFAULT_GATES["retraction_gate"],
    independence_gate: str = DEFAULT_GATES["independence_gate"],
) -> dict:
    if type(cases) is not int or cases <= 0:
        raise ValueError("cases must be a positive integer")
    rng = random.Random(seed)
    rows = [run_case(i, rng, memory, policy, source_gate=source_gate,
                     version_gate=version_gate, retraction_gate=retraction_gate,
                     independence_gate=independence_gate) for i in range(cases)]
    values = [asdict(row) for row in rows]
    return {
        "memory": memory,
        "coordination": policy,
        "source_gate": source_gate,
        "version_gate": version_gate,
        "retraction_gate": retraction_gate,
        "independence_gate": independence_gate,
        "cases": cases,
        "seed": seed,
        "accuracy": mean(r.final_correct for r in rows),
        "initial_accuracy": mean(r.initial_correct for r in rows),
        "common_error_rate": mean(r.common_error for r in rows),
        "wrong_consensus_rate": mean(r.wrong_consensus for r in rows),
        "unanimous_wrong_rate": mean(r.unanimous_wrong for r in rows),
        "correct_to_wrong_rate": mean(r.correct_to_wrong for r in rows),
        "wrong_to_correct_rate": mean(r.wrong_to_correct for r in rows),
        "stale_read_rate": mean(r.stale_read > 0 for r in rows),
        "retraction_leak_rate": mean(r.retraction_leak > 0 for r in rows),
        "write_write_conflict_rate": mean(r.write_write_conflict > 0 for r in rows),
        "contradiction_persistence_rate": mean(r.contradiction_persistence > 0 for r in rows),
        "provenance_collapse_rate": mean(r.provenance_collapsed > 0 for r in rows),
        "provenance_completeness": mean(r.provenance_complete for r in rows),
        "independent_judgement_rate": mean(r.independent_judgement > 0 for r in rows),
        "tokens_per_case": mean(r.tokens for r in rows),
        "latency_per_case": mean(r.latency for r in rows),
        "rows": values,
    }


def run_grid(*, cases: int = 30, seed: int = 20261231) -> list[dict]:
    """Run the balanced baseline 3x3 memory by coordination grid."""
    return [run_cell(memory, policy, cases=cases, seed=seed, **DEFAULT_GATES)
            for memory in MEMORY_MODES for policy in COORDINATION_MODES]


def run_gate_grid(*, cases: int = 30, seed: int = 20261231) -> list[dict]:
    """Run all 3^4 gate combinations for the governed debate condition."""
    return [run_cell("governed", "gated_debate", cases=cases, seed=seed,
                     source_gate=s, version_gate=v, retraction_gate=r,
                     independence_gate=i)
            for s, v, r, i in product(SOURCE_GATES, VERSION_GATES,
                                      RETRACTION_GATES, INDEPENDENCE_GATES)]


def run_extended_grid(*, cases: int = 30, seed: int = 20261231) -> list[dict]:
    """Run all memory/policy cells and all gate combinations, 9 x 3^4."""
    return [run_cell(memory, policy, cases=cases, seed=seed,
                     source_gate=s, version_gate=v, retraction_gate=r,
                     independence_gate=i)
            for memory, policy, s, v, r, i in product(
                MEMORY_MODES, COORDINATION_MODES, SOURCE_GATES, VERSION_GATES,
                RETRACTION_GATES, INDEPENDENCE_GATES)]


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fields = [k for k, v in rows[0].items() if k != "rows"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)


def write_outputs(output_dir: str | Path, *, cases: int = 120, seed: int = 20261231) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    baseline = run_grid(cases=cases, seed=seed)
    gates = run_gate_grid(cases=cases, seed=seed)
    _write_csv(baseline, out / "baseline_3x3.csv")
    _write_csv(gates, out / "gate_3x3x3x3.csv")
    summary = {
        "experiment": "exp08_multiagent_shared_memory",
        "synthetic": True,
        "cases_per_cell": cases,
        "seed": seed,
        "baseline_cells": len(baseline),
        "gate_cells": len(gates),
        "metrics": ["common_error_rate", "stale_read_rate", "provenance_collapse_rate",
                     "retraction_leak_rate", "accuracy", "wrong_consensus_rate"],
        "baseline": baseline,
        "gate_grid": gates,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(Path(__file__).parent / "results"))
    parser.add_argument("--cases", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()
    print(json.dumps(write_outputs(args.output, cases=args.cases, seed=args.seed),
                     ensure_ascii=False, indent=2))
