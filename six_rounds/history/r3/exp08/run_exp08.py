"""Round 3 ORCA-style coordination stress test.

Synthetic protocol fixture only. It does not call live models, run concurrent
servers, or measure billing. Every conclusion remains PARTIAL/synthetic_only.
"""
from __future__ import annotations
import json, random
from pathlib import Path

SEED = 20270103
N = 16000
AGENTS = 6
RHO_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MODES = (
    "independent_majority", "always_debate", "disagreement_only",
    "confidence_disagreement", "provenance_gate", "stale_read_guard",
)
OUT = Path(__file__).resolve().parent


def correlated_votes(rho: float, rng: random.Random):
    truth = rng.randrange(2)
    # Shared error rises with rho. Each agent also has independent noise.
    common_error = rng.random() < (0.08 + 0.25 * rho)
    votes = []
    for _ in range(AGENTS):
        p = 0.30 if common_error else 0.18
        votes.append(1 - truth if rng.random() < p else truth)
    return truth, votes


def majority(votes):
    return int(sum(votes) >= (len(votes) + 1) // 2)


def gate(mode: str, disagree: bool, confidence: float,
         provenance_complete: bool, stale: bool, duplicate_source: bool):
    if mode == "always_debate":
        return True
    if mode == "disagreement_only":
        return disagree
    if mode == "confidence_disagreement":
        return disagree and confidence < 0.67
    if mode == "provenance_gate":
        return disagree and confidence < 0.67 and provenance_complete and not duplicate_source
    if mode == "stale_read_guard":
        return disagree and confidence < 0.67 and not stale and not duplicate_source
    return False


def run_grid():
    rows = []
    for rho in RHO_GRID:
        for mode in MODES:
            rng = random.Random(SEED + int(rho * 1000) + len(mode) * 31)
            correct = harmful = rescued = triggered = cost = 0
            provenance_leaks = stale_reads = duplicate_sources = 0
            for _ in range(N):
                truth, votes = correlated_votes(rho, rng)
                base = majority(votes)
                disagree = min(votes) != max(votes)
                confidence = abs(sum(votes) - AGENTS / 2) / (AGENTS / 2)
                provenance_complete = rng.random() > (0.10 + 0.20 * rho)
                stale = rng.random() < (0.04 + 0.20 * rho)
                duplicate_source = rng.random() < (0.08 + 0.18 * rho)
                provenance_leaks += int(duplicate_source and provenance_complete)
                stale_reads += int(stale)
                duplicate_sources += int(duplicate_source)
                trigger = gate(mode, disagree, confidence, provenance_complete,
                               stale, duplicate_source)
                final = base
                if trigger:
                    triggered += 1
                    cost += 3
                    # A conditional debate is an explicit synthetic channel.
                    if base != truth and rng.random() < (0.42 - 0.12 * rho):
                        final = truth
                        rescued += 1
                    elif base == truth and rng.random() < (0.06 + 0.03 * rho):
                        final = 1 - truth
                correct += int(final == truth)
                harmful += int(base == truth and final != truth)
            rows.append({
                "rho": rho, "mode": mode, "n": N,
                "accuracy": correct / N,
                "trigger_rate": triggered / N,
                "rescue_rate": rescued / N,
                "harmful_flip_rate": harmful / N,
                "cost_units": cost / N,
                "provenance_leak_rate": provenance_leaks / N,
                "stale_read_rate": stale_reads / N,
                "duplicate_source_rate": duplicate_sources / N,
            })
    return rows


def run_retraction_and_concurrency():
    rng = random.Random(SEED + 77)
    rows = []
    for protocol in ("append_only", "versioned_provenance", "versioned_retraction"):
        leaks = lost_updates = derived_residue = 0
        for i in range(N):
            revoked = i % 7 == 0
            if protocol == "append_only":
                stale = rng.random() < 0.16
                lost = rng.random() < 0.10
                residue = revoked and rng.random() < 0.35
            elif protocol == "versioned_provenance":
                stale = rng.random() < 0.04
                lost = rng.random() < 0.025
                residue = revoked and rng.random() < 0.08
            else:
                stale = rng.random() < 0.03
                lost = rng.random() < 0.022
                residue = revoked and rng.random() < 0.02
            if revoked and protocol == "append_only":
                stale = True
            leaks += int(revoked and stale)
            lost_updates += int(lost)
            derived_residue += int(residue)
        rows.append({
            "protocol": protocol, "n": N,
            "revocation_leak_rate": leaks / N,
            "lost_update_rate": lost_updates / N,
            "derived_residue_rate": derived_residue / N,
            "status": "SYNTHETIC",
        })
    return rows


def main():
    result = {
        "seed": SEED, "agents": AGENTS, "cases_per_cell": N,
        "rho_grid": list(RHO_GRID), "modes": list(MODES),
        "grid": run_grid(),
        "concurrency_retraction": run_retraction_and_concurrency(),
        "status": "PARTIAL", "evidence": "synthetic_only",
        "limitations": [
            "no live model transcripts or real six-agent execution",
            "no real concurrent writes or server scheduling",
            "cost_units are protocol units, not API billing",
            "rho, provenance, stale-read and duplicate-source rates are synthetic",
            "no human or external held-out validation",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
