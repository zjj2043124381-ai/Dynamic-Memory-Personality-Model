"""Synthetic ORCA-style multi-agent memory protocol stress test.

This is a protocol fixture only. It does not run live models or prove API
concurrency. Results are therefore marked PARTIAL.
"""
from __future__ import annotations
import json, random
from pathlib import Path

SEED = 20270102
N = 12000
AGENTS = 6
OUT = Path(__file__).resolve().parent
MODES = ("independent_majority", "always_debate", "disagreement_only",
         "confidence_disagreement", "provenance_gate", "stale_read_guard")


def correlated_votes(rho: float, rng: random.Random):
    truth = rng.randrange(2)
    common = rng.random() < (0.08 + 0.25 * rho)
    votes = []
    for _ in range(AGENTS):
        p = 0.28 if common else 0.18
        votes.append(1 - truth if rng.random() < p else truth)
    return truth, votes


def majority(votes):
    return int(sum(votes) >= (len(votes) + 1) // 2)


def run_grid():
    rows = []
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        for mode in MODES:
            rng = random.Random(SEED + int(rho * 1000) + len(mode) * 17)
            correct = harmful = rescued = triggered = cost = 0
            for _ in range(N):
                truth, votes = correlated_votes(rho, rng)
                base = majority(votes)
                disagree = min(votes) != max(votes)
                confidence = abs(sum(votes) - AGENTS / 2) / (AGENTS / 2)
                provenance_complete = rng.random() > (0.10 + 0.20 * rho)
                stale = rng.random() < (0.04 + 0.20 * rho)
                if mode == "always_debate":
                    trigger = True
                elif mode == "disagreement_only":
                    trigger = disagree
                elif mode == "confidence_disagreement":
                    trigger = disagree and confidence < 0.67
                elif mode == "provenance_gate":
                    trigger = disagree and confidence < 0.67 and provenance_complete
                elif mode == "stale_read_guard":
                    trigger = disagree and confidence < 0.67 and not stale
                else:
                    trigger = False
                final = base
                if trigger:
                    triggered += 1
                    cost += 3
                    # Conditional debate is a synthetic rescue/error channel.
                    if base != truth and rng.random() < (0.42 - 0.12 * rho):
                        final = truth
                        rescued += 1
                    elif base == truth and rng.random() < (0.06 + 0.03 * rho):
                        final = 1 - truth
                correct += final == truth
                harmful += base == truth and final != truth
            rows.append({"rho": rho, "mode": mode, "n": N,
                         "accuracy": correct / N,
                         "trigger_rate": triggered / N,
                         "rescue_rate": rescued / N,
                         "harmful_flip_rate": harmful / N,
                         "cost_units": cost / N})
    return rows


def run_concurrency_and_retraction():
    rng = random.Random(SEED + 77)
    rows = []
    for protocol in ("append_only", "versioned_provenance", "versioned_retraction"):
        leaks = lost_updates = 0
        for i in range(N):
            revoked = i % 7 == 0
            stale = rng.random() < (0.16 if protocol == "append_only" else 0.04)
            lost = rng.random() < (0.10 if protocol == "append_only" else 0.025)
            if revoked and protocol == "append_only":
                stale = True
            if revoked and stale:
                leaks += 1
            lost_updates += lost
        rows.append({"protocol": protocol, "n": N,
                     "revocation_leak_rate": leaks / N,
                     "lost_update_rate": lost_updates / N,
                     "status": "SYNTHETIC"})
    return rows


if __name__ == "__main__":
    result = {"seed": SEED, "agents": AGENTS, "cases_per_cell": N,
              "grid": run_grid(), "concurrency_retraction": run_concurrency_and_retraction(),
              "status": "PARTIAL", "evidence": "synthetic_only",
              "limitations": ["no live model transcripts", "no real concurrent writes",
                              "cost_units are protocol units, not API billing",
                              "rho is a synthetic common-error parameter"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
