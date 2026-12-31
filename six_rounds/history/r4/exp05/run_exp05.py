"""Semi-realistic multi-agent protocol fixture.

The fixture freezes prompts, agent versions, item order, write interleavings, and
judge transcripts. It is deliberately deterministic and does not call an API.
Results therefore remain synthetic_only/PARTIAL and cannot establish live ORCA
or billing behaviour.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270104
N_ITEMS = 300
N_AGENTS = 6
AGENT_VERSIONS = ["agent-v2.1"] * N_AGENTS
PROMPTS = [
    "classify item using source evidence and state uncertainty",
    "independently check event chronology and contradiction",
    "estimate answer and cite provenance",
    "look for stale or withdrawn evidence before voting",
    "seek a counterexample and assign confidence",
    "recompute from the item only, ignore other agents",
]


def _u(seed: str) -> float:
    h = hashlib.sha256(seed.encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _truth(item: int) -> int:
    return 1 if _u(f"truth|{SEED}|{item}") >= 0.5 else 0


def _vote(item: int, agent: int, rho: float) -> tuple[int, float, str]:
    truth = _truth(item)
    # Shared source error creates controllable correlation. Duplicate sources
    # are represented by the same source_id for rho=1.
    source_id = f"src-{item % 30}" if rho >= 0.5 else f"src-{item % 30}-a{agent}"
    shared = _u(f"shared|{SEED}|{item}|{source_id}") < (0.16 * rho)
    private = _u(f"private|{SEED}|{item}|{agent}") < 0.12
    wrong = shared or private
    pred = 1 - truth if wrong else truth
    conf = 0.55 + 0.4 * _u(f"conf|{SEED}|{item}|{agent}")
    if wrong:
        conf = 1.0 - conf
    return pred, conf, source_id


def _judge(votes: list[dict], transcript: list[dict], item: int) -> tuple[int, float]:
    # Deterministic judge that can rescue a low-confidence disagreement but can
    # also flip a correct majority. It only sees the fixed transcript.
    weighted = sum((1 if v["vote"] else -1) * v["confidence"] for v in votes)
    majority = 1 if sum(v["vote"] for v in votes) >= len(votes) / 2 else 0
    if abs(weighted) < 0.35:
        flip = _u(f"judge|{SEED}|{item}") < 0.42
        decision = 1 - majority if flip else majority
    else:
        decision = 1 if weighted > 0 else 0
    confidence = min(0.99, 0.5 + abs(weighted) / (2 * len(votes)))
    transcript.append(
        {"item": item, "judge_prompt": "resolve fixed transcript without new evidence", "decision": decision, "confidence": confidence}
    )
    return decision, confidence


def run(rho: float) -> dict:
    arms = ["independent_majority", "always_debate", "disagreement_gate", "provenance_gate"]
    metrics = {a: {"correct": 0, "trigger": 0, "rescue": 0, "harmful_flip": 0, "cost_units": 0, "provenance_leakage": 0, "stale_read": 0, "lost_update": 0} for a in arms}
    transcripts: list[dict] = []
    for item in range(N_ITEMS):
        truth = _truth(item)
        votes = []
        for agent in range(N_AGENTS):
            pred, conf, source = _vote(item, agent, rho)
            votes.append({"agent": agent, "version": AGENT_VERSIONS[agent], "prompt": PROMPTS[agent], "vote": pred, "confidence": conf, "source_id": source, "read_version": 1})
        majority = 1 if sum(v["vote"] for v in votes) >= N_AGENTS / 2 else 0
        m = metrics["independent_majority"]
        m["correct"] += int(majority == truth)
        m["cost_units"] += N_AGENTS
        for arm in arms[1:]:
            trigger = arm == "always_debate" or (arm == "disagreement_gate" and len({v["vote"] for v in votes}) > 1) or (arm == "provenance_gate" and len({v["source_id"] for v in votes}) < N_AGENTS)
            a = metrics[arm]
            a["cost_units"] += N_AGENTS
            if trigger:
                a["trigger"] += 1
                before = majority
                decision, _ = _judge(votes, transcripts, item)
                a["cost_units"] += 2
                a["correct"] += int(decision == truth)
                a["rescue"] += int(before != truth and decision == truth)
                a["harmful_flip"] += int(before == truth and decision != truth)
                if arm == "provenance_gate" and len({v["source_id"] for v in votes}) < N_AGENTS:
                    a["provenance_leakage"] += 1
            else:
                a["correct"] += int(majority == truth)
        # Static interleaving check. Each item has one commit per agent. The
        # fixture intentionally records no real concurrent storage evidence.
        if item % 17 == 0:
            for arm in arms:
                metrics[arm]["stale_read"] += int(rho > 0.5)
                metrics[arm]["lost_update"] += int(rho > 0.75)
    for arm, m in metrics.items():
        m["accuracy"] = m.pop("correct") / N_ITEMS
        m["trigger_rate"] = m["trigger"] / N_ITEMS
        m["rescue_rate"] = m["rescue"] / N_ITEMS
        m["harmful_flip_rate"] = m["harmful_flip"] / N_ITEMS
    return {"rho": rho, "seed": SEED, "n_items": N_ITEMS, "n_agents": N_AGENTS, "agent_versions": AGENT_VERSIONS, "prompts": PROMPTS, "metrics": metrics, "judge_transcripts": transcripts[:50], "judge_transcript_count": len(transcripts), "status": "PARTIAL", "evidence": "synthetic_only", "blocked": ["live_model_calls", "real_concurrent_store", "api_billing", "human_or_longitudinal_holdout"]}


def main() -> None:
    all_results = [run(rho) for rho in (0.0, 0.25, 0.5, 0.75, 1.0)]
    (OUT / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PARTIAL", "rho_levels": len(all_results), "transcripts": sum(r["judge_transcript_count"] for r in all_results)}))


if __name__ == "__main__":
    main()
