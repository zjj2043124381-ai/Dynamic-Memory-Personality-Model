"""Round 6 final multi-agent coordination stress fixture.

This run freezes six agent prompts and a protocol version, then replays the
same item under controlled source correlation and scheduler interleavings.
It writes judge transcripts and provenance fields so the protocol can later be
replaced by real model calls without changing the analysis schema. It is not a
live model, concurrency, or billing experiment. Results therefore remain
PARTIAL/synthetic_only.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SEED = 20270106
PROTOCOL_VERSION = "r6-exp10-v1"
AGENTS = 6
ITEMS = 600
SOURCES = 30
RHO_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MODES = (
    "independent_majority",
    "always_debate",
    "disagreement_gate",
    "confidence_disagreement_gate",
    "provenance_gate",
    "stale_read_guard",
)
INTERLEAVINGS = ("serial", "a_b_c", "b_a_c", "a_c_b", "c_a_b")
PROMPT_TEMPLATE = (
    "{version}|agent={agent}|item={item}|source={source}|"
    "return label, confidence, source_id, evidence_version"
)
OUT = Path(__file__).resolve().parent


def fixed_prompt(agent: int, item: int, source: int) -> str:
    return PROMPT_TEMPLATE.format(
        version=PROTOCOL_VERSION, agent=agent, item=item, source=source
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def correlated_votes(rho: float, rng: random.Random):
    truth = rng.randrange(2)
    shared_error = rng.random() < (0.08 + 0.25 * rho)
    votes = []
    for agent in range(AGENTS):
        p_error = 0.30 if shared_error else 0.18
        label = 1 - truth if rng.random() < p_error else truth
        votes.append({"agent": agent, "label": label,
                      "confidence": 0.58 if shared_error else 0.82})
    return truth, votes, shared_error


def majority(votes):
    return int(sum(v["label"] for v in votes) >= (len(votes) + 1) // 2)


def gate(mode, disagree, confidence, provenance_complete, stale, duplicate_source):
    if mode == "always_debate":
        return True
    if mode == "disagreement_gate":
        return disagree
    if mode == "confidence_disagreement_gate":
        return disagree and confidence < 0.67
    if mode == "provenance_gate":
        return disagree and confidence < 0.67 and provenance_complete and not duplicate_source
    if mode == "stale_read_guard":
        return disagree and confidence < 0.67 and not stale and not duplicate_source
    return False


def scheduler_trace(item: int, mode: str, interleaving: str, votes):
    """Return deterministic read/commit events for audit and replay."""
    orders = {
        "serial": list(range(AGENTS)),
        "a_b_c": [0, 1, 2, 3, 4, 5],
        "b_a_c": [3, 4, 5, 0, 1, 2],
        "a_c_b": [0, 1, 4, 5, 2, 3],
        "c_a_b": [4, 5, 0, 1, 2, 3],
    }
    events = []
    for seq, agent in enumerate(orders[interleaving]):
        events.append({
            "event_id": f"{item}:{seq}", "item_id": item,
            "agent": agent, "version_read": 1,
            "version_commit": 2 if seq == len(orders[interleaving]) - 1 else 1,
            "label": votes[agent]["label"], "mode": mode,
        })
    return events


def run_grid():
    rows, transcripts = [], []
    for rho in RHO_GRID:
        for mode in MODES:
            for interleaving in INTERLEAVINGS:
                stable = int(digest(f"{mode}|{interleaving}")[:8], 16)
                rng = random.Random(SEED + int(rho * 1000) + stable)
                correct = harmful = rescued = triggered = cost = 0
                agent_correct = [0] * AGENTS
                for item in range(ITEMS):
                    source = item % SOURCES
                    truth, votes, shared_error = correlated_votes(rho, rng)
                    base = majority(votes)
                    for v in votes:
                        agent_correct[v["agent"]] += int(v["label"] == truth)
                    labels = [v["label"] for v in votes]
                    disagree = min(labels) != max(labels)
                    confidence = abs(sum(labels) - AGENTS / 2) / (AGENTS / 2)
                    provenance_complete = rng.random() > (0.10 + 0.20 * rho)
                    stale = rng.random() < (0.04 + 0.20 * rho)
                    duplicate_source = rng.random() < (0.08 + 0.18 * rho)
                    trigger = gate(mode, disagree, confidence, provenance_complete,
                                   stale, duplicate_source)
                    final = base
                    if trigger:
                        triggered += 1
                        cost += 3
                        if base != truth and rng.random() < (0.42 - 0.12 * rho):
                            final = truth
                            rescued += 1
                        elif base == truth and rng.random() < (0.06 + 0.03 * rho):
                            final = 1 - truth
                    correct += int(final == truth)
                    harmful += int(base == truth and final != truth)
                    prompt_hashes = [digest(fixed_prompt(a, item, source))
                                     for a in range(AGENTS)]
                    transcripts.append({
                        "transcript_seq": len(transcripts),
                        "item_id": item, "rho": rho, "mode": mode,
                        "interleaving": interleaving,
                        "protocol_version": PROTOCOL_VERSION,
                        "prompt_hashes": prompt_hashes,
                        "votes": votes,
                        "judge": {"base": base, "final": final,
                                  "triggered": trigger,
                                  "reason": "disagreement/provenance/staleness gate"},
                        "events": scheduler_trace(item, mode, interleaving, votes),
                        "source_id": source, "shared_error": shared_error,
                    })
                rows.append({
                    "rho": rho, "mode": mode, "interleaving": interleaving,
                    "n": ITEMS, "sources": SOURCES,
                    "accuracy": correct / ITEMS,
                    "trigger_rate": triggered / ITEMS,
                    "rescue_rate": rescued / ITEMS,
                    "harmful_flip_rate": harmful / ITEMS,
                    "cost_units": cost / ITEMS,
                    "worst_agent_accuracy": min(agent_correct) / ITEMS,
                    "mean_agent_accuracy": sum(agent_correct) / (AGENTS * ITEMS),
                    "protocol_version": PROTOCOL_VERSION,
                })
    return rows, transcripts


def run_retraction():
    rng = random.Random(SEED + 91)
    rows = []
    for protocol in ("append_only", "versioned_provenance", "versioned_retraction"):
        leaks = lost = residue = 0
        for item in range(ITEMS):
            revoked = item % 7 == 0
            if protocol == "append_only":
                leak = revoked and rng.random() < 0.95
                lost_update = rng.random() < 0.10
                derived = revoked and rng.random() < 0.35
            elif protocol == "versioned_provenance":
                leak = revoked and rng.random() < 0.25
                lost_update = rng.random() < 0.04
                derived = revoked and rng.random() < 0.08
            else:
                leak = revoked and rng.random() < 0.01
                lost_update = rng.random() < 0.02
                derived = revoked and rng.random() < 0.01
            leaks += int(leak); lost += int(lost_update); residue += int(derived)
        rows.append({"protocol": protocol, "n": ITEMS,
                     "revocation_leak_rate": leaks / ITEMS,
                     "lost_update_rate": lost / ITEMS,
                     "derived_residue_rate": residue / ITEMS,
                     "status": "SYNTHETIC"})
    return rows


def main():
    grid, transcripts = run_grid()
    result = {
        "seed": SEED, "protocol_version": PROTOCOL_VERSION,
        "agents": AGENTS, "items": ITEMS, "sources": SOURCES,
        "rho_grid": list(RHO_GRID), "modes": list(MODES),
        "interleavings": list(INTERLEAVINGS), "grid": grid,
        "judge_transcripts": transcripts,
        "retraction": run_retraction(),
        "status": "PARTIAL", "evidence": "synthetic_only",
        "limitations": [
            "fixed prompts are hashes in a local protocol fixture, not live model responses",
            "scheduler traces are deterministic replays, not concurrent servers",
            "cost_units are protocol units, not API billing",
            "rho and source reliability are synthetic",
            "all transcripts are deterministic fixtures, not live model receipts",
            "no human, external, or personality-causal validation",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# Round 6 exp10\n\n"
        "最终多智能体协作压力夹具，固定六个提示模板、协议版本、来源和调度交错，并保留完整transcript，"
        "记录 judge transcript 与撤回指标。没有真实模型回执、实时并发或账单证据，"
        "因此状态为 `PARTIAL`，外部协作结论保持 `BLOCKED`。\n\n"
        "运行 `python run_exp10.py`，测试使用 `python -m unittest -v test_exp10.py`。\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": result["status"], "rows": len(grid),
                      "transcripts": len(transcripts)}, indent=2))


if __name__ == "__main__":
    main()

