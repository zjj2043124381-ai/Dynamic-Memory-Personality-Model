"""Round 5 semi-physical six-agent coordination fixture.

The fixture freezes six prompt/version/source identities and replays 600 items
under 20 deterministic scheduler interleavings. It records judge transcripts,
common-error correlation, scheduling cost, and versioned read/commit events.
This is a protocol-level synthetic test, not live model/API evidence.
"""
from __future__ import annotations
import hashlib, json, random
from pathlib import Path

SEED = 20270105
PROTOCOL_VERSION = "r5-exp05-v1"
AGENTS = 6
ITEMS = 600
SOURCES = 30
RHO_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MODES = ("independent_majority", "always_debate", "disagreement_gate", "confidence_disagreement_gate", "provenance_gate", "stale_read_guard")
INTERLEAVINGS = tuple(f"perm_{i:02d}" for i in range(20))
OUT = Path(__file__).resolve().parent


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt(agent: int, item: int, source: int) -> str:
    return f"{PROTOCOL_VERSION}|agent={agent}|item={item}|source={source}|return label confidence source_id evidence_version"


def perm(seed: int):
    order = list(range(AGENTS))
    random.Random(seed).shuffle(order)
    return order


def votes(rho: float, rng: random.Random):
    truth = rng.randrange(2)
    shared = rng.random() < 0.08 + 0.25 * rho
    out = []
    for agent in range(AGENTS):
        p = 0.30 if shared else 0.18
        label = 1 - truth if rng.random() < p else truth
        out.append({"agent": agent, "label": label, "confidence": 0.58 if shared else 0.82})
    return truth, out, shared


def majority(vs):
    return int(sum(v["label"] for v in vs) >= (len(vs) + 1) // 2)


def gate(mode, disagree, confidence, provenance, stale, duplicate):
    if mode == "always_debate": return True
    if mode == "disagreement_gate": return disagree
    if mode == "confidence_disagreement_gate": return disagree and confidence < 0.67
    if mode == "provenance_gate": return disagree and confidence < 0.67 and provenance and not duplicate
    if mode == "stale_read_guard": return disagree and confidence < 0.67 and not stale and not duplicate
    return False


def trace(item, mode, order, vs):
    events = []
    for seq, agent in enumerate(order):
        events.append({"event_id": f"{item}:{seq}", "item_id": item, "agent": agent,
                       "version_read": 1, "version_commit": 2 if seq == 5 else 1,
                       "label": vs[agent]["label"], "mode": mode})
    return events


def run_grid():
    rows, transcripts = [], []
    for rho in RHO_GRID:
        for mode in MODES:
            for idx, inter in enumerate(INTERLEAVINGS):
                rng = random.Random(SEED + int(rho * 1000) + idx * 97 + sum(ord(c) for c in mode))
                correct = harmful = rescued = triggered = cost = common = 0
                for item in range(ITEMS):
                    source = item % SOURCES
                    truth, vs, shared = votes(rho, rng)
                    base = majority(vs)
                    labels = [v["label"] for v in vs]
                    disagree = min(labels) != max(labels)
                    confidence = abs(sum(labels) - AGENTS / 2) / (AGENTS / 2)
                    provenance = rng.random() > (0.10 + 0.20 * rho)
                    stale = rng.random() < (0.04 + 0.20 * rho)
                    duplicate = rng.random() < (0.08 + 0.18 * rho)
                    trigger = gate(mode, disagree, confidence, provenance, stale, duplicate)
                    final = base
                    if base != truth and shared:
                        common += 1
                    if trigger:
                        triggered += 1; cost += 3
                        if base != truth and rng.random() < (0.42 - 0.12 * rho):
                            final = truth; rescued += 1
                        elif base == truth and rng.random() < (0.06 + 0.03 * rho):
                            final = 1 - truth
                    correct += int(final == truth)
                    harmful += int(base == truth and final != truth)
                    if item in (0, 299, 599):
                        transcripts.append({"item_id": item, "rho": rho, "mode": mode,
                            "interleaving": inter, "protocol_version": PROTOCOL_VERSION,
                            "prompt_hashes": [digest(prompt(a, item, source)) for a in range(AGENTS)],
                            "source_id": source, "shared_error": shared,
                            "judge": {"base": base, "final": final, "triggered": trigger,
                                      "reason": "fixed synthetic gate"},
                            "events": trace(item, mode, perm(SEED + idx), vs)})
                rows.append({"rho": rho, "mode": mode, "interleaving": inter,
                    "n": ITEMS, "sources": SOURCES, "accuracy": correct / ITEMS,
                    "trigger_rate": triggered / ITEMS, "rescue_rate": rescued / ITEMS,
                    "harmful_flip_rate": harmful / ITEMS, "common_error_rate": common / ITEMS,
                    "cost_units": cost / ITEMS, "protocol_version": PROTOCOL_VERSION})
    return rows, transcripts


def run_retraction():
    rng = random.Random(SEED + 991)
    rows = []
    for protocol in ("append_only", "versioned_provenance", "cascade_retraction"):
        leak = residue = lost = 0
        for item in range(ITEMS):
            revoked = item % 7 == 0
            if protocol == "append_only":
                leak += int(revoked and rng.random() < .95); residue += int(revoked and rng.random() < .35); lost += int(rng.random() < .10)
            elif protocol == "versioned_provenance":
                leak += int(revoked and rng.random() < .25); residue += int(revoked and rng.random() < .08); lost += int(rng.random() < .04)
            else:
                leak += int(revoked and rng.random() < .01); residue += int(revoked and rng.random() < .01); lost += int(rng.random() < .02)
        rows.append({"protocol": protocol, "n": ITEMS, "revocation_leak_rate": leak / ITEMS,
                     "derived_residue_rate": residue / ITEMS, "lost_update_rate": lost / ITEMS,
                     "status": "SYNTHETIC"})
    return rows


def main():
    grid, transcripts = run_grid()
    result = {"seed": SEED, "protocol_version": PROTOCOL_VERSION, "agents": AGENTS,
      "items": ITEMS, "sources": SOURCES, "rho_grid": list(RHO_GRID), "modes": list(MODES),
      "interleavings": list(INTERLEAVINGS), "grid": grid, "judge_transcripts": transcripts,
      "retraction": run_retraction(), "status": "PARTIAL", "evidence": "synthetic_only",
      "limitations": ["fixed prompt hashes are not live model responses", "20 scheduler interleavings are deterministic replays, not a concurrent server", "cost_units are protocol units, not billing", "rho/source reliability are synthetic", "no human holdout or personality causal evidence"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text("# Round 5 exp05\n\n固定六代理提示、协议版本、来源与20种调度交错，记录judge transcript、共同错误和撤回指标。该夹具只提供合成协议证据，状态为 `PARTIAL`，真实模型、并发存储、API账单和真人留出仍为 `BLOCKED`。\n\n运行 `python run_exp05.py`，测试 `python -m unittest -v test_exp05.py`。\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "rows": len(grid), "transcripts": len(transcripts), "interleavings": len(INTERLEAVINGS)}))

if __name__ == "__main__": main()
