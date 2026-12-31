"""Synthetic stress test for memory pollution, forgetting, freezing, and recovery.
This is a mechanism-level fixture, not human data. It preserves BLOCKED/PARTIAL status.
"""
from __future__ import annotations
import json, math, random
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Memory:
    value: float
    weight: float = 1.0
    active: bool = True
    frozen: bool = False
    source: str = "initial"
    revision: int = 0


def run(seed: int = 20261231, n: int = 800, switch_at: int = 280, noise_start: int = 510):
    rng = random.Random(seed)
    # Truth changes once. A misleading event is injected before the switch.
    truth = 1.0
    memories = {
        "retain": Memory(1.0),
        "delete": Memory(1.0),
        "freeze": Memory(1.0),
        "recover": Memory(1.0),
    }
    stats = {k: {"loss": 0.0, "new_info_loss": 0.0, "pollution": 0, "false_recovery": 0, "recoveries": 0} for k in memories}
    for t in range(n):
        if t == switch_at:
            truth = -1.0
        # event observation has a transient misleading burst after the switch
        observed = truth
        if noise_start <= t < noise_start + 24:
            observed = -truth if (t - noise_start) % 3 == 0 else truth
        for name, mem in memories.items():
            pred = mem.value * mem.weight if mem.active else 0.0
            err = (pred - truth) ** 2
            stats[name]["loss"] += err
            # New information is lost when a stale memory remains active with high confidence.
            if t >= switch_at and pred * truth < 0:
                stats[name]["new_info_loss"] += 1.0
                stats[name]["pollution"] += 1
            # Mechanisms
            if name == "retain":
                # always write, including transient noise
                mem.value = 0.85 * mem.value + 0.15 * observed
            elif name == "delete":
                if t == switch_at:
                    mem.active = False
                if not mem.active and t == switch_at + 1:
                    mem.value = observed; mem.active = True
            elif name == "freeze":
                # freeze on first contradiction, then cautiously unfreeze after 16 consistent events
                if t >= switch_at and observed != mem.value and not mem.frozen:
                    mem.frozen = True; mem.active = False
                if mem.frozen and t >= switch_at + 16 and observed == truth:
                    mem.frozen = False; mem.active = True; mem.value = observed
                if mem.active:
                    mem.value = 0.90 * mem.value + 0.10 * observed
            elif name == "recover":
                # decay stale weight, recover after evidence threshold, but can false-recover during noise
                if t >= switch_at and observed != mem.value:
                    mem.weight *= 0.92
                if mem.weight < 0.45 and t < noise_start:
                    mem.active = False
                if not mem.active and t >= switch_at + 20:
                    # restore only after 20 events, using current observation
                    mem.active = True; mem.weight = 0.55; mem.value = observed
                    stats[name]["recoveries"] += 1
                if t >= noise_start and t < noise_start + 24 and mem.active and observed != truth:
                    stats[name]["false_recovery"] += 1
                if mem.active:
                    mem.value = 0.88 * mem.value + 0.12 * observed
            mem.revision += 1
    for name in stats:
        stats[name]["mean_loss"] = stats[name]["loss"] / n
        stats[name]["new_info_loss_rate"] = stats[name]["new_info_loss"] / max(1, n - switch_at)
        stats[name]["pollution_rate"] = stats[name]["pollution"] / max(1, n - switch_at)
    return {"seed": seed, "n": n, "switch_at": switch_at, "noise_start": noise_start, "strategies": stats}


def main():
    out = Path(__file__).with_name("report.json")
    result = run()
    result["status"] = "PARTIAL"
    result["evidence"] = "synthetic_only"
    result["blocked"] = ["no human longitudinal data", "no held-out participant validation", "no causal claim about personality"]
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
