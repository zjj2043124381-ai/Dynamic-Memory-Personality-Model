"""Minimal seven-module dynamic-memory state machine and 2^3 ablation.

This is a deterministic synthetic fixture. It is intended to test protocol and
state transitions, not to claim human-data performance.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib, json, math, random
from pathlib import Path

SEED = 20270101

@dataclass
class Memory:
    key: str
    value: float
    trust: float = 0.5
    weight: float = 1.0
    active: bool = True
    revision: int = 0

class DynamicMemory:
    def __init__(self, *, read=True, trust=True, write=True, forget=True, recover=True,
                 seed: int = SEED, budget: int = 24):
        self.flags = dict(read=read, trust=trust, write=write, forget=forget, recover=recover)
        self.rng = random.Random(seed)
        self.budget = budget
        self.reads = 0
        self.mem = {"habit": Memory("habit", 0.0, trust=0.7),
                    "context": Memory("context", 0.0, trust=0.6),
                    "recent": Memory("recent", 0.0, trust=0.5)}
        self.events = []

    def _event(self, kind, **extra):
        self.events.append({"step": len(self.events), "kind": kind, **extra})

    def read(self, cue: float):
        if not self.flags["read"] or self.reads >= self.budget:
            self._event("read_skip", cue=cue)
            return 0.0
        self.reads += 1
        # retrieval score is deterministic and bounded
        vals = [m.value * m.weight * (m.trust if self.flags["trust"] else 1.0)
                for m in self.mem.values() if m.active]
        out = sum(vals) / max(1, len(vals))
        self._event("read", cue=cue, value=out, reads=self.reads)
        return out

    def write(self, target: float, cue: float):
        if not self.flags["write"]:
            self._event("write_skip", target=target)
            return
        slot = self.mem["recent"] if abs(cue) > 0.5 else self.mem["context"]
        old = slot.value
        slot.value = 0.75 * slot.value + 0.25 * target
        slot.revision += 1
        if self.flags["trust"]:
            slot.trust = min(1.0, max(0.0, 0.85 * slot.trust + 0.15 * (1.0 - abs(target - old))))
        self._event("write", key=slot.key, old=old, new=slot.value, revision=slot.revision)

    def forget(self, error: float):
        if not self.flags["forget"]:
            self._event("forget_skip", error=error)
            return
        # Downweight persistently poor slots, preserving provenance for recovery.
        for m in self.mem.values():
            if abs(error) > 0.6:
                m.weight *= 0.8
                self._event("forget", key=m.key, weight=m.weight)

    def recover(self, cue: float):
        if not self.flags["recover"]:
            self._event("recover_skip", cue=cue)
            return
        for m in self.mem.values():
            if not m.active and m.trust > 0.6:
                m.active = True
                self._event("recover", key=m.key)

    def step(self, target: float, cue: float):
        recalled = self.read(cue)
        pred = max(-1.0, min(1.0, recalled))
        error = target - pred
        self.write(target, cue)
        self.forget(error)
        self.recover(cue)
        return pred, error

def run(seed=SEED, budget=24):
    rng = random.Random(seed)
    outcomes = []
    for mask in range(8):
        flags = {"read": bool(mask & 1), "trust": bool(mask & 2), "write": bool(mask & 4),
                 "forget": True, "recover": True}
        model = DynamicMemory(**flags, seed=seed, budget=budget)
        losses = []
        for i in range(32):
            cue = -1.0 if i < 16 else 1.0
            target = cue + rng.gauss(0, 0.08)
            _, err = model.step(target, cue)
            losses.append(err * err)
        outcomes.append({"mask": mask, "flags": flags, "mse": sum(losses) / len(losses),
                         "reads": model.reads, "event_count": len(model.events)})
    return {"seed": seed, "budget": budget, "n_steps": 32, "status": "PARTIAL",
            "synthetic_only": True, "outcomes": outcomes}

def main():
    out = Path(__file__).with_name("results.json")
    result = run()
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(json.dumps({"output": str(out), "sha256": digest, "status": result["status"]}))

if __name__ == "__main__":
    main()
