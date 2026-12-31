"""Second-round synthetic state machine with explicit seven-module actions.

This fixture adds read, trust, write, compare, forget, recover and contact
signals, plus hysteresis for pausing and restoring memory. It is protocol
validation only and remains PARTIAL/synthetic_only.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, random

SEED = 20270102

@dataclass
class Memory:
    key: str
    value: float
    trust: float
    weight: float = 1.0
    active: bool = True
    revision: int = 0
    suppressed_steps: int = 0

class SevenModuleController:
    """Deterministic controller with explicit actions and pause/recover hysteresis."""
    MODULES = ("contact", "read", "compare", "trust", "write", "forget", "recover")
    def __init__(self, *, read=True, trust=True, write=True, forget=True, recover=True,
                 compare=True, seed=SEED, budget=24, pause_threshold=0.62,
                 recover_threshold=0.78, recover_patience=2):
        self.flags = dict(contact=True, read=read, compare=compare, trust=trust,
                          write=write, forget=forget, recover=recover)
        self.rng = random.Random(seed)
        self.seed, self.budget = seed, budget
        self.pause_threshold = pause_threshold
        self.recover_threshold = recover_threshold
        self.recover_patience = recover_patience
        self.reads = 0
        self.events: list[dict] = []
        self.mem = {"habit": Memory("habit", 0.0, 0.70),
                    "context": Memory("context", 0.0, 0.60),
                    "recent": Memory("recent", 0.0, 0.50)}
        self.stable_good = 0

    def _event(self, action, **extra):
        self.events.append({"step": len(self.events), "action": action, **extra})

    def contact(self, cue: float) -> bool:
        score = min(1.0, abs(cue))
        allowed = self.flags["contact"] and score >= 0.05
        self._event("contact", cue=cue, score=score, allowed=allowed)
        return allowed

    def compare(self, cue: float, recalled: float) -> float:
        if not self.flags["compare"]:
            self._event("compare_skip", cue=cue)
            return 0.0
        # signed discrepancy is used for trust and write gating
        discrepancy = abs(cue - recalled)
        self._event("compare", discrepancy=discrepancy)
        return discrepancy

    def read(self, cue: float) -> float:
        if not self.flags["read"] or self.reads >= self.budget:
            self._event("read_skip", cue=cue, reads=self.reads)
            return 0.0
        self.reads += 1
        vals = [m.value * m.weight * (m.trust if self.flags["trust"] else 1.0)
                for m in self.mem.values() if m.active]
        out = sum(vals) / max(1, len(vals))
        self._event("read", cue=cue, value=out, reads=self.reads)
        return out

    def trust_update(self, target: float, recalled: float, discrepancy: float):
        if not self.flags["trust"]:
            self._event("trust_skip", discrepancy=discrepancy)
            return
        signal = max(0.0, min(1.0, 1.0 - discrepancy))
        for m in self.mem.values():
            m.trust = max(0.0, min(1.0, 0.9 * m.trust + 0.1 * signal))
        self._event("trust", signal=signal)

    def write(self, target: float, cue: float, discrepancy: float):
        if not self.flags["write"]:
            self._event("write_skip", target=target)
            return
        # High discrepancy is treated as potential conflict, so write is damped.
        rate = 0.10 if discrepancy > 0.62 else 0.25
        slot = self.mem["recent"] if abs(cue) > 0.5 else self.mem["context"]
        old = slot.value
        slot.value = (1.0 - rate) * slot.value + rate * target
        slot.revision += 1
        self._event("write", key=slot.key, old=old, new=slot.value,
                    revision=slot.revision, rate=rate)

    def forget(self, discrepancy: float):
        if not self.flags["forget"]:
            self._event("forget_skip", discrepancy=discrepancy)
            return
        for m in self.mem.values():
            if discrepancy >= self.pause_threshold:
                m.weight = max(0.05, m.weight * 0.85)
                m.suppressed_steps = 0
                self._event("forget", key=m.key, weight=m.weight)

    def recover(self, discrepancy: float):
        if not self.flags["recover"]:
            self._event("recover_skip", discrepancy=discrepancy)
            return
        if discrepancy <= self.recover_threshold:
            self.stable_good += 1
        else:
            self.stable_good = 0
        if self.stable_good < self.recover_patience:
            self._event("recover_hold", discrepancy=discrepancy,
                        stable_good=self.stable_good)
            return
        for m in self.mem.values():
            if m.weight < 0.99:
                old = m.weight
                m.weight = min(1.0, m.weight + 0.10)
                self._event("recover", key=m.key, old=old, weight=m.weight)

    def step(self, target: float, cue: float):
        if not self.contact(cue):
            self._event("step_skip", reason="contact_gate")
            return 0.0, target
        recalled = self.read(cue)
        discrepancy = self.compare(target, recalled)
        self.trust_update(target, recalled, discrepancy)
        self.write(target, cue, discrepancy)
        self.forget(discrepancy)
        self.recover(discrepancy)
        pred = max(-1.0, min(1.0, recalled))
        error = target - pred
        self._event("decision", pred=pred, target=target, error=error)
        return pred, error


def run(seed=SEED, budget=24):
    rng = random.Random(seed)
    outcomes = []
    # 2^3 read/trust/write ablation with forget/recover enabled.
    for mask in range(8):
        flags = {"read": bool(mask & 1), "trust": bool(mask & 2),
                 "write": bool(mask & 4), "forget": True, "recover": True,
                 "compare": True}
        ctl = SevenModuleController(**flags, seed=seed, budget=budget)
        losses = []
        for i in range(32):
            cue = -1.0 if i < 16 else 1.0
            target = cue + rng.gauss(0, 0.08)
            _, err = ctl.step(target, cue)
            losses.append(err * err)
        outcomes.append({"mask": mask, "flags": flags,
                         "mse": sum(losses) / len(losses), "reads": ctl.reads,
                         "event_count": len(ctl.events),
                         "actions": sorted({e["action"] for e in ctl.events})})
    return {"seed": seed, "budget": budget, "n_steps": 32,
            "status": "PARTIAL", "synthetic_only": True,
            "hysteresis": {"pause_threshold": 0.62, "recover_threshold": 0.78,
                           "recover_patience": 2}, "outcomes": outcomes}


def main():
    out = Path(__file__).with_name("results.json")
    result = run()
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"output": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                      "status": result["status"]}))

if __name__ == "__main__":
    main()
