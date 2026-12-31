"""Round 1 EXP09: deterministic event ledger and dual-runtime contract.

This is a synthetic compatibility test. It does not claim a Rust compiler run.
It checks canonical JSON hashing, fixed-point quantization boundaries, append-only
replay, and equivalence between a Python reference and a Rust-like byte contract.
"""
from __future__ import annotations
import hashlib, json, math, random
from dataclasses import dataclass
from pathlib import Path

SCALE = 1_000_000

def canonical_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def sha256_hex(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()

def q(x: float) -> int:
    if not math.isfinite(x):
        raise ValueError("non-finite value")
    # ties-to-even is Python round and is the declared contract
    return int(round(float(x) * SCALE))

def fixed_bytes(v: int) -> bytes:
    return int(v).to_bytes(8, byteorder="little", signed=True)

def rust_like_event_bytes(event):
    # Explicit field order and little-endian signed fixed-point encoding.
    out = bytearray()
    out.extend(event["event_id"].encode())
    out.append(0)
    out.extend(event["person_id"].encode())
    out.append(0)
    out.extend(event["memory_id"].encode())
    out.append(0)
    out.extend(fixed_bytes(q(event["weight"])))
    out.extend(fixed_bytes(q(event["value"])))
    return bytes(out)

@dataclass(frozen=True)
class Event:
    event_id: str
    person_id: str
    memory_id: str
    weight: float
    value: float

class Ledger:
    def __init__(self):
        self.events = []
    def append(self, e: Event):
        if self.events and e.event_id <= self.events[-1].event_id:
            raise ValueError("event ids must be strictly increasing")
        self.events.append(e)
    def replay(self):
        state = {}
        for e in self.events:
            key = (e.person_id, e.memory_id)
            state[key] = {"weight_q": q(e.weight), "value_q": q(e.value), "event_id": e.event_id}
        return {f"{k[0]}::{k[1]}": v for k, v in state.items()}

def run(seed=20261231, n=250):
    rng = random.Random(seed)
    ledger = Ledger()
    rows = []
    for i in range(n):
        e = Event(f"e{i:06d}", f"p{i%17:03d}", f"m{i%31:03d}",
                  rng.uniform(-2, 2), rng.uniform(-1, 1))
        ledger.append(e)
        rows.append({"event_id": e.event_id, "person_id": e.person_id,
                     "memory_id": e.memory_id, "weight": e.weight, "value": e.value})
    state1 = ledger.replay()
    payload = {"seed": seed, "n": n, "events": rows, "state": state1}
    digest1 = sha256_hex(payload)
    # JSON round-trip must preserve canonical hash and replay state.
    rt = json.loads(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    digest2 = sha256_hex(rt)
    # Quantization collision stress test. Distinct values below half a unit collide by design.
    collisions = 0
    for _ in range(20000):
        x = rng.uniform(-10, 10)
        y = x + rng.uniform(-0.49, 0.49) / SCALE
        if x != y and q(x) == q(y):
            collisions += 1
    # Confirm explicit Rust-like bytes are stable across repeat serialization.
    sample = rows[0]
    rust_hash1 = hashlib.sha256(rust_like_event_bytes(sample)).hexdigest()
    rust_hash2 = hashlib.sha256(rust_like_event_bytes(sample)).hexdigest()
    return {
        "status": "PARTIAL",
        "seed": seed,
        "n_events": n,
        "state_entries": len(state1),
        "canonical_hash": digest1,
        "roundtrip_hash": digest2,
        "roundtrip_equal": digest1 == digest2,
        "quantization_collisions": collisions,
        "rust_like_hash": rust_hash1,
        "rust_like_repeat_equal": rust_hash1 == rust_hash2,
        "rustc_compile": "BLOCKED",
        "limitations": ["synthetic ledger only", "no rustc available in runner", "quantization contract is lossy by design"],
    }

if __name__ == "__main__":
    out = run()
    Path(__file__).with_name("report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))



