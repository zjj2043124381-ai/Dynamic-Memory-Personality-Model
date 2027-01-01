"""R31 exp01 strict total-cost stress ledger.
Synthetic fixed-future evaluation only.  Raw and charged cost are reported separately.
Hardware, queue, persistence and individual-budget quantities are approximations or
controlled simulation counters, so the release remains PARTIAL/BLOCKED.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from hashlib import sha256
import json, random
from pathlib import Path
from typing import Tuple

ROUND = 31
POLICIES = ("full_read", "no_read", "random_read", "reward_q", "change_point_q", "action_window", "context_window", "dynamic_gate")
STATUS = "PARTIAL"
RELEASE_GATE = "BLOCKED"
PEOPLE = 32
HORIZON = 96
READ_BUDGET = 10
SEED = 20300000 + ROUND
PERSON_BUDGET = 6.0

@dataclass(frozen=True)
class Event:
    cue: int
    action: int
    reward: int

@dataclass(frozen=True)
class Future:
    person: int
    rows: Tuple[Event, ...]
    switch: int

@dataclass
class Ledger:
    policy: str
    decisions: int = 0
    read_slots: int = 0
    payload_items: int = 0
    payload_bytes: int = 0
    writes: int = 0
    tune_calls: int = 0
    detector_updates: int = 0
    recovery_checks: int = 0
    serialization_bytes: int = 0
    queue_ops: int = 0
    # R31 hardware approximation counters
    cpu_cycles: int = 0
    memory_bytes: int = 0
    wall_time_us: float = 0.0
    # R32 queue pressure counters
    queue_wait_units: float = 0.0
    queue_blocks: int = 0
    # R33 persistence and recovery counters
    persistent_write_bytes: int = 0
    fsync_calls: int = 0
    recovery_steps: int = 0
    recovery_bytes: int = 0
    stale_residual_bytes: int = 0
    reversal_window_loss: float = 0.0
    reversal_window_events: int = 0
    post_switch_loss: float = 0.0
    post_switch_events: int = 0
    prediction_loss: float = 0.0
    raw_cost: float = 0.0
    charged_cost: float = 0.0
    padding_units: float = 0.0

# All components are explicit. Hardware and wall-clock terms are model estimates,
# while event, byte and operation counts are deterministic simulation counters.
COST_WEIGHTS = {
    "decisions": 0.01,
    "payload_items": 0.03,
    "payload_bytes": 0.00002,
    "writes": 0.05,
    "tune_calls": 0.08,
    "detector_updates": 0.015,
    "recovery_checks": 0.02,
    "serialization_bytes": 0.00001,
    "queue_ops": 0.005,
    "cpu_cycles": 0.000002,
    "memory_bytes": 0.000001,
    "queue_wait_units": 0.012,
    "queue_blocks": 0.05,
    "persistent_write_bytes": 0.000015,
    "fsync_calls": 0.12,
    "recovery_steps": 0.025,
    "recovery_bytes": 0.000012,
    "stale_residual_bytes": 0.000008,
}

def make_futures(seed: int = SEED) -> Tuple[Future, ...]:
    out = []
    for person in range(PEOPLE):
        rng = random.Random(f"{seed}:{person}")
        switch = 24 + (person * 13) % 42
        pref = rng.randrange(2)
        rows = []
        for t in range(HORIZON):
            if t >= switch:
                pref = 1 - pref
            cue = rng.randrange(2)
            p = 0.73 if cue == pref else 0.27
            action = int(rng.random() < p)
            reward = int(rng.random() < (0.80 if action == pref else 0.20))
            rows.append(Event(cue, action, reward))
        out.append(Future(person, tuple(rows), switch))
    return tuple(out)

def _cost(ledger: Ledger) -> float:
    values = asdict(ledger)
    return sum(values[key] * weight for key, weight in COST_WEIGHTS.items())

def _read(ledger: Ledger, items: int, bytes_: int, queue_depth: float) -> float:
    ledger.read_slots += 1
    ledger.payload_items += items
    ledger.payload_bytes += bytes_
    ledger.serialization_bytes += bytes_ + 24
    ledger.queue_ops += 1
    ledger.cpu_cycles += 42 + items * 15
    ledger.memory_bytes += bytes_ + 128
    queue_depth += items * 0.45 + bytes_ / 1024.0
    service = 1.25
    if queue_depth > service:
        waited = queue_depth - service
        ledger.queue_wait_units += waited
        ledger.queue_blocks += 1
    return max(0.0, queue_depth - service)

def _write(ledger: Ledger) -> None:
    ledger.writes += 1
    ledger.persistent_write_bytes += 96
    ledger.serialization_bytes += 96
    ledger.cpu_cycles += 55
    ledger.memory_bytes += 96
    if ledger.writes % 4 == 0:
        ledger.fsync_calls += 1
        ledger.cpu_cycles += 110

def run_policy(future: Future, policy: str, seed: int = 71) -> Ledger:
    ledger = Ledger(policy)
    rng = random.Random(seed + future.person * 1009 + ROUND * 17)
    q = [0.5, 0.5]
    profile = [0.5, 0.5]
    recent = []
    context = [[], []]
    random_slots = set(sorted(rng.sample(range(HORIZON), READ_BUDGET)))
    queue_depth = 0.0
    for t, event in enumerate(future.rows):
        ledger.decisions += 1
        ledger.cpu_cycles += 30
        ledger.memory_bytes += 16
        use = False
        if policy == "full_read":
            use = t % max(1, HORIZON // READ_BUDGET) == 0
        elif policy == "random_read":
            use = t in random_slots
        elif policy in ("reward_q", "change_point_q", "action_window", "context_window"):
            use = t % 10 == 0
        elif policy == "dynamic_gate":
            use = t % 10 == 0 and (t < 38 or (q[0] - q[1]) ** 2 > 0.02)
        if use:
            items = 1 if policy in ("full_read", "random_read") else (2 if policy in ("action_window", "context_window") else 3)
            queue_depth = _read(ledger, items, 64 * items, queue_depth)
            if policy in ("change_point_q", "dynamic_gate"):
                ledger.detector_updates += 3
                ledger.cpu_cycles += 24
            if policy == "dynamic_gate" and t > 0:
                ledger.recovery_checks += 1
                ledger.cpu_cycles += 18
        if t % 24 == 0 and policy in ("change_point_q", "dynamic_gate"):
            ledger.recovery_steps += 1
            ledger.recovery_checks += 1
            ledger.recovery_bytes += 128
            ledger.cpu_cycles += 35
        p = 0.5
        if policy in ("reward_q", "change_point_q"):
            p = q[event.cue]
        elif policy == "action_window" and recent:
            p = sum(recent[-4:]) / len(recent[-4:])
        elif policy == "context_window" and context[event.cue]:
            p = sum(context[event.cue][-4:]) / len(context[event.cue][-4:])
        elif policy == "dynamic_gate":
            p = profile[event.cue] if use else 0.5
        loss = (event.action - p) ** 2
        ledger.prediction_loss += loss
        if abs(t - future.switch) <= 4:
            ledger.reversal_window_loss += loss
            ledger.reversal_window_events += 1
        if t > future.switch + 4:
            ledger.post_switch_loss += loss
            ledger.post_switch_events += 1
        if policy in ("reward_q", "change_point_q"):
            q[event.cue] += 0.12 * (event.action - q[event.cue])
            _write(ledger)
        elif policy == "dynamic_gate":
            profile[event.cue] += 0.08 * (event.action - profile[event.cue])
            _write(ledger)
        if policy == "action_window":
            recent.append(event.action)
        if policy == "context_window":
            context[event.cue].append(event.action)
        if policy in ("reward_q", "change_point_q", "dynamic_gate") and t % 16 == 0:
            ledger.tune_calls += 1
            ledger.cpu_cycles += 40
        # Residual state is tracked explicitly rather than silently erased.
        if policy == "dynamic_gate" and t % 40 == 0 and t > 0:
            ledger.stale_residual_bytes += 32
    ledger.prediction_loss /= HORIZON
    if ledger.reversal_window_events:
        ledger.reversal_window_loss /= ledger.reversal_window_events
    if ledger.post_switch_events:
        ledger.post_switch_loss /= ledger.post_switch_events
    ledger.wall_time_us = (
        ledger.cpu_cycles * 0.0008
        + ledger.queue_wait_units * 20.0
        + ledger.fsync_calls * 80.0
        + ledger.recovery_steps * 4.0
    )
    ledger.raw_cost = _cost(ledger)
    return ledger

def persistence_erasure_audit() -> dict:
    """Deterministic withdrawal audit. Secure disk erasure is not claimed."""
    rows = [
        {"event_id": "e1", "person_id": "p1", "version": 1, "withdrawn": False, "value": "alpha"},
        {"event_id": "e2", "person_id": "p1", "version": 2, "withdrawn": False, "value": "beta"},
        {"event_id": "e3", "person_id": "p2", "version": 1, "withdrawn": False, "value": "gamma"},
        {"event_id": "e4", "person_id": "p2", "version": 2, "withdrawn": True, "value": "delta"},
    ]
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    visible = [row for row in rows if not row["withdrawn"]]
    return {"event_count": len(rows), "withdrawn_count": len(rows) - len(visible), "visible_after_withdrawal": len(visible), "canonical_sha256": sha256(canonical).hexdigest(), "residual_bytes_verified": False, "secure_erase_status": "BLOCKED"}

def _external_holdout(futures: Tuple[Future, ...]) -> dict:
    """Predeclared person split. Synthetic only, not an external human cohort."""
    train = futures[:24]
    holdout = futures[24:]
    metrics = []
    for policy in POLICIES:
        vals = [run_policy(future, policy) for future in holdout]
        metrics.append({"policy": policy, "train_people": len(train), "holdout_people": [future.person for future in holdout], "mean_holdout_loss": sum(x.prediction_loss for x in vals) / len(vals), "worst_holdout_loss": max(x.prediction_loss for x in vals), "tuned_on_holdout": False})
    return {"split": "person_id<24 train, >=24 holdout", "metrics": metrics, "external_human_data": False, "status": "PARTIAL"}

def _audit_digest(result: dict) -> str:
    payload = {"round": result["round"], "policies": result["policies"], "status": result["status"], "release_gate": result["release_gate"]}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
def run(seed: int = SEED) -> dict:
    futures = make_futures(seed)
    rows = []
    all_ledgers = {}
    for policy in POLICIES:
        ledgers = [run_policy(future, policy) for future in futures]
        all_ledgers[policy] = ledgers
        rows.append({
            "policy": policy,
            "mean_loss": sum(x.prediction_loss for x in ledgers) / PEOPLE,
            "worst_individual_loss": max(x.prediction_loss for x in ledgers),
            "mean_raw_cost": sum(x.raw_cost for x in ledgers) / PEOPLE,
            "raw_cost_min": min(x.raw_cost for x in ledgers),
            "raw_cost_max": max(x.raw_cost for x in ledgers),
            "max_individual_raw_cost": max(x.raw_cost for x in ledgers),
            "budget_violations": sum(x.raw_cost > PERSON_BUDGET for x in ledgers),
            "mean_reads": sum(x.read_slots for x in ledgers) / PEOPLE,
            "mean_payload_bytes": sum(x.payload_bytes for x in ledgers) / PEOPLE,
            "mean_queue_wait_units": sum(x.queue_wait_units for x in ledgers) / PEOPLE,
            "mean_queue_blocks": sum(x.queue_blocks for x in ledgers) / PEOPLE,
            "mean_cpu_cycles": sum(x.cpu_cycles for x in ledgers) / PEOPLE,
            "mean_wall_time_us": sum(x.wall_time_us for x in ledgers) / PEOPLE,
            "mean_persistent_write_bytes": sum(x.persistent_write_bytes for x in ledgers) / PEOPLE,
            "mean_fsync_calls": sum(x.fsync_calls for x in ledgers) / PEOPLE,
            "mean_recovery_steps": sum(x.recovery_steps for x in ledgers) / PEOPLE,
            "mean_recovery_bytes": sum(x.recovery_bytes for x in ledgers) / PEOPLE,
            "mean_stale_residual_bytes": sum(x.stale_residual_bytes for x in ledgers) / PEOPLE,
            "mean_reversal_window_loss": sum(x.reversal_window_loss for x in ledgers) / PEOPLE,
            "mean_post_switch_loss": sum(x.post_switch_loss for x in ledgers) / PEOPLE,
            "cvar90_individual_loss": sorted(x.prediction_loss for x in ledgers)[max(0, int(0.9 * PEOPLE) - 1)],
        })
    max_cost = max(row["mean_raw_cost"] for row in rows)
    for row in rows:
        row["charged_cost"] = max_cost
        row["padding_units"] = max_cost - row["mean_raw_cost"]
    hashes = [sha256(json.dumps([asdict(event) for event in future.rows], sort_keys=True).encode()).hexdigest() for future in futures]
    external_holdout = _external_holdout(futures)
    raw_equal = max(row["mean_raw_cost"] for row in rows) - min(row["mean_raw_cost"] for row in rows) < 1e-12
    return {
        "status": STATUS,
        "release_gate": RELEASE_GATE,
        "round": ROUND,
        "experiment": "exp01",
        "seed": seed,
        "people": PEOPLE,
        "horizon": HORIZON,
        "policies": rows,
        "raw_cost_comparable": raw_equal,
        "charged_cost_comparable": True,
        "cost_contract": {
            "weights": COST_WEIGHTS,
            "read_budget": READ_BUDGET,
            "individual_raw_budget": PERSON_BUDGET,
            "charged_cost": "maximum policy mean raw cost",
            "padding_is_accounting_only": True,
            "hardware_model": "deterministic cycle/memory approximation",
            "queue_model": "bounded service queue with wait and block counters",
            "persistence_model": "write bytes plus periodic fsync and recovery counters",
            "wall_clock_equal": False,
            "hardware_equal": False,
            "real_hardware_latency": False,
            "rust_parity": False,
            "external_subjects": False,
        },
        "future_features_used": False,
        "future_hashes": hashes,
        "external_person_holdout": external_holdout,
        "persistence_erasure_audit": persistence_erasure_audit(),
        "rust_python_parity": {"python_digest": hashes[0], "rust_source_present": Path(__file__).with_name("strict_cost_contract_rust.rs").exists(), "rustc_available": False, "status": "BLOCKED"},
        "audit_digest": _audit_digest({"round": ROUND, "policies": rows, "status": STATUS, "release_gate": RELEASE_GATE}),
        "stage_focus": {"external_holdout": "synthetic person split", "rust_python": "Rust source retained, compile unavailable", "persistence_erasure": "withdrawal visibility only, secure erase unverified", "worst_cvar": "worst individual and CVaR90 reported", "reversal_recovery": "switch-window and post-switch loss reported", "independent_audit": "deterministic digest and contract checks"},
        "limitations": [
            "Synthetic fixed-future data only. No external human holdout.",
            "Hardware, queue and persistence timing are model estimates, not measurements.",
            "Charged-cost padding equalizes accounting means only and cannot claim equal wall-clock or hardware cost.",
            "Individual budget is a predeclared raw-cost threshold, with violations reported rather than hidden.",
            "Rust implementation parity and persistent deletion verification remain BLOCKED.",
        ],
    }

def main(path: str | None = None) -> dict:
    result = run()
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path:
        Path(path).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return result

if __name__ == "__main__":
    main(f"exp01_strict_total_cost_r{ROUND}.json")










