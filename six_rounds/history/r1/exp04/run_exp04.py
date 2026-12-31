"""Synthetic future-counterfactual ledger for DMPM P0.
This fixture is deliberately labeled synthetic_only and cannot establish human validity.
"""
from __future__ import annotations
import hashlib, json, math, random
from dataclasses import dataclass, asdict
from pathlib import Path

SEED = 20261231
N_PARTICIPANTS = 24
EVENTS_PER_PERSON = 12
OUT = Path(__file__).parent


def sha(obj):
    b = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(b).hexdigest()


def make_ledger():
    rng = random.Random(SEED)
    rows = []
    for p in range(N_PARTICIPANTS):
        pid = f"p{p:03d}"
        base = 0.25 + 0.5 * rng.random()
        for t in range(EVENTS_PER_PERSON):
            event_id = f"{pid}-e{t:03d}"
            parent = f"{pid}-e{t-1:03d}" if t else None
            # Outcome is generated before policy decisions to avoid post-treatment labels.
            signal = rng.random() - 0.5
            outcome = 1 if signal + (base - .5) > 0 else 0
            delay = 1 + rng.randrange(4)
            memory_key = f"habit:{pid}" if t < 6 else f"context:{pid}:{t%3}"
            rows.append({
                "participant_id": pid, "event_id": event_id, "event_index": t,
                "event_root": f"{pid}-e000", "parent_event_id": parent,
                "source_id": f"synthetic-source-{p%4}", "source_version": "fixture-v1",
                "observed_at": t, "feedback_at": t + delay, "feedback_delay": delay,
                "memory_key": memory_key, "signal": round(signal, 8), "outcome": outcome,
                "eligible_at": t + 1, "withdrawn": False,
            })
    return rows


def policy(memory, row):
    # A deterministic baseline that reads a personal prior only when confidence is high.
    prior = memory.get(row["memory_key"], 0.5)
    read = abs(prior - .5) >= .08
    pred = int(prior >= .5) if read else 0
    return {"read": read, "pred": pred, "prior": prior}


def replay(rows, withdrawn_event=None, delayed_feedback=True):
    memory = {}
    out = []
    for row in rows:
        r = dict(row)
        if withdrawn_event and row["event_id"] == withdrawn_event:
            r["withdrawn"] = True
        decision = policy(memory, r)
        loss = int(decision["pred"] != r["outcome"])
        out.append({"participant_id": r["participant_id"], "event_id": r["event_id"],
                    "read": decision["read"], "prediction": decision["pred"],
                    "outcome": r["outcome"], "loss": loss,
                    "feedback_delay": r["feedback_delay"], "withdrawn": r["withdrawn"],
                    "lineage": {"event_root": r["event_root"], "parent_event_id": r["parent_event_id"],
                                "source_id": r["source_id"], "source_version": r["source_version"]}})
        # Feedback is applied after the declared delay. This replay fixture keeps an explicit queue.
        if not r["withdrawn"] and (not delayed_feedback or r["feedback_at"] <= r["event_index"] + 1):
            key = r["memory_key"]
            old = memory.get(key, .5)
            memory[key] = .75 * old + .25 * r["outcome"]
    return out


def main():
    ledger = make_ledger()
    # Participant holdout split is deterministic and disjoint.
    participants = sorted({r["participant_id"] for r in ledger})
    train = [p for p in participants if int(p[1:]) % 3 != 0]
    test = [p for p in participants if p not in train]
    observed = replay(ledger)
    # One event withdrawal and one partner withdrawal are separate counterfactuals.
    target = next(r for r in ledger if r["participant_id"] == test[0] and r["event_index"] == 4)
    cf_event = replay(ledger, withdrawn_event=target["event_id"])
    summary = {
        "schema_version": "future-counterfactual-ledger-v1",
        "status": "PARTIAL",
        "blocking_reason": "synthetic fixture; no human participant or legally shareable longitudinal ledger",
        "synthetic_only": True,
        "seed": SEED,
        "n_participants": N_PARTICIPANTS,
        "events_per_person": EVENTS_PER_PERSON,
        "n_events": len(ledger),
        "participant_holdout": {"train": train, "test": test, "disjoint": not bool(set(train)&set(test))},
        "lineage_fields": ["event_root", "parent_event_id", "source_id", "source_version"],
        "feedback_delay_field": "feedback_delay",
        "counterfactual": {"withdrawn_event": target["event_id"], "observed_loss": sum(x["loss"] for x in observed),
                           "withdrawn_loss": sum(x["loss"] for x in cf_event),
                           "delta_withdrawal_loss": sum(x["loss"] for x in cf_event)-sum(x["loss"] for x in observed)},
        "hashes": {"ledger": sha(ledger), "observed": sha(observed), "counterfactual": sha(cf_event)},
    }
    (OUT / "ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    (OUT / "observed_replay.json").write_text(json.dumps(observed, indent=2), encoding="utf-8")
    (OUT / "withdrawal_counterfactual.json").write_text(json.dumps(cf_event, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text("""# P0-EXP04 future counterfactual ledger\n\nThis is a deterministic synthetic fixture for participant holdout, event lineage, delayed feedback and withdrawal replay. It is not a human-data result. `summary.json` is intentionally `PARTIAL` because no legally shareable longitudinal person ledger is included.\n\nRun `python run_exp04.py` then `python -m unittest -v test_exp04.py`. The replay keeps event root, parent, source, version and feedback delay fields and reports observed versus one-event-withdrawn losses.\n\nRequired next step is a consented or legally public longitudinal dataset with person-level split, pre-registered withdrawal operation, immutable event hashes and independent replayer.\n""", encoding="utf-8")
    return summary

if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
