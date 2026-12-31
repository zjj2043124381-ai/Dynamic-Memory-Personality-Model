"""Deterministic value-label and calibration experiment for dynamic memory.

This is a synthetic protocol fixture.  It separates the value of reading from
the cost of suppressing a useful memory and the cost of restoring a harmful
memory.  No claim about human data is made here.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20261231

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def make_cases(n=2000):
    rng = random.Random(SEED)
    cases=[]
    for i in range(n):
        # latent state: useful memory, harmful memory, or neutral memory
        state = rng.choices(("useful", "harmful", "neutral"), (0.45, 0.30, 0.25))[0]
        recency = rng.random()
        conflict = rng.random()
        evidence = rng.uniform(-1, 1)
        # positive means memory improves log loss, negative means it hurts
        if state == "useful":
            delta = 0.04 + 0.12 * (1-recency) - 0.08*conflict + 0.03*evidence
        elif state == "harmful":
            delta = -0.04 - 0.12 * conflict - 0.03*evidence
        else:
            delta = rng.uniform(-0.01, 0.01)
        base = 0.55 + rng.random()*0.20
        read = max(0.0, base-delta)
        no_read = base
        # value labels are explicit counterfactuals, with cost in loss units
        read_cost = 0.01 + 0.01*recency
        increment = no_read - read - read_cost
        suppress_cost = max(0.0, delta)       # false forgetting: useful memory withheld
        restore_cost = max(0.0, -delta)       # false restoration: harmful memory used
        cases.append({"id":i, "state":state, "recency":recency,
                      "conflict":conflict, "evidence":evidence,
                      "incremental_value":increment,
                      "false_forgetting_cost":suppress_cost,
                      "false_restoration_cost":restore_cost,
                      "read":read, "no_read":no_read, "read_cost":read_cost})
    return cases

def score(c):
    # deliberately misspecified estimator, calibrated only on train split
    return sigmoid(3.0*(0.7*c["evidence"] - 0.8*c["conflict"] + 0.2*(1-c["recency"])))

def brier(rows):
    return sum((r["p"]-r["y"])**2 for r in rows)/len(rows)

def ece(rows, bins=10):
    total=0.0
    for b in range(bins):
        lo,hi=b/bins,(b+1)/bins
        group=[r for r in rows if lo <= r["p"] < hi or (b==bins-1 and r["p"]==hi)]
        if group:
            total += len(group)/len(rows)*abs(sum(x["p"] for x in group)/len(group)-sum(x["y"] for x in group)/len(group))
    return total

def run():
    cases=make_cases()
    # target is whether reading has positive net incremental value
    rows=[]
    for c in cases:
        rows.append({"p":score(c), "y":1.0 if c["incremental_value"]>0 else 0.0})
    split=int(len(rows)*0.7)
    train,test=rows[:split],rows[split:]
    summary={
      "status":"PARTIAL",
      "synthetic_only":True,
      "seed":SEED,
      "n_cases":len(cases),
      "split":{"train":len(train),"test":len(test),"ordered":True},
      "labels":{"incremental_value":"loss(no_read)-loss(read)-read_cost",
                 "false_forgetting_cost":"max(0, loss(no_read)-loss(read))",
                 "false_restoration_cost":"max(0, loss(read)-loss(no_read))"},
      "mean_incremental_value":sum(c["incremental_value"] for c in cases)/len(cases),
      "mean_false_forgetting_cost":sum(c["false_forgetting_cost"] for c in cases)/len(cases),
      "mean_false_restoration_cost":sum(c["false_restoration_cost"] for c in cases)/len(cases),
      "calibration":{"train_brier":brier(train),"test_brier":brier(test),
                     "train_ece":ece(train),"test_ece":ece(test)},
      "limitations":["synthetic counterfactuals", "model score is misspecified", "no human holdout", "cost scale is protocol-defined"]
    }
    (OUT/"labels.json").write_text(json.dumps(cases,indent=2),encoding="utf-8")
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT/"README.md").write_text("""# Exp02 value-label calibration\n\nThis fixture creates explicit counterfactual labels for incremental read value, false forgetting, and false restoration. It uses a deterministic synthetic generator (seed 20261231) and an ordered 70/30 calibration split. `PARTIAL` is intentional because no human or external holdout is used.\n\nRun `python run_exp02.py`, then `python -m unittest -v test_exp02.py`.\n""",encoding="utf-8")
    return summary

if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
