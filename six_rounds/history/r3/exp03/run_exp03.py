"""Cost-sensitive joint valuation with threshold and counterfactual sensitivity.

This third-round fixture reuses the explicit labels from round two but evaluates
the policy under a grid of read, false-forgetting and false-restoration costs.
It also applies a deterministic covariate shift to the held-out rows.  The
experiment is synthetic and remains PARTIAL.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270103

def sigmoid(x):
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))

def features(r):
    return [1.0, r["recency"], r["conflict"], r["evidence"],
            r["volatility"], r["reliability"],
            r["recency"] * r["conflict"], r["evidence"] * r["volatility"]]

def make_cases(n=3600):
    rng = random.Random(SEED)
    rows = []
    for i in range(n):
        state = rng.choices(("useful", "harmful", "neutral", "stale"),
                            (0.40, 0.28, 0.18, 0.14))[0]
        recency, conflict, evidence = rng.random(), rng.random(), rng.uniform(-1, 1)
        volatility, reliability = rng.random(), rng.uniform(.25, 1.0)
        if state == "useful":
            delta = .045 + .14*(1-recency) + .04*evidence - .07*conflict
        elif state == "harmful":
            delta = -.055 - .15*conflict - .04*evidence
        elif state == "stale":
            delta = -.02 - .08*volatility + .02*evidence
        else:
            delta = rng.uniform(-.012, .012)
        base = .52 + .23*rng.random()
        read_loss = max(.01, base-delta)
        no_read_loss = base
        read_cost = .008 + .012*recency + .006*(1-reliability)
        rows.append({"id": i, "state": state, "recency": recency,
                     "conflict": conflict, "evidence": evidence,
                     "volatility": volatility, "reliability": reliability,
                     "incremental_value": no_read_loss-read_loss-read_cost,
                     "false_forgetting_cost": max(0, delta)*(1+.5*volatility),
                     "false_restoration_cost": max(0, -delta)*(1+.5*conflict),
                     "read_cost": read_cost})
    return rows

def fit(train, key, steps=700, lr=.08, l2=.002):
    w = [0.0] * 8
    scale = max(.03, max(abs(r[key]) for r in train))
    for _ in range(steps):
        g = [0.0] * 8
        for r in train:
            x = features(r); y = sigmoid(r[key] / scale)
            p = sigmoid(sum(a*b for a,b in zip(w, x))); err = p-y
            for j, v in enumerate(x): g[j] += err*v
        for j in range(8): w[j] -= lr*(g[j]/len(train) + l2*w[j])
    return w, scale

def predict(head, r):
    w, scale = head
    return scale*(2*sigmoid(sum(a*b for a,b in zip(w, features(r))))-1)

def brier(head, rows, key):
    scale = max(.03, max(abs(r[key]) for r in rows))
    return sum((sigmoid(predict(head,r)/scale)-sigmoid(r[key]/scale))**2 for r in rows)/len(rows)

def policy(rows, heads, costs):
    total = 0.0; actions = {"read": 0, "suppress": 0, "restore": 0}; oracle = 0.0
    for r in rows:
        v = max(-.2, min(.2, predict(heads["incremental_value"], r)))
        ff = max(0, predict(heads["false_forgetting_cost"], r))
        fr = max(0, predict(heads["false_restoration_cost"], r))
        scores = {"read": v-costs[0]*r["read_cost"],
                  "suppress": -costs[1]*ff, "restore": -costs[2]*fr}
        action = max(scores, key=scores.get); actions[action] += 1
        actual = {"read": r["incremental_value"],
                  "suppress": -r["false_forgetting_cost"],
                  "restore": -r["false_restoration_cost"]}[action]
        total += actual
        oracle += max(r["incremental_value"], -r["false_forgetting_cost"],
                      -r["false_restoration_cost"])
    return {"mean_net_value": total/len(rows), "oracle_upper_bound": oracle/len(rows),
            "actions": actions, "costs": list(costs)}

def shift(rows, amount=.25):
    out = []
    for r in rows:
        q = dict(r); q["conflict"] = min(1.0, max(0.0, q["conflict"]+amount*(q["volatility"]-.5)))
        q["reliability"] = min(1.0, max(.25, q["reliability"]-amount*.2))
        out.append(q)
    return out

def run():
    rows = make_cases(); cut = int(.7*len(rows)); train, test = rows[:cut], rows[cut:]
    keys = ("incremental_value", "false_forgetting_cost", "false_restoration_cost")
    heads = {k: fit(train, k) for k in keys}
    costs = [(a,b,c) for a in (.5,1.0,2.0) for b in (.5,1.0,2.0) for c in (.5,1.0,2.0)]
    grid = [policy(test, heads, x) for x in costs]
    shifted = shift(test)
    shift_grid = [policy(shifted, heads, x) for x in costs]
    best = max(grid, key=lambda x: x["mean_net_value"])
    result = {"status":"PARTIAL", "synthetic_only":True, "seed":SEED,
              "n_cases":len(rows), "split":{"train":len(train),"test":len(test)},
              "calibration":{k:{"brier":brier(heads[k],test,k)} for k in keys},
              "cost_grid":grid, "shifted_cost_grid":shift_grid,
              "best_nominal":best, "best_shifted":max(shift_grid,key=lambda x:x["mean_net_value"]),
              "limitations":["synthetic counterfactuals", "no human or external holdout",
                             "protocol-defined cost units", "linear sigmoid heads",
                             "covariate shift is a fixture, not a deployment test"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT/"labels.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (OUT/"README.md").write_text("# Round 3 Exp03\n\nCost-grid and covariate-shift sensitivity for joint incremental-value, false-forgetting and false-restoration heads. Synthetic protocol only. Status remains `PARTIAL`.\n\nRun `python run_exp03.py` and `python -m unittest -v test_exp03.py`.\n", encoding="utf-8")
    return result

if __name__ == "__main__": print(json.dumps(run(), indent=2))
