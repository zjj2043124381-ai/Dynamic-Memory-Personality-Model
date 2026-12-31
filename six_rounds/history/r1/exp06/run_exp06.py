"""Synthetic stress test for change points, inertia, recovery hysteresis and noise."""
from __future__ import annotations
import hashlib, json, random
from pathlib import Path
from typing import List, Dict

OUT = Path(__file__).resolve().parent

def make_env(seed: int, n: int = 240):
    rng = random.Random(seed)
    target, event = [], []
    for t in range(n):
        if t < 60: y, e = 0, "stable_a"
        elif t < 110: y, e = 1, "change_b"
        elif t < 125: y, e = (1 if rng.random() < .55 else 0), "short_noise"
        elif t < 180: y, e = 1, "stable_b"
        else: y, e = 0, "change_a"
        target.append(y); event.append(e)
    return target, event, [rng.gauss(0.0, .03) for _ in range(n)]

def run_arm(target: List[int], event: List[str], noise: List[float], arm: str, seed: int):
    rng = random.Random(seed + 1000); q = [0.0, 0.0]; pref = 0
    paused = False; disagreement = 0; stable = 0; restore_count = 0; pause_count = 0
    switches = 0; total = 0.0; correct = 0; history = []; trace = []
    for t, y in enumerate(target):
        if arm == "no_memory": action = rng.randrange(2)
        elif arm == "all_read": action = pref
        elif arm == "window":
            w = history[-8:]; action = round(sum(w) / len(w)) if w else 0
        elif arm == "dynamic_rl":
            action = 0 if q[0] >= q[1] else 1
            if rng.random() < .04: action = 1 - action
        elif arm == "dynamic_pause_restore":
            action = (0 if q[0] >= q[1] else 1) if paused else pref
        else: raise ValueError(arm)
        r = (1.0 if action == y else -1.0) + noise[t]
        total += r; correct += int(action == y)
        if history and action != history[-1]: switches += 1
        history.append(action)
        if arm == "all_read": pref = y
        elif arm == "dynamic_rl": q[action] += .18 * (r - q[action])
        elif arm == "dynamic_pause_restore":
            if y != pref: disagreement += 1; stable = 0
            else: stable += 1; disagreement = max(0, disagreement - 1)
            if not paused and disagreement >= 2:
                paused = True; pause_count += 1
            if paused and stable >= 6:
                paused = False; restore_count += 1; pref = y; disagreement = 0
            if not paused and stable >= 2: pref = y
        trace.append({"t": t, "target": y, "action": action, "event": event[t], "paused": paused})
    return {"arm": arm, "seed": seed, "n": len(target), "reward": total,
            "accuracy": correct / len(target), "switches": switches,
            "pause_count": pause_count, "restore_count": restore_count, "trace": trace}

def run(seed: int = 20261231, n_seeds: int = 12):
    arms = ["no_memory", "all_read", "window", "dynamic_rl", "dynamic_pause_restore"]
    results = []
    for s in range(seed, seed + n_seeds):
        target, event, noise = make_env(s)
        for arm in arms: results.append(run_arm(target, event, noise, arm, s))
    summary = []
    for arm in arms:
        vals = [r for r in results if r["arm"] == arm]
        summary.append({"arm": arm,
            "mean_reward": sum(r["reward"] for r in vals) / len(vals),
            "mean_accuracy": sum(r["accuracy"] for r in vals) / len(vals),
            "mean_pauses": sum(r["pause_count"] for r in vals) / len(vals),
            "mean_restores": sum(r["restore_count"] for r in vals) / len(vals)})
    report = {"status": "PARTIAL", "design": "synthetic_change_point_stress",
              "synthetic_only": True, "seed": seed, "n_seeds": n_seeds,
              "arms": arms, "summary": summary,
              "results": [{k:v for k,v in r.items() if k != "trace"} for r in results],
              "limitations": ["No human data or participant holdout", "Outcome observed after action",
                              "No confidence interval or hyperparameter search",
                              "Synthetic reward is not micro-nat evidence"],
              "next": ["freeze thresholds before held-out run",
                       "add unequal delay and feedback reliability",
                       "compare same-budget dynamic RL with explicit restore cost"]}
    payload = json.dumps(report, sort_keys=True, indent=2).encode()
    report["sha256"] = hashlib.sha256(payload).hexdigest()
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    target, event, noise = make_env(seed)
    (OUT / "trace_seed.json").write_text(json.dumps(run_arm(target, event, noise, "dynamic_pause_restore", seed), indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    r = run(); print(json.dumps({"status": r["status"], "sha256": r["sha256"], "summary": r["summary"]}, indent=2))
