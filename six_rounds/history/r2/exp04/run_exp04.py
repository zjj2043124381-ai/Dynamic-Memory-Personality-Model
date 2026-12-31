"""Second-round recovery timing and hysteresis experiment."""
from __future__ import annotations
import hashlib, json, random
from pathlib import Path
from typing import List, Tuple
OUT = Path(__file__).resolve().parent
ARMS = ["no_memory", "all_read", "dynamic_rl", "pause_restore_fast", "pause_restore_hysteretic", "pause_restore_cost_sensitive"]

def make_env(seed: int, n: int = 240, regime: str = "mixed") -> Tuple[List[int], List[str], List[float]]:
    rng = random.Random(seed); ys=[]; labels=[]; noise=[]
    for t in range(n):
        if regime == "stationary": y, lab = 0, "stationary"
        elif regime == "single_change": y, lab = (0 if t < 80 else 1), ("pre" if t < 80 else "post")
        elif regime == "transient_noise":
            y, lab = 0, "stable"
            if 100 <= t < 120 and t % 3 == 0: y, lab = 1, "noise"
        else:
            if t < 60: y, lab = 0, "stable_a"
            elif t < 110: y, lab = 1, "change_b"
            elif t < 125: y, lab = (1 if rng.random() < .55 else 0), "short_noise"
            elif t < 180: y, lab = 1, "stable_b"
            else: y, lab = 0, "change_a"
        ys.append(y); labels.append(lab); noise.append(rng.gauss(0.0, .02))
    return ys, labels, noise

def run_arm(y: List[int], labels: List[str], noise: List[float], arm: str, seed: int):
    rng=random.Random(seed+991); q=[0.0,0.0]; pref=0; belief=0.0; paused=False
    contradiction=0; stable=0; pause_count=0; restore_count=0; restore_horizon=0
    total_reward=0.0; correct=0; switches=0; prev=None; trace=[]
    if arm == "pause_restore_fast": pause_k, restore_m, linger = 2, 3, 0
    elif arm == "pause_restore_hysteretic": pause_k, restore_m, linger = 4, 10, 6
    elif arm == "pause_restore_cost_sensitive": pause_k, restore_m, linger = 5, 12, 10
    else: pause_k, restore_m, linger = 999, 999, 0
    for t,target in enumerate(y):
        if arm == "no_memory": action=rng.randrange(2)
        elif arm == "dynamic_rl":
            action = 0 if q[0] >= q[1] else 1
            if rng.random() < .03: action = 1-action
        elif paused: action=int(round(belief))
        else: action=pref
        if prev is not None and action != prev: switches += 1
        prev=action
        reward=(1.0 if action==target else -1.0)+noise[t]; total_reward += reward; correct += int(action==target)
        if arm == "dynamic_rl": q[action] += .18*(reward-q[action])
        if arm == "all_read":
            pref=target
        elif arm.startswith("pause_restore"):
            belief=0.82*belief + 0.18*target
            if target != pref: contradiction += 1; stable=0
            else: stable += 1; contradiction=max(0,contradiction-1)
            if not paused and contradiction >= pause_k:
                paused=True; pause_count += 1; stable=0; restore_horizon=0
            if paused:
                restore_horizon += 1
                if target == int(round(belief)): stable += 1
                else: stable=max(0,stable-1)
                if stable >= restore_m and restore_horizon >= linger:
                    paused=False; restore_count += 1; pref=int(round(belief)); contradiction=0; stable=0
            elif stable >= 2: pref=target
        trace.append({"t":t,"label":labels[t],"target":target,"action":action,"paused":paused,"restore_horizon":restore_horizon})
    return {"arm":arm,"seed":seed,"n":len(y),"reward":total_reward,"accuracy":correct/len(y),"switches":switches,"pause_count":pause_count,"restore_count":restore_count,"trace":trace}

def run(seed: int=20270101, n_seeds: int=16):
    results=[]; by_regime={}
    for regime in ("mixed","single_change","transient_noise","stationary"):
        rows=[]
        for s in range(seed,seed+n_seeds):
            y,l,n=make_env(s,regime=regime)
            for arm in ARMS:
                r=run_arm(y,l,n,arm,s); r["regime"]=regime; rows.append(r); results.append(r)
        by_regime[regime]=rows
    summary=[]
    for regime,rows in by_regime.items():
        for arm in ARMS:
            vals=[r for r in rows if r["arm"]==arm]
            summary.append({"regime":regime,"arm":arm,"mean_reward":sum(r["reward"] for r in vals)/len(vals),"mean_accuracy":sum(r["accuracy"] for r in vals)/len(vals),"mean_switches":sum(r["switches"] for r in vals)/len(vals),"mean_pauses":sum(r["pause_count"] for r in vals)/len(vals),"mean_restores":sum(r["restore_count"] for r in vals)/len(vals)})
    report={"status":"PARTIAL","evidence":"synthetic_only","seed":seed,"n_seeds":n_seeds,"arms":ARMS,"design":"recovery_timing_duration_inertia_change_point","summary":summary,"results":[{k:v for k,v in r.items() if k!="trace"} for r in results],"limitations":["No human or CaSiNo longitudinal outcomes","No participant holdout","Thresholds fixed before run but not externally registered","Reward and read cost are protocol units","No causal personality inference"],"blocked":["real-person recovery timing","external model/API validation"],"next":["freeze threshold on development seeds and test held-out seeds","add unequal feedback delay and source reliability","compare equal compute/read budgets with independent online RL"]}
    raw=json.dumps(report,sort_keys=True,indent=2).encode(); report["sha256"]=hashlib.sha256(raw).hexdigest()
    (OUT/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    y,l,n=make_env(seed,regime="mixed"); (OUT/"trace_seed.json").write_text(json.dumps(run_arm(y,l,n,"pause_restore_cost_sensitive",seed),indent=2),encoding="utf-8")
    return report
if __name__ == "__main__":
    r=run(); print(json.dumps({"status":r["status"],"sha256":r["sha256"],"summary":r["summary"]},indent=2))
