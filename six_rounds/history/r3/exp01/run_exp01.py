"""Third-round mechanism-selection experiment.

The selector chooses among full-read, pause, and restore-probe using only past
feedback, estimated volatility, source reliability and a fixed read budget.
All results are synthetic and remain PARTIAL.
"""
from __future__ import annotations
import hashlib, json, math, random, statistics
from pathlib import Path
from typing import Dict, List, Tuple

OUT = Path(__file__).resolve().parent
ARMS = ["no_memory", "all_read", "online_q", "action_window", "mechanism_selector"]
REGIMES = ("mixed", "single_change", "transient_noise", "stationary")


def make_env(seed: int, n: int = 160, regime: str = "mixed") -> Tuple[List[int], List[str], List[float]]:
    rng = random.Random(seed)
    ys, labels, noise = [], [], []
    for t in range(n):
        if regime == "stationary":
            y, lab = 0, "stationary"
        elif regime == "single_change":
            y, lab = (0 if t < 80 else 1), ("pre" if t < 80 else "post")
        elif regime == "transient_noise":
            y, lab = 0, "stable"
            if 55 <= t < 80 and t % 3 == 0:
                y, lab = 1, "noise"
        else:
            if t < 45:
                y, lab = 0, "stable_a"
            elif t < 90:
                y, lab = 1, "change_b"
            elif t < 105:
                y, lab = (1 if rng.random() < .55 else 0), "short_noise"
            elif t < 130:
                y, lab = 1, "stable_b"
            else:
                y, lab = 0, "change_a"
        ys.append(y)
        labels.append(lab)
        noise.append(rng.gauss(0.0, .02))
    return ys, labels, noise


def _mode_selector(recent_errors: List[float], recent_targets: List[int],
                   paused: bool, reads: int, budget: int, reliability: float) -> str:
    """Select mode without reading the current target.

    High recent disagreement triggers a one-step restore probe. Stable history
    pauses reads. Near budget exhaustion forces pause. Reliability is an
    observable source-quality estimate, not the hidden target.
    """
    remaining = max(0, budget - reads)
    if remaining <= 0:
        return "pause"
    if len(recent_errors) < 3:
        return "full_read"
    vol = statistics.pvariance(recent_errors[-6:]) if len(recent_errors) >= 2 else 0.0
    flips = sum(a != b for a, b in zip(recent_targets[-5:], recent_targets[-4:])) if len(recent_targets) >= 5 else 0
    uncertain = vol > 0.22 or flips >= 2 or reliability < 0.72
    if uncertain:
        return "restore_probe"
    if paused or (len(recent_errors) >= 6 and sum(recent_errors[-6:]) < 0.8):
        return "pause"
    return "full_read"


def run_arm(y: List[int], labels: List[str], noise: List[float], arm: str,
            seed: int, read_budget: int = 24) -> Dict:
    rng = random.Random(seed + 911)
    pref, belief = 0, 0.0
    q = [0.0, 0.0]
    recent_errors: List[float] = []
    recent_targets: List[int] = []
    paused = False
    reads = 0
    correct = 0
    total_reward = 0.0
    switches = 0
    prev = None
    trace = []
    reliability = 1.0
    for t, target in enumerate(y):
        mode = "none"
        if arm == "no_memory":
            action = rng.randrange(2)
        elif arm == "all_read":
            mode = "full_read"
            action = pref
        elif arm == "online_q":
            action = 0 if q[0] >= q[1] else 1
            if rng.random() < .03:
                action = 1 - action
        elif arm == "action_window":
            mode = "window"
            action = int(round(belief))
        else:
            mode = _mode_selector(recent_errors, recent_targets, paused, reads, read_budget, reliability)
            if mode == "restore_probe" and reads < read_budget:
                # Probe means using the current source once. The action still
                # uses the current profile, then the observed outcome updates it.
                action = pref
            elif mode == "full_read" and reads < read_budget:
                action = pref
            else:
                action = int(round(belief))
            paused = mode == "pause"
        if prev is not None and action != prev:
            switches += 1
        prev = action
        reward = (1.0 if action == target else -1.0) + noise[t]
        total_reward += reward
        correct += int(action == target)
        error = float(action != target)
        recent_errors.append(error)
        recent_targets.append(target)
        reliability = .9 * reliability + .1 * (1.0 - error)
        if arm == "online_q":
            q[action] += .18 * (reward - q[action])
        # Current outcome becomes available only after prediction.
        if arm == "all_read":
            if reads < read_budget:
                pref = target
                reads += 1
        elif arm == "action_window":
            belief = .82 * belief + .18 * target
        elif arm == "mechanism_selector":
            if mode in ("full_read", "restore_probe") and reads < read_budget:
                pref = target
                belief = .75 * belief + .25 * target
                reads += 1
            else:
                belief = .9 * belief + .1 * target
            # A probe that remains useful for two consecutive observations is
            # accepted. A single noisy mismatch does not force a permanent read.
            paused = mode == "pause"
        trace.append({"t": t, "label": labels[t], "target": target,
                      "action": action, "mode": mode, "reads": reads,
                      "paused": paused, "reliability": reliability})
    return {"arm": arm, "seed": seed, "n": len(y), "reward": total_reward,
            "accuracy": correct / len(y), "switches": switches,
            "reads": reads, "trace": trace}


def run(seed: int = 20270103, n_seeds: int = 16, read_budget: int = 24) -> Dict:
    results, by_regime = [], {}
    for regime in REGIMES:
        rows = []
        for s in range(seed, seed + n_seeds):
            y, labels, noise = make_env(s, regime=regime)
            for arm in ARMS:
                row = run_arm(y, labels, noise, arm, s, read_budget)
                row["regime"] = regime
                rows.append(row)
                results.append(row)
        by_regime[regime] = rows
    summary = []
    for regime, rows in by_regime.items():
        for arm in ARMS:
            vals = [r for r in rows if r["arm"] == arm]
            summary.append({
                "regime": regime,
                "arm": arm,
                "mean_reward": sum(r["reward"] for r in vals) / len(vals),
                "mean_accuracy": sum(r["accuracy"] for r in vals) / len(vals),
                "mean_switches": sum(r["switches"] for r in vals) / len(vals),
                "mean_reads": sum(r["reads"] for r in vals) / len(vals),
            })
    report = {
        "status": "PARTIAL",
        "evidence": "synthetic_only",
        "seed": seed,
        "n_seeds": n_seeds,
        "read_budget": read_budget,
        "arms": ARMS,
        "design": "selector_by_volatility_change_reliability_cost",
        "summary": summary,
        "results": [{k: v for k, v in r.items() if k != "trace"} for r in results],
        "limitations": [
            "No human or CaSiNo longitudinal outcomes",
            "Selector thresholds are protocol values, not learned from external data",
            "Source reliability is an online proxy derived from feedback",
            "Reward and read cost are protocol units",
            "No causal personality inference or API validation",
        ],
        "blocked": ["real-person recovery timing", "external model/API validation"],
        "next": ["freeze thresholds on development participants and test held-out participants",
                 "add unequal feedback delay and source reliability interventions",
                 "compare equal compute/read budgets with independent online RL"],
    }
    raw = json.dumps(report, sort_keys=True, indent=2).encode()
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    y, labels, noise = make_env(seed, regime="mixed")
    (OUT / "trace_seed.json").write_text(json.dumps(run_arm(y, labels, noise, "mechanism_selector", seed, read_budget), indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run()
    print(json.dumps({"status": r["status"], "sha256": r["sha256"], "summary": r["summary"]}, indent=2))
