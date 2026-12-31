"""R2 oracle-free stress test for pollution, forgetting, recovery and delayed feedback.
Synthetic only. Policies never read switch_at or truth. Status remains PARTIAL/BLOCKED.
"""
from __future__ import annotations
import json, math, random
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean

@dataclass
class Mem:
    value: float = 1.0
    weight: float = 1.0
    active: bool = True
    frozen: bool = False
    revision: int = 0
    pending: int = 0


def _event_truth(t: int, switch_at: int, noise_start: int, noise_len: int) -> float:
    base = 1.0 if t < switch_at else -1.0
    if noise_start <= t < noise_start + noise_len and (t-noise_start) % 3 == 0:
        return -base
    return base


def _observe(rng: random.Random, latent: float, reliability: float = 0.9) -> float:
    return latent if rng.random() < reliability else -latent


def run(seed: int, n: int = 900, switch_at: int = 300, noise_start: int = 570,
        noise_len: int = 30, feedback_delay: int = 3, reliability: float = 0.9):
    rng = random.Random(seed)
    names = ["retain", "delete", "freeze", "recover"]
    mems = {name: Mem() for name in names}
    stats = {name: {"loss": 0.0, "new_info_loss": 0, "pollution": 0,
                    "false_recovery": 0, "recoveries": 0, "deletions": 0,
                    "freeze_events": 0, "delivered": 0} for name in names}
    # Each strategy receives the same delayed observations. No strategy sees latent truth.
    queue: list[tuple[int, float]] = []
    cusum = {name: 0.0 for name in names}
    stable = {name: 0 for name in names}
    for t in range(n):
        latent = _event_truth(t, switch_at, noise_start, noise_len)
        obs = _observe(rng, latent, reliability)
        queue.append((t + feedback_delay, obs))
        delivered = [x for x in queue if x[0] <= t]
        queue = [x for x in queue if x[0] > t]
        for name, mem in mems.items():
            # action uses current memory only, never latent truth
            pred = mem.value * mem.weight if mem.active else 0.0
            loss = (pred - latent) ** 2
            stats[name]["loss"] += loss
            if t >= switch_at and pred * latent < 0:
                stats[name]["new_info_loss"] += 1
                stats[name]["pollution"] += 1
            for _, ev in delivered:
                stats[name]["delivered"] += 1
                # contradiction is based only on observed event and current memory
                contradiction = (ev * mem.value < 0)
                if name == "retain":
                    mem.value = 0.85 * mem.value + 0.15 * ev
                elif name == "delete":
                    if contradiction and abs(mem.value) > 0.2:
                        mem.active = False; mem.revision += 1
                        stats[name]["deletions"] += 1
                    elif not mem.active:
                        # probe from a later independent observation, no truth access
                        mem.active = True; mem.value = ev; mem.weight = 0.7
                elif name == "freeze":
                    if contradiction and not mem.frozen:
                        mem.frozen = True; mem.active = False; stable[name] = 0
                        stats[name]["freeze_events"] += 1
                    elif mem.frozen:
                        if not contradiction:
                            stable[name] += 1
                        else:
                            stable[name] = 0
                        if stable[name] >= 6:
                            mem.frozen = False; mem.active = True; mem.value = ev; stable[name] = 0
                    elif mem.active:
                        mem.value = 0.90 * mem.value + 0.10 * ev
                elif name == "recover":
                    # CUSUM on observed contradiction, with hysteresis and cooldown
                    score = 1.0 if contradiction else -0.35
                    cusum[name] = max(0.0, cusum[name] + score)
                    if cusum[name] >= 2.5 and mem.active:
                        mem.active = False; mem.weight = 0.0; mem.pending = 0
                        stats[name]["deletions"] += 1; cusum[name] = 0.0
                    elif not mem.active:
                        mem.pending += 1
                        # restore after independent consistent evidence, no oracle
                        if not contradiction and mem.pending >= 5:
                            mem.active = True; mem.weight = 0.65; mem.value = ev
                            mem.pending = 0; stats[name]["recoveries"] += 1
                    elif mem.active:
                        mem.value = 0.88 * mem.value + 0.12 * ev
                mem.revision += 1
            # false recovery is defined only against synthetic latent for evaluation
            if name == "recover" and t >= noise_start and t < noise_start + noise_len and mem.active and latent != 1.0:
                stats[name]["false_recovery"] += 1
    for name in names:
        s = stats[name]
        s["mean_loss"] = s["loss"] / n
        s["new_info_loss_rate"] = s["new_info_loss"] / max(1, n-switch_at)
        s["pollution_rate"] = s["pollution"] / max(1, n-switch_at)
        s.pop("loss")
    return {"seed": seed, "n": n, "switch_at": switch_at, "noise_start": noise_start,
            "feedback_delay": feedback_delay, "reliability": reliability,
            "strategies": stats}


def main():
    seeds = [20270102 + i for i in range(12)]
    train = seeds[:8]
    test = seeds[8:]
    runs = [run(seed=s, feedback_delay=3, reliability=0.9) for s in seeds]
    summary = {"train_seeds": train, "test_seeds": test, "n_runs": len(runs),
               "strategies": {}}
    for name in ["retain", "delete", "freeze", "recover"]:
        vals = [r["strategies"][name] for r in runs]
        summary["strategies"][name] = {
            "mean_loss": mean(v["mean_loss"] for v in vals),
            "mean_new_info_loss_rate": mean(v["new_info_loss_rate"] for v in vals),
            "mean_pollution_rate": mean(v["pollution_rate"] for v in vals),
            "mean_false_recovery": mean(v["false_recovery"] for v in vals),
            "mean_recoveries": mean(v["recoveries"] for v in vals),
            "mean_deletions": mean(v["deletions"] for v in vals),
        }
    out = {"status":"PARTIAL", "evidence":"synthetic_only",
           "blocked":["no human longitudinal data", "no held-out participant validation", "no causal personality claim"],
           "oracle_free_policy":True, "delayed_feedback_queue":True,
           "summary":summary, "runs":runs}
    Path(__file__).with_name("report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
