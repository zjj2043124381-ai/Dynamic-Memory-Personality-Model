"""R3 synthetic net-benefit stress test for deletion, freezing, local down-weighting and recovery probes.

Policies receive delayed noisy observations only. Latent state is used for evaluation labels, never for policy
decisions. The experiment reports new-information learning loss, pollution, false recovery and a cost-adjusted
net benefit. It is deliberately PARTIAL and synthetic_only.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean


def latent_state(t: int, switch_at: int, noise_start: int, noise_len: int) -> float:
    state = 1.0 if t < switch_at else -1.0
    if noise_start <= t < noise_start + noise_len and (t - noise_start) % 2 == 0:
        return -state
    return state


def noisy_observation(rng: random.Random, value: float, reliability: float) -> float:
    return value if rng.random() < reliability else -value


def run(seed: int, n: int = 900, switch_at: int = 300, noise_start: int = 570,
        noise_len: int = 30, delay: int = 3, reliability: float = 0.9):
    rng = random.Random(seed)
    policies = ["retain", "delete", "freeze", "local_downweight", "recover_probe"]
    state = {p: {"value": 1.0, "weight": 1.0, "active": True, "frozen": False,
                 "pending": 0, "stable": 0, "contradictions": 0} for p in policies}
    stat = {p: {"sq_loss": 0.0, "new_info_loss": 0, "pollution": 0,
                "false_recovery": 0, "recoveries": 0, "deletions": 0,
                "freeze_events": 0, "reads": 0, "write_events": 0} for p in policies}
    queue = []
    for t in range(n):
        truth = latent_state(t, switch_at, noise_start, noise_len)
        obs = noisy_observation(rng, truth, reliability)
        queue.append((t + delay, obs))
        delivered = [item for item in queue if item[0] <= t]
        queue = [item for item in queue if item[0] > t]
        for p in policies:
            m = state[p]
            pred = m["value"] * m["weight"] if m["active"] else 0.0
            stat[p]["sq_loss"] += (pred - truth) ** 2
            stat[p]["reads"] += int(m["active"])
            if t >= switch_at and pred * truth < 0:
                stat[p]["new_info_loss"] += 1
                stat[p]["pollution"] += 1
            if p == "recover_probe" and noise_start <= t < noise_start + noise_len and m["active"] and pred * truth < 0:
                stat[p]["false_recovery"] += 1
            for _, ev in delivered:
                contradiction = ev * m["value"] < 0
                stat[p]["write_events"] += 1
                if p == "retain":
                    m["value"] = 0.85 * m["value"] + 0.15 * ev
                elif p == "delete":
                    if contradiction and m["active"]:
                        m["active"] = False
                        m["weight"] = 0.0
                        stat[p]["deletions"] += 1
                    elif not m["active"]:
                        m["active"] = True
                        m["weight"] = 0.75
                        m["value"] = ev
                        stat[p]["recoveries"] += 1
                elif p == "freeze":
                    if contradiction and m["active"]:
                        m["active"] = False
                        m["frozen"] = True
                        m["stable"] = 0
                        stat[p]["freeze_events"] += 1
                    elif m["frozen"] and not contradiction:
                        m["stable"] += 1
                        if m["stable"] >= 6:
                            m["frozen"] = False
                            m["active"] = True
                            m["weight"] = 0.8
                            m["value"] = ev
                            stat[p]["recoveries"] += 1
                            m["stable"] = 0
                    elif m["active"]:
                        m["value"] = 0.9 * m["value"] + 0.1 * ev
                elif p == "local_downweight":
                    if contradiction:
                        m["contradictions"] += 1
                        m["weight"] = max(0.15, m["weight"] * 0.65)
                    else:
                        m["weight"] = min(1.0, m["weight"] + 0.05)
                    m["value"] = 0.92 * m["value"] + 0.08 * ev
                elif p == "recover_probe":
                    if contradiction:
                        m["contradictions"] += 1
                        m["pending"] = 0
                        m["weight"] = max(0.05, m["weight"] * 0.55)
                    else:
                        m["pending"] += 1
                        if m["pending"] >= 5 and m["weight"] < 0.6:
                            m["weight"] = 0.7
                            m["value"] = ev
                            m["pending"] = 0
                            stat[p]["recoveries"] += 1
                    m["value"] = 0.94 * m["value"] + 0.06 * ev
    for p in policies:
        s = stat[p]
        s["mean_loss"] = s.pop("sq_loss") / n
        s["new_info_loss_rate"] = s["new_info_loss"] / max(1, n - switch_at)
        s["pollution_rate"] = s["pollution"] / max(1, n - switch_at)
        # Costs are protocol units. Reading is costly, deletion/recovery have small control costs.
        s["read_cost"] = 0.0005 * s["reads"]
        s["control_cost"] = 0.001 * (s["deletions"] + s["recoveries"] + s["freeze_events"])
        s["net_benefit"] = -s["mean_loss"] - s["read_cost"] / n - s["control_cost"] / n
    return {"seed": seed, "n": n, "switch_at": switch_at, "noise_start": noise_start,
            "delay": delay, "reliability": reliability, "policies": stat}


def main() -> None:
    seeds = [20270120 + i for i in range(12)]
    runs = [run(seed) for seed in seeds]
    summary = {"train_seeds": seeds[:8], "heldout_seeds": seeds[8:], "policies": {}}
    for p in ["retain", "delete", "freeze", "local_downweight", "recover_probe"]:
        vals = [r["policies"][p] for r in runs]
        summary["policies"][p] = {k: mean(v[k] for v in vals) for k in
            ["mean_loss", "new_info_loss_rate", "pollution_rate", "false_recovery",
             "recoveries", "deletions", "freeze_events", "reads", "net_benefit"]}
    payload = {"status": "PARTIAL", "evidence": "synthetic_only",
               "oracle_free_policy": True, "delayed_feedback_queue": True,
               "blocked": ["no human longitudinal data", "no causal withdrawal", "no personality identification"],
               "summary": summary, "runs": runs}
    Path(__file__).with_name("report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
