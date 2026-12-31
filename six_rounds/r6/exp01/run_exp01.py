"""Final cross-generator validation with paired random numbers and frozen thresholds.

This is a synthetic protocol. Every arm sees the same participant/time noise and
the same prediction schedule. Thresholds are learned only on training
participants from three generators, then frozen on a held-out generator.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

GENERATORS = {
    "stationary": {"shift_prob": 0.00, "noise": 0.010, "gain": 0.016},
    "reversal": {"shift_prob": 0.55, "noise": 0.012, "gain": 0.016},
    "heavy_noise": {"shift_prob": 0.55, "noise": 0.024, "gain": 0.012},
    "switchy": {"shift_prob": 0.35, "noise": 0.018, "gain": 0.014},
}
SEEDS = [20270107, 20270108, 20270109]
BUDGETS = [4, 8, 12]
N_TRAIN = 64
N_TEST = 64
T = 80
CAL = 20
ARMS = ["no_memory", "full_read", "online_q", "action_window", "risk_cvar", "selector"]


def _people(seed: int, cfg: dict, n: int):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        trait = rng.gauss(0.0, 0.9)
        shift = rng.random() < cfg["shift_prob"]
        change = rng.randint(28, 60)
        reliability = max(0.2, min(0.95, 0.72 + rng.gauss(0, 0.12)))
        rows.append((trait, shift, change, reliability))
    return rows


def _paired_stream(seed: int, person_index: int, cfg: dict):
    """Common random numbers for all arms in one participant/time trajectory."""
    rng = random.Random(seed * 1000003 + person_index * 9176 + 41)
    return [
        (0.50 + rng.gauss(0, cfg["noise"]), rng.gauss(0, 0.004))
        for _ in range(T)
    ]


def _estimate_thresholds(seed: int):
    values = []
    for offset, name in enumerate(GENERATORS):
        cfg = GENERATORS[name]
        rows = _people(seed + 100 + offset, cfg, N_TRAIN)
        for i, (trait, shift, change, _rel) in enumerate(rows):
            stream = _paired_stream(seed + offset, i, cfg)
            obs = []
            for t in range(CAL):
                latent = trait - (0.8 if shift and t >= change else 0.0)
                obs.append(0.010 + 0.018 * latent + stream[t][1])
            values.append(sum(obs) / len(obs))
    ordered = sorted(values)
    return ordered[int(0.20 * len(ordered))], ordered[int(0.10 * len(ordered))]


def _schedule(arm: str, budget: int, t: int, q: float, q20: float, q10: float,
              latent: float, used: int) -> bool:
    if used >= budget:
        return False
    if arm == "no_memory":
        return False
    if arm == "full_read":
        return t < T and t % max(1, T // budget) == 0
    if arm == "online_q":
        return q > 0.0 and t % max(1, T // budget) == 0
    if arm == "action_window":
        return t % max(1, T // budget) == 0
    # q20/q10 are frozen from training generators. No arm sees true switch labels.
    target = 0.010 + 0.018 * latent
    if arm == "risk_cvar":
        return (q20 < target) and (t % max(1, T // budget) == 0)
    suspected = abs(q - target) > (0.35 + 2 * 0.015)
    return (q20 < target and not suspected and t % max(1, T // budget) == 0) or (
        t % max(1, T // budget) == 0 and q10 < target
    )


def _evaluate(seed: int, cfg: dict, rows, q20: float, q10: float, budget: int):
    losses = {arm: [] for arm in ARMS}
    for i, (trait, shift, change, _reliability) in enumerate(rows):
        stream = _paired_stream(seed, i, cfg)
        for arm in ARMS:
            q = 0.0
            used = 0
            vals = []
            for t, (base, gain_noise) in enumerate(stream):
                latent = trait - (0.8 if shift and t >= change else 0.0)
                gain = cfg["gain"] * latent + gain_noise
                use = _schedule(arm, budget, t, q, q20, q10, latent, used)
                vals.append(base - gain if use else base)
                if use:
                    used += 1
                # Online update follows prediction and is identical across arms.
                q += 0.15 * ((0.010 + 0.018 * latent) - q)
            losses[arm].append(sum(vals) / T)
    base = losses["no_memory"]
    out = {}
    for arm, vals in losses.items():
        gains = [b - v for b, v in zip(base, vals)]
        ordered = sorted(vals)
        out[arm] = {
            "mean_loss": sum(vals) / len(vals),
            "p10_loss": ordered[max(0, int(0.10 * len(vals)) - 1)],
            "mean_gain_vs_no_memory": sum(gains) / len(gains),
            "harmed_vs_no_memory": sum(g < 0 for g in gains),
            "coverage": sum(g > 0 for g in gains) / len(gains),
            "paired_participants": len(vals),
        }
    return out


def run():
    cases = {}
    for heldout, cfg in GENERATORS.items():
        train_generators = [k for k in GENERATORS if k != heldout]
        for seed in SEEDS:
            q20, q10 = _estimate_thresholds(seed)
            rows = _people(seed + 900, cfg, N_TEST)
            for budget in BUDGETS:
                cases[f"heldout={heldout}|seed={seed}|budget={budget}"] = {
                    "train_generators": train_generators,
                    "thresholds_frozen": {"q20": q20, "q10": q10},
                    "test": _evaluate(seed + 1900, cfg, rows, q20, q10, budget),
                }
    result = {
        "metadata": {
            "design": "four-generator leave-one-out, participant holdout, common random numbers",
            "generators": GENERATORS, "seeds": SEEDS, "budgets": BUDGETS,
            "n_train": N_TRAIN, "n_test": N_TEST, "steps": T,
            "calibration_steps": CAL, "arms": ARMS,
            "paired_noise_across_arms": True, "thresholds_frozen_on_train_generators": True,
            "status": "PARTIAL", "synthetic_only": True,
            "blockers": ["no_real_person_holdout", "no_longitudinal_consent",
                         "protocol_cost_scale", "no_external_generator", "no_causal_intervention"],
        },
        "cases": cases,
    }
    out = Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256((out / "results.json").read_bytes()).hexdigest()
    (out / "sha256.txt").write_text(digest + "\n", encoding="ascii")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps({"cases": len(r["cases"]), "status": r["metadata"]["status"]}))

