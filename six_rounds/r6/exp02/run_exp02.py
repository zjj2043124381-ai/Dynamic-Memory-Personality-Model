import hashlib
import json
import math
import random
from pathlib import Path

SEED = 20270105
N_TRAIN = 180
N_TEST = 180
CAL = 20
T = 80
BUDGET = 8
ALPHA = 0.10


def make_people(rng, generator, n):
    out = []
    for pid in range(n):
        if generator == "A":
            trait = rng.gauss(0.0, 0.9)
            reliability = max(0.2, min(0.95, 0.72 + rng.gauss(0, 0.12)))
            shift_prob = 0.45
        elif generator == "B":
            trait = rng.gauss(0.25, 1.15)
            reliability = max(0.15, min(0.9, 0.62 + rng.gauss(0, 0.16)))
            shift_prob = 0.58
        else:
            trait = rng.gauss(-0.2, 0.65)
            reliability = max(0.25, min(0.98, 0.80 + rng.gauss(0, 0.08)))
            shift_prob = 0.30
        shift = rng.random() < shift_prob
        change = rng.randint(28, 60)
        out.append({"id": f"{generator}-{pid:04d}", "trait": trait, "shift": shift,
                    "change": change, "reliability": reliability})
    return out


def calibration(rng, people, scale):
    values = {}
    for p in people:
        obs = []
        for t in range(CAL):
            latent = p["trait"]
            obs.append(scale * (0.01 + 0.018 * latent) + rng.gauss(0, 0.012 / p["reliability"]))
        values[p["id"]] = sum(obs) / len(obs)
    return values


def cvar(values, alpha=ALPHA):
    if not values:
        return math.nan
    ordered = sorted(values, reverse=True)
    k = max(1, math.ceil(alpha * len(ordered)))
    return sum(ordered[:k]) / k


def fit_cvar_policy(train_people, train_cal):
    # Freeze a threshold from participant-holdout training data only. The
    # objective protects the worst 10% loss while retaining positive gain.
    candidates = sorted(set([0.0] + [round(train_cal[p["id"]], 6) for p in train_people]))
    best = None
    for threshold in candidates:
        losses = []
        for p in train_people:
            use = train_cal[p["id"]] > threshold
            latent = p["trait"]
            base = 0.5
            gain = 0.016 * latent if use else 0.0
            losses.append(base - gain)
        score = cvar(losses) + 0.10 * (sum(losses) / len(losses))
        key = (score, threshold)
        if best is None or key < best[0]:
            best = (key, threshold)
    return {"threshold": best[1], "alpha": ALPHA, "train_cvar_score": best[0][0]}


def evaluate(rng, people, cal, policy):
    arms = ["no_memory", "full_read", "mean_only", "risk_cvar"]
    per = {a: [] for a in arms}
    reads = {a: 0 for a in arms}
    for p in people:
        row = {a: [] for a in arms}
        used = {a: 0 for a in arms}
        for t in range(T):
            latent = p["trait"] - (0.8 if p["shift"] and (CAL + t) >= p["change"] else 0.0)
            base = 0.50 + rng.gauss(0, 0.01)
            mem_gain = 0.016 * latent + rng.gauss(0, 0.004 / p["reliability"])
            for arm in arms:
                if arm == "no_memory":
                    use = False
                elif arm == "full_read":
                    use = True
                elif arm == "mean_only":
                    use = cal[p["id"]] > 0.0
                else:
                    # Risk-sensitive policy uses a frozen training threshold,
                    # with a periodic probe only after the time holdout starts.
                    use = cal[p["id"]] > policy["threshold"]
                    if not use and t % 16 == 0 and cal[p["id"]] > 0.0:
                        use = True
                if use and used[arm] >= BUDGET:
                    use = False
                if use:
                    used[arm] += 1
                row[arm].append(base - mem_gain if use else base)
        for arm in arms:
            per[arm].append(sum(row[arm]) / T)
            reads[arm] += used[arm]
    baseline = per["no_memory"]
    summary = {}
    for arm in arms:
        vals = per[arm]
        diffs = [b - v for b, v in zip(baseline, vals)]
        summary[arm] = {
            "mean_loss": sum(vals) / len(vals),
            "cvar10_loss": cvar(vals),
            "p10_loss": sorted(vals)[max(0, math.ceil(0.1 * len(vals)) - 1)],
            "worst10_mean_loss": sum(sorted(vals)[:max(1, math.ceil(0.1 * len(vals)))]) / max(1, math.ceil(0.1 * len(vals))),
            "harmed_vs_no_memory": sum(d < 0 for d in diffs),
            "service_coverage": sum(d > 0 for d in diffs) / len(diffs),
            "mean_gain_vs_no_memory": sum(diffs) / len(diffs),
            "mean_reads": reads[arm] / len(people),
            "status": "PARTIAL",
        }
    summary["risk_cvar_vs_full_read"] = {
        "mean_loss_difference_full_minus_risk_cvar": summary["full_read"]["mean_loss"] - summary["risk_cvar"]["mean_loss"],
        "cvar10_difference_full_minus_risk_cvar": summary["full_read"]["cvar10_loss"] - summary["risk_cvar"]["cvar10_loss"],
        "status": "PARTIAL",
    }
    return summary


def simulate():
    rng = random.Random(SEED)
    train = make_people(rng, "A", N_TRAIN)
    train_cal = calibration(rng, train, 1.0)
    policy = fit_cvar_policy(train, train_cal)
    results = {}
    for gen, scale in [("A", 1.0), ("B", 1.15), ("C", 0.85), ("D", 1.25)]:
        test = make_people(rng, gen, N_TEST)
        cal = calibration(rng, test, scale)
        results[gen] = evaluate(rng, test, cal, policy)
    return {
        "metadata": {
            "seed": SEED,
            "fit_generator": "A",
            "test_generators": ["A", "B", "C", "D"],
            "participant_holdout": True,
            "time_holdout": {"calibration_steps": CAL, "test_steps": T},
            "generator_holdout": True,
            "risk_objective": "CVaR10 + 0.10*mean_loss",
            "alpha": ALPHA,
            "read_budget": BUDGET,
            "threshold_frozen_on_train_A": True,
            "policy": policy,
            "synthetic_only": True,
            "status": "PARTIAL",
            "blockers": ["no_real_person_holdout", "no_longitudinal_consent", "protocol_cost_scale", "cross_generator_is_synthetic"],
        },
        "results": results,
    }


if __name__ == "__main__":
    out = Path(__file__).parent
    result = simulate()
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "sha256.txt").write_text(hashlib.sha256((out / "results.json").read_bytes()).hexdigest() + "\n", encoding="ascii")
    print(json.dumps(result["results"], indent=2))


