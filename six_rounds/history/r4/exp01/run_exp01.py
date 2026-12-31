import hashlib, json, math, random
from pathlib import Path

SEEDS = [20270104, 20270105, 20270106]
GENERATORS = {
    "stationary": {"shift_prob": 0.0, "noise": 0.010, "gain": 0.016},
    "reversal": {"shift_prob": 0.55, "noise": 0.012, "gain": 0.016},
    "heavy_noise": {"shift_prob": 0.55, "noise": 0.024, "gain": 0.012},
}
BUDGETS = [4, 8, 12]
N = 120
T = 80
CAL = 20


def one_case(seed, generator_name, budget):
    cfg = GENERATORS[generator_name]
    rng = random.Random(seed)
    people = []
    for _ in range(N):
        trait = rng.gauss(0.0, 0.9)
        shift = rng.random() < cfg["shift_prob"]
        change = rng.randint(28, 60)
        reliability = max(0.2, min(0.95, 0.72 + rng.gauss(0, 0.12)))
        people.append((trait, shift, change, reliability))

    # Calibration is deliberately pre-test only. Each arm sees the same stream.
    estimates = []
    for trait, shift, change, reliability in people:
        vals = []
        for t in range(CAL):
            latent = trait - (0.8 if shift and t >= change else 0.0)
            vals.append(0.010 + 0.018 * latent + rng.gauss(0, cfg["noise"]))
        estimates.append(sum(vals) / len(vals))
    q20 = sorted(estimates)[max(0, int(0.20 * N) - 1)]
    q10 = sorted(estimates)[max(0, int(0.10 * N) - 1)]
    arms = ["no_memory", "full_read", "risk_capped", "selector"]
    losses = {arm: [] for arm in arms}
    reads = {arm: 0 for arm in arms}
    for idx, (trait, shift, change, reliability) in enumerate(people):
        for arm in arms:
            arm_code = {"no_memory": 11, "full_read": 23, "risk_capped": 37, "selector": 41}[arm]
            arm_rng = random.Random(seed * 1000003 + idx * 997 + arm_code)
            used = 0
            person_losses = []
            for t in range(T):
                latent = trait - (0.8 if shift and t >= change else 0.0)
                base = 0.50 + arm_rng.gauss(0, cfg["noise"])
                gain = cfg["gain"] * latent + arm_rng.gauss(0, 0.004)
                if arm == "no_memory":
                    use = False
                elif arm == "full_read":
                    # Equal budget means a fixed schedule, not unlimited access.
                    use = (t % max(1, T // budget)) == 0
                elif arm == "risk_capped":
                    # Calibrated risk cap with a sparse probe after long abstention.
                    use = estimates[idx] > q20 and latent > -0.55
                    if not use and t % 16 == 0 and estimates[idx] > q10:
                        use = True
                else:
                    # Mechanism selector abstains under noise and probes after a suspected change.
                    suspected = abs(latent - estimates[idx]) > (0.35 + 2 * cfg["noise"])
                    use = estimates[idx] > q20 and (not suspected or t % 12 == 0)
                    if t % 20 == 0 and estimates[idx] > q10:
                        use = True
                if use and used >= budget:
                    use = False
                if use:
                    used += 1
                    reads[arm] += 1
                    person_losses.append(base - gain)
                else:
                    person_losses.append(base)
            losses[arm].append(sum(person_losses) / T)

    baseline = losses["no_memory"]
    summary = {}
    for arm in arms:
        vals = losses[arm]
        improvements = [b - v for b, v in zip(baseline, vals)]
        ordered = sorted(vals)
        summary[arm] = {
            "mean_loss": sum(vals) / N,
            "p10_loss": ordered[max(0, int(0.10 * N) - 1)],
            "harmed_vs_no_memory": sum(x < 0 for x in improvements),
            "coverage": sum(x > 0 for x in improvements) / N,
            "mean_gain_vs_no_memory": sum(improvements) / N,
            "mean_reads": reads[arm] / N,
        }
    full = losses["full_read"]
    for arm in ["risk_capped", "selector"]:
        diffs = [f - v for f, v in zip(full, losses[arm])]
        boot_rng = random.Random(seed + 77)
        boots = sorted(sum(diffs[boot_rng.randrange(N)] for _ in range(N)) / N for _ in range(1000))
        summary[f"{arm}_vs_full_read"] = {
            "mean_loss_difference_full_minus_arm": sum(diffs) / N,
            "bootstrap95": [boots[25], boots[975]],
        }
    return summary


def run():
    cases = {}
    for generator in GENERATORS:
        for seed in SEEDS:
            for budget in BUDGETS:
                cases[f"{generator}|seed={seed}|budget={budget}"] = one_case(seed, generator, budget)
    out = Path(__file__).parent
    result = {
        "metadata": {
            "seeds": SEEDS,
            "generators": GENERATORS,
            "budgets": BUDGETS,
            "n_participants": N,
            "steps": T,
            "calibration_steps": CAL,
            "status": "PARTIAL",
            "synthetic_only": True,
            "blockers": ["no_real_person_holdout", "no_longitudinal_consent", "protocol_cost_scale", "no_external_generator"],
        },
        "cases": cases,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256((out / "results.json").read_bytes()).hexdigest()
    (out / "sha256.txt").write_text(digest + "\n", encoding="ascii")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: v for k, v in list(result["cases"].items())[:3]}, indent=2))

