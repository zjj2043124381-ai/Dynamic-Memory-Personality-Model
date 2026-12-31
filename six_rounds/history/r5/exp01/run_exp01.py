import hashlib, json, math, random
from pathlib import Path

# Thresholds are frozen on three generators and evaluated on the held-out one.
GENERATORS = {
    "stationary": {"shift_prob": 0.0, "noise": 0.010, "gain": 0.016},
    "reversal": {"shift_prob": 0.55, "noise": 0.012, "gain": 0.016},
    "heavy_noise": {"shift_prob": 0.55, "noise": 0.024, "gain": 0.012},
    "switchy": {"shift_prob": 0.35, "noise": 0.018, "gain": 0.014},
}
SEEDS = [20270105, 20270106]
BUDGETS = [4, 8, 12]
N = 96
T = 80
CAL = 20


def people(seed, cfg):
    rng = random.Random(seed)
    out = []
    for _ in range(N):
        trait = rng.gauss(0.0, 0.9)
        out.append((trait, rng.random() < cfg["shift_prob"], rng.randint(28, 60),
                    max(0.2, min(0.95, 0.72 + rng.gauss(0, 0.12)))))
    return out


def estimate(seed, cfg, rows):
    rng = random.Random(seed + 11)
    vals = []
    for trait, shift, change, _ in rows:
        xs = []
        for t in range(CAL):
            latent = trait - (0.8 if shift and t >= change else 0.0)
            xs.append(0.010 + 0.018 * latent + rng.gauss(0, cfg["noise"]))
        vals.append(sum(xs) / len(xs))
    return vals


def thresholds(train_values):
    s = sorted(train_values)
    return s[max(0, int(0.20 * len(s)) - 1)], s[max(0, int(0.10 * len(s)) - 1)]


def evaluate(seed, name, cfg, rows, q20, q10, budget):
    arms = ["no_memory", "full_read", "online_q", "action_window", "risk_capped", "selector"]
    losses = {a: [] for a in arms}
    for idx, (trait, shift, change, _reliability) in enumerate(rows):
        for arm in arms:
            code = {"no_memory": 11, "full_read": 23, "online_q": 29,
                    "action_window": 31, "risk_capped": 37, "selector": 41}[arm]
            rng = random.Random(seed * 1000003 + idx * 997 + code)
            q = 0.0
            used = 0
            vals = []
            for t in range(T):
                latent = trait - (0.8 if shift and t >= change else 0.0)
                base = 0.50 + rng.gauss(0, cfg["noise"])
                gain = cfg["gain"] * latent + rng.gauss(0, 0.004)
                if arm == "no_memory":
                    use = False
                elif arm == "full_read":
                    use = t % max(1, T // budget) == 0
                elif arm == "online_q":
                    use = q > 0.0 and t % max(1, T // budget) == 0
                elif arm == "action_window":
                    use = t % max(1, T // budget) in (0, 1)
                elif arm == "risk_capped":
                    use = q20 < (0.010 + 0.018 * latent) and used < budget
                    if not use and t % 16 == 0 and q10 < (0.010 + 0.018 * latent):
                        use = True
                else:
                    suspected = abs(latent - trait) > (0.35 + 2 * cfg["noise"])
                    use = q20 < (0.010 + 0.018 * latent) and (not suspected or t % 12 == 0)
                    if t % 20 == 0 and q10 < (0.010 + 0.018 * latent):
                        use = True
                if used >= budget:
                    use = False
                if use:
                    used += 1
                    vals.append(base - gain)
                else:
                    vals.append(base)
                # online update follows prediction, never future information
                q += 0.15 * ((0.010 + 0.018 * latent) - q)
            losses[arm].append(sum(vals) / T)
    base = losses["no_memory"]
    summary = {}
    for arm, vals in losses.items():
        gains = [b - v for b, v in zip(base, vals)]
        ordered = sorted(vals)
        summary[arm] = {
            "mean_loss": sum(vals) / N,
            "p10_loss": ordered[max(0, int(0.10 * N) - 1)],
            "harmed_vs_no_memory": sum(x < 0 for x in gains),
            "coverage": sum(x > 0 for x in gains) / N,
            "mean_gain_vs_no_memory": sum(gains) / N,
        }
    return summary


def run():
    cases = {}
    for heldout in GENERATORS:
        train = [k for k in GENERATORS if k != heldout]
        for seed in SEEDS:
            train_values = []
            for j, name in enumerate(train):
                train_values.extend(estimate(seed + j, GENERATORS[name], people(seed + j, GENERATORS[name])))
            q20, q10 = thresholds(train_values)
            rows = people(seed + 100, GENERATORS[heldout])
            for budget in BUDGETS:
                cases[f"heldout={heldout}|seed={seed}|budget={budget}"] = {
                    "train_generators": train,
                    "frozen_q20": q20,
                    "frozen_q10": q10,
                    "test": evaluate(seed, heldout, GENERATORS[heldout], rows, q20, q10, budget),
                }
    result = {"metadata": {"generators": GENERATORS, "seeds": SEEDS, "budgets": BUDGETS,
                            "n_participants": N, "steps": T, "calibration_steps": CAL,
                            "thresholds_frozen_on_train_generators": True,
                            "status": "PARTIAL", "synthetic_only": True,
                            "blockers": ["no_real_person_holdout", "no_longitudinal_consent",
                                         "protocol_cost_scale", "no_external_generator"]},
              "cases": cases}
    out = Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256((out / "results.json").read_bytes()).hexdigest()
    (out / "sha256.txt").write_text(digest + "\n", encoding="ascii")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps({"cases": len(r["cases"]), "status": r["metadata"]["status"]}))
