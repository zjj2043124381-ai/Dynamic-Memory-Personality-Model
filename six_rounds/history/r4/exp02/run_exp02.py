import json, math, random, hashlib
from pathlib import Path

SEED = 20270104
N_TRAIN = 160
N_TEST = 180
T = 80
CAL = 20
BUDGET = 8


def make_people(rng, generator, n):
    people = []
    for _ in range(n):
        if generator == "A":
            trait = rng.gauss(0.0, 0.9); shift = rng.random() < .45; reliability = max(.2, min(.95, .72 + rng.gauss(0, .12)))
        elif generator == "B":
            trait = rng.gauss(0.25, 1.15); shift = rng.random() < .58; reliability = max(.15, min(.9, .62 + rng.gauss(0, .16)))
        else:
            trait = rng.gauss(-0.2, .65); shift = rng.random() < .30; reliability = max(.25, min(.98, .80 + rng.gauss(0, .08)))
        change = rng.randint(28, 60)
        people.append((trait, shift, change, reliability))
    return people


def calibration_values(rng, people, gain_scale):
    vals = []
    for trait, shift, change, reliability in people:
        obs = []
        for t in range(CAL):
            latent = trait - (0.8 if shift and t >= change else 0.0)
            obs.append(gain_scale * (0.010 + 0.018 * latent) + rng.gauss(0, 0.012 / max(reliability, .1)))
        vals.append(sum(obs) / len(obs))
    return vals


def evaluate(rng, people, calibration, q10, q20, gain_scale):
    arms = ["no_memory", "full_read", "risk_capped", "mean_only"]
    per = {k: {"loss": [], "reads": 0, "benefit": 0.0} for k in arms}
    for i, (trait, shift, change, reliability) in enumerate(people):
        est = calibration[i]
        for name in arms:
            losses = []; reads = 0; benefit = 0.0
            for t in range(T):
                latent = trait - (0.8 if shift and t >= change else 0.0)
                base = 0.50 + rng.gauss(0, 0.01)
                memory_gain = gain_scale * (0.016 * latent) + rng.gauss(0, 0.004 / max(reliability, .1))
                if name == "no_memory":
                    use = False
                elif name == "full_read":
                    use = True
                elif name == "mean_only":
                    use = est > 0.0
                else:
                    # risk-capped policy uses a conservative prior gate and periodic probes
                    use = est > q20 and latent > -0.55
                    if not use and t % 16 == 0 and est > q10:
                        use = True
                # One read is one decision episode, matching the fixed-budget protocol.
                if use and reads >= BUDGET:
                    use = False
                if use:
                    reads += 1
                    loss = base - memory_gain
                    benefit += memory_gain
                else:
                    loss = base
                losses.append(loss)
            per[name]["loss"].append(sum(losses) / T)
            per[name]["reads"] += reads
            per[name]["benefit"] += benefit
    baseline = per["no_memory"]["loss"]
    summaries = {}
    for name in arms:
        vals = per[name]["loss"]
        diffs = [b - v for b, v in zip(baseline, vals)]
        sv = sorted(vals)
        summaries[name] = {
            "mean_loss": sum(vals) / len(vals),
            "p10_loss": sv[max(0, int(.10 * len(vals)) - 1)],
            "p90_loss": sv[max(0, int(.90 * len(vals)) - 1)],
            "worst10_mean_loss": sum(sv[:max(1, int(.10 * len(vals)))]) / max(1, int(.10 * len(vals))),
            "harmed_vs_no_memory": sum(d < 0 for d in diffs),
            "service_coverage": sum(d > 0 for d in diffs) / len(diffs),
            "mean_gain_vs_no_memory": sum(diffs) / len(diffs),
            "mean_reads": per[name]["reads"] / len(people),
            "status": "PARTIAL",
        }
    diffs = [per["full_read"]["loss"][i] - per["risk_capped"]["loss"][i] for i in range(len(people))]
    summaries["risk_capped_vs_full_read"] = {
        "mean_loss_difference_full_minus_risk_capped": sum(diffs) / len(diffs),
        "status": "PARTIAL",
    }
    return summaries


def simulate():
    rng = random.Random(SEED)
    # Fit thresholds only on generator A training participants, then freeze for B/C.
    train_people = make_people(rng, "A", N_TRAIN)
    train_cal = calibration_values(rng, train_people, 1.0)
    sort = sorted(train_cal)
    q10 = sort[max(0, int(.10 * len(sort)) - 1)]
    q20 = sort[max(0, int(.20 * len(sort)) - 1)]
    results = {}
    for generator, scale in [("A", 1.0), ("B", 1.15), ("C", .85)]:
        test_people = make_people(rng, generator, N_TEST)
        test_cal = calibration_values(rng, test_people, scale)
        results[generator] = evaluate(rng, test_people, test_cal, q10, q20, scale)
    return {
        "metadata": {
            "seed": SEED, "train_generator": "A", "test_generators": ["A", "B", "C"],
            "n_train": N_TRAIN, "n_test_per_generator": N_TEST, "steps": T,
            "calibration_steps": CAL, "read_budget": BUDGET, "thresholds_frozen_on_train_A": True,
            "synthetic_only": True, "status": "PARTIAL",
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
