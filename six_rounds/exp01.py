"""Prequential binary choice prediction on four synthetic mechanisms."""

from collections import deque
from math import exp, log
from random import Random
from statistics import fmean


MECHANISMS = ("stable", "reversal", "inertia", "feedback")
SEEDS = (20270107, 20270108, 20270109)
TRAIN, TEST, STEPS = 16, 32, 80  # people per seed per mechanism, trials per person
RATES = (.03, .07, .15, .30, .50, .80)
WINDOWS = (1, 2, 4, 8, 16, 32)
GRID = {
    "cue_only": (0., .05, .10, .15, .20, .25),
    "reward_q": tuple((a, b) for a in (.08, .30, .70) for b in (2., 5.)),
    "action_window": WINDOWS,
    "context_window": WINDOWS,
    "always_read": RATES,
    "dynamic": RATES,
}
BOOT = 1000


def sigmoid(x):
    return 1 / (1 + exp(-x))


def trajectory(mechanism, split, seed, person):
    """Only cue, choice and chosen reward leave the simulator."""
    rng = Random(f"{mechanism}/{split}/{seed}/{person}")
    bias = rng.gauss(0, 1)
    preference = [bias + rng.gauss(0, .8) for _ in range(2)]
    switch = rng.randrange(28, 53)
    last, evidence = 0, [0., 0.]
    rows = []
    for t in range(STEPS):
        cue = rng.randrange(2)
        utility = preference[cue]
        if mechanism == "reversal" and t >= switch:
            utility = -utility
        drive = utility
        if mechanism == "inertia":
            drive = .4 * utility + 1.9 * last
        elif mechanism == "feedback":
            drive = evidence[cue]
        choice = int(rng.random() < sigmoid(.62 * (2 * cue - 1) + drive))
        last = 2 * choice - 1
        reward = int(rng.random() < sigmoid(last * utility))
        evidence[cue] = .75 * evidence[cue] + .85 * last * (2 * reward - 1)
        rows.append((cue, choice, reward))
    return tuple(rows)


def people(mechanism, split):
    size = TRAIN if split == "train" else TEST
    return [trajectory(mechanism, split, seed, person)
            for seed in SEEDS for person in range(size)]


def forecasts(rows, arm, param):
    """Yield P(choice=1) and history use before updating with the current outcome."""
    if arm == "cue_only":
        for cue, _, _ in rows:
            yield .5 + param * (2 * cue - 1), False
    elif arm == "reward_q":
        alpha, beta = param
        q = [[.5, .5], [.5, .5]]
        odds = log(.65 / .35)
        seen = [False, False]
        for cue, action, reward in rows:
            values = q[cue]
            yield sigmoid(odds * (2 * cue - 1) + beta * (values[1] - values[0])), seen[cue]
            values[action] += alpha * (reward - values[action])
            seen[cue] = True
    elif arm in ("action_window", "context_window"):
        windows = [deque(maxlen=param), deque(maxlen=param)]
        for cue, action, _ in rows:
            past = windows[cue if arm == "context_window" else 0]
            prior = .65 if cue else .35
            yield (sum(past) + 2 * prior) / (len(past) + 2), bool(past)
            past.append(action)
    elif arm in ("dynamic", "always_read"):
        profile = [.35, .65]
        visits = [0, 0]
        gain = [0., 0.]
        for cue, action, _ in rows:
            prior = .65 if cue else .35
            # Retry every eighth visit after poor paired performance.
            use = arm == "always_read" or gain[cue] >= 0 or visits[cue] % 8 == 0
            p = profile[cue] if use else prior
            yield p, use and visits[cue] > 0
            if use:
                benefit = (prior - action) ** 2 - (p - action) ** 2
                gain[cue] += .25 * (benefit - gain[cue])
            visits[cue] += 1
            profile[cue] += param * (action - profile[cue])
    else:
        raise ValueError(arm)


def score(rows, arm, param):
    error = uses = 0
    for (_, action, _), (p, use) in zip(rows, forecasts(rows, arm, param), strict=True):
        error += (action - p) ** 2
        uses += use
    return error / len(rows), uses / len(rows)


def fit(held_out):
    train = [name for name in MECHANISMS if name != held_out]
    rows = [person for name in train for person in people(name, "train")]
    params = {}
    for arm, candidates in GRID.items():
        def loss(param):
            return fmean(score(person, arm, param)[0] for person in rows)
        params[arm] = min(candidates, key=loss)
    return train, params


def summarize(strata):
    """Resample whole paired people within each equally sized test mechanism."""
    rng = Random(40031)
    results = {}
    for arm in GRID:
        scores = [person[arm] for group in strata for person in group]
        results[arm] = {"brier": fmean(x[0] for x in scores),
                        "history_fraction": fmean(x[1] for x in scores)}
        if arm == "dynamic":
            continue
        diffs = [[p["dynamic"][0] - p[arm][0] for p in group] for group in strata]
        joined = [x for group in diffs for x in group]
        boot = sorted(fmean(fmean(rng.choices(d, k=len(d))) for d in diffs)
                      for _ in range(BOOT))
        results[arm].update(dynamic_minus_arm=fmean(joined),
                            ci95=[boot[24], boot[974]],
                            dynamic_worse_people=sum(x > 0 for x in joined))
    return results


def run():
    folds, strata = {}, []
    for held_out in MECHANISMS:
        train, params = fit(held_out)
        test = [{arm: score(rows, arm, param) for arm, param in params.items()}
                for rows in people(held_out, "test")]
        strata.append(test)
        folds[held_out] = {"train": train, "selected": params, "test": summarize([test])}
    return {
        "status": "PARTIAL", "synthetic_only": True, "seeds": SEEDS, "steps": STEPS,
        "train_people_per_fold": TRAIN * len(SEEDS) * (len(MECHANISMS) - 1),
        "test_people_per_fold": TEST * len(SEEDS),
        "test_people": sum(map(len, strata)), "candidates_per_arm": len(RATES),
        "interval": "95% paired person bootstrap within mechanism, conditional on fitted models",
        "bootstrap_replicates": BOOT,
        "history_fraction": "share of predictions using past observations, not device reads",
        "folds": folds, "pooled": summarize(strata),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), sort_keys=True))
