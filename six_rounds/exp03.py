"""Paired synthetic replay. Policies see past outcomes only. Lower loss is better."""

import math
import random
from statistics import NormalDist, fmean, stdev

SEED, N, TRAIN, TEST, BUDGET = 20270106, 120, 60, 80, 8
GRID = tuple((d, c) for d in (1, 3, 6) for c in (2, 4, 8))
DRAWS = 16


def trajectories():
    rng = random.Random(SEED)
    for _ in range(N):
        base = rng.choice((.25, .75))
        regime = rng.choice(("stable", "shift", "return"))
        # Marginalize the 10% fair-coin noise for the independent evaluator.
        p = tuple(.05 + .9 * (1 - base if regime == "shift" or
                  (regime == "return" and t < TEST // 2) else base)
                  for t in range(TEST))
        train = tuple(int(rng.random() < .05 + .9 * base) for _ in range(TRAIN))
        yield train, tuple(int(rng.random() < prob) for prob in p), p


def forecasts(train, outcomes):
    """Cache potential forecasts. A short-window detector needs no archive lookup."""
    q = .5
    for y in train:
        q = .85 * q + .15 * y
    frozen, history = q, list(train[-8:])
    for y in outcomes:
        count = sum(history[-4:])
        recent = (1 + count) / 6
        trigger = abs(count - sum(history[-8:-4])) / 4 > .18
        yield trigger, (.5, recent, frozen, q, .6 * frozen + .4 * recent)
        history.append(y)
        q = .85 * q + .15 * y


def blocks(duration, cooldown, horizon=TEST, budget=BUDGET):
    if duration < 1 or cooldown < 0 or budget < 1:
        raise ValueError("Invalid clock or budget")
    lengths = tuple(min(duration, budget - n) for n in range(0, budget, duration))
    slack = horizon - budget - cooldown * (len(lengths) - 1)
    if slack < 0:
        raise ValueError("Read blocks and cooldowns cannot fit")
    return lengths, slack


def schedule(signals, duration, cooldown, budget=BUDGET):
    """Read [start, end), then pause [end, end + cooldown) between blocks."""
    lengths, slack = blocks(duration, cooldown, len(signals), budget)
    t = forced = 0
    spans = []
    for length in lengths:
        while slack and not signals[t]:
            t += 1
            slack -= 1
        # Reserve enough time for all remaining reads and inter-block pauses.
        forced += int(not signals[t])
        spans.append((t, t + length))
        t += length + cooldown
    return spans, forced


def random_schedule(rng, duration, cooldown, horizon=TEST, budget=BUDGET):
    """Uniform feasible timing via stars and bars, independent of the trajectory."""
    lengths, slack = blocks(duration, cooldown, horizon, budget)
    bars = sorted(rng.sample(range(slack + len(lengths)), len(lengths)))
    spans = []
    offset = 0
    for i, (bar, length) in enumerate(zip(bars, lengths)):
        start = offset + bar - i
        spans.append((start, start + length))
        offset += length + cooldown
    return spans


def loss(p, y):
    return -y * math.log(p) - (1 - y) * math.log1p(-p)


def evaluate(spans, cooldown, expected):
    """Positive expected differences mean a harmful read versus recent-only."""
    reads = [t for start, end in spans for t in range(start, end)]
    pauses = [t for _, end in spans[:-1] for t in range(end, end + cooldown)]
    return {
        "reads": len(reads),
        "starts": len(spans),
        "false_blocks": sum(sum(expected[s:e]) > 0 for s, e in spans),
        "false_reads": sum(expected[t] > 0 for t in reads),
        "missed": sum(v < 0 for v in expected) - sum(expected[t] < 0 for t in reads),
        "paused": len(pauses),
        "missed_paused": sum(expected[t] < 0 for t in pauses),
        "missed_exhausted": sum(v < 0 for v in expected[spans[-1][1]:]),
        "expected_excess": sum(expected[t] for t in reads),
    }


def interval(values, family=1):
    center = fmean(values)
    radius = NormalDist().inv_cdf(1 - .025 / family) * stdev(values) / math.sqrt(len(values))
    return [round(x, 7) for x in (center, center - radius, center + radius)]


def comparison(a, b, family=1):
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return {"delta_ci95": interval(delta, family), "harmed": sum(x > 0 for x in delta)}


def replay(train, outcomes, probabilities):
    signals, predictions = zip(*forecasts(train, outcomes))
    losses = [[loss(p, y) for p, y in zip(column, outcomes)]
              for column in zip(*predictions)]
    constant, recent, long, online, restored = losses
    costs = [a - b for a, b in zip(restored, recent)]
    expected = [loss(row[-1], p) - loss(row[1], p)
                for row, p in zip(predictions, probabilities)]
    baseline = fmean(recent)

    def score(spans):
        return baseline + sum(sum(costs[s:e]) for s, e in spans) / TEST

    refs = dict(constant=fmean(constant), recent_only=baseline,
                long_memory=fmean(long), online_delta=fmean(online),
                first_eight=score([(0, BUDGET)]),
                uniform_spacing=score([(t, t + 1) for t in range(0, TEST, TEST // BUDGET)]))
    return signals, score, expected, refs


def run():
    people = [replay(*path) for path in trajectories()]
    refs = {key: [row[3][key] for row in people] for key in people[0][3]}

    def cell(d, c):
        rng = random.Random(SEED * 1000 + 10 * d + c)
        policy, control, audits = [], [], []
        differences = {k: [] for k in ("false_blocks", "false_reads", "missed", "missed_paused")}
        for signals, score, expected, _ in people:
            spans, forced = schedule(signals, d, c)
            policy.append(score(spans))
            timings = [random_schedule(rng, d, c) for _ in range(DRAWS)]
            control.append(fmean(score(t) for t in timings))
            audit = evaluate(spans, c, expected)
            audits.append(dict(audit, forced=forced))
            random_audits = [evaluate(t, c, expected) for t in timings]
            for key, values in differences.items():
                values.append(audit[key] - fmean(x[key] for x in random_audits))
        totals = {k: sum(a[k] for a in audits) for k in audits[0]}
        totals["expected_excess"] = round(totals["expected_excess"] / (N * TEST), 7)
        return dict(duration=d, cooldown=c, logloss=round(fmean(policy), 7),
                    random_logloss=round(fmean(control), 7),
                    vs_random=comparison(policy, control, len(GRID) + 2),
                    count_delta_ci95_vs_random={k: interval(v) for k, v in differences.items()},
                    vs_online_delta=comparison(policy, refs["online_delta"]),
                    vs_recent=comparison(policy, refs["recent_only"]),
                    **totals)

    return {
        "experiment": "exp03", "status": "PARTIAL", "evidence": "synthetic_only",
        "seed": SEED, "n_persons": N, "train_steps": TRAIN, "test_steps": TEST,
        "budget_per_person": BUDGET, "random_draws_per_person": DRAWS,
        "protocol": [
            "Stable, permanent shift or return halfway. Fixed outcomes across all arms.",
            "A read blends the training estimate with recent-only. Forced starts ensure eight reads.",
            "Random controls match each block length and minimum cooldown. Durable ends at budget.",
            "Raw counts pool people. Count differences average paired per-person counts.",
            "False means positive conditional expected excess vs recent, summed for entire blocks.",
            "Missed counts every beneficial unread step, including cooldown and exhausted budget.",
            "Expected excess and observed log losses are per test step.",
            "Intervals [mean, low, high] use person-level normal SE. Deltas are policy minus reference.",
            "Bonferroni over 11 timing contrasts. Other intervals are pointwise. Harm uses observed loss.",
        ],
        "beneficial_steps": sum(v < 0 for _, _, expected, _ in people for v in expected),
        "baseline_logloss_ci95": {k: interval(v) for k, v in refs.items()},
        "probe": cell(1, 0), "durable": cell(BUDGET, 0),
        "grid": [cell(d, c) for d, c in GRID],
    }
