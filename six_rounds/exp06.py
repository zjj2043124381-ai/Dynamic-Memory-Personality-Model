"""Paired synthetic read, trust and durable write interventions under drift."""
import json
import math
import random
from statistics import fmean, stdev

SEED, N, CAL, END, CHANGE, BUDGET = 20270106, 120, 30, 100, 50, 12
SLOTS = tuple(CAL + i * (END - CAL) // BUDGET for i in range(BUDGET))
# Baseline intercept spread, context slope, slope shift, intercept shift.
GENERATORS = {"A": (1., .35, .8, 1.), "B": (.8, .55, .6, 1.2),
              "C": (1.2, .20, 1., .7), "D": (.6, .70, .9, 1.4)}
DRIFTS = {"stable": (0, 0), "environment": (1, 0), "user": (0, 1), "both": (1, 1)}
CELLS = tuple(f"{i:03b}" for i in range(8))
BASELINES = ("no_memory", "fixed_budget", "full_read", "online_delta")
FACTORS = ("R", "T", "W", "RT", "RW", "TW", "RTW")


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def stream(uid, generator, environment, user):
    """Common random numbers across all 16 counterfactuals per person."""
    rng = random.Random(SEED + uid)
    spread, slope, de, du = GENERATORS[generator]
    base = spread * rng.uniform(-1.2, 1.2)
    de *= environment * rng.choice((-1, 1))
    du *= user * rng.choice((-1, 1))
    for t in range(END):
        c = rng.gauss(0, .55)
        shift = (de * c + du) if t >= CHANGE else 0.
        y = int(rng.random() < sigmoid(base + slope * c + shift))
        quality = rng.choice((.65, .95))
        observed = y if rng.random() < quality else 1 - y
        yield sigmoid(.35 * c), y, rng.randint(1, 5), observed, quality


def schedule(rows):
    """Keep every message, including simultaneous and post-horizon arrivals."""
    due = [[] for _ in range(END + 5)]
    targets = []
    for t, (context_p, y, delay, observed, quality) in enumerate(rows):
        if not 1 <= delay <= 5:
            raise ValueError("Invalid feedback delay")
        due[t + delay].append((t, observed, quality))
        targets.append((context_p, y))
    warm = [z for batch in due[:CAL] for _, z, _ in batch]
    return (1 + sum(warm)) / (2 + len(warm)), targets, due


class Policy:
    def __init__(self, cell, prior):
        self.gate, self.adapt, self.filter = (bit == "1" for bit in cell)
        self.memory = prior
        self.margin = 0.
        self.awaiting = {}
        self.probe_due = False
        self.reads = self.writes = self.probes = 0

    def observe(self, batch):
        for origin, z, quality in batch:
            # Compare the forecasts actually available at the originating read.
            if origin in self.awaiting:
                context_p, then = self.awaiting.pop(origin)
                gain = (context_p - z) ** 2 - (then - z) ** 2
                self.margin = .6 * self.margin + .4 * (2 * quality - 1) * gain
            if not self.filter or quality >= .9:
                self.memory += .15 * (z - self.memory)
                self.writes += 1

    def predict(self, t, context_p):
        if t not in SLOTS:
            return context_p
        if self.gate and self.margin < -.04 and not self.probe_due:
            self.probe_due = True
            return context_p
        # One skipped slot forces a charged probe at the next opportunity.
        self.probes += int(self.probe_due)
        self.probe_due = False
        self.reads += 1
        self.awaiting[t] = (context_p, self.memory)
        weight = min(.85, max(.1, .5 + 2 * self.margin)) if self.adapt else .5
        return context_p + weight * (self.memory - context_p)


def evaluate(tape, arm):
    prior, targets, due = tape
    policy = Policy(arm, prior) if arm in CELLS else None
    q, loss, post, reads = prior, 0., 0., 0
    for t in range(CAL, END):
        cp, y = targets[t]
        if policy:
            policy.observe(due[t])
            p = policy.predict(t, cp)
        elif arm == "no_memory":
            p = cp
        elif arm == "online_delta":
            for _, z, quality in due[t]:
                q += .12 * (2 * quality - 1) * (z - q)
            p = q
        elif arm in ("fixed_budget", "full_read"):
            read = arm == "full_read" or t in SLOTS
            reads += read
            p = .5 * (prior + cp) if read else cp
        else:
            raise ValueError(arm)
        error = -math.log(p if y else 1 - p)
        loss += error
        if t >= CHANGE:
            post += error
    counts = (policy.reads, policy.writes, policy.probes) if policy else (reads, 0, 0)
    return (loss / (END - CAL), post / (END - CHANGE), *counts)


def contrast(losses, term):
    """Repeated on-minus-off differences, averaged over unselected factors."""
    axes = ["RTW".index(letter) for letter in term]
    return math.fsum(losses[cell] * (-1) ** sum(cell[i] == "0" for i in axes)
                     for cell in CELLS) / 2 ** (3 - len(axes))


def interval(deltas):
    mean = fmean(deltas)
    half = 1.96 * stdev(deltas) / math.sqrt(len(deltas))
    return [round(x, 8) for x in (mean, mean - half, mean + half)]


def summarize(people):
    means = {arm: [round(fmean(col), 8) for col in zip(*(p[arm] for p in people))]
             for arm in CELLS + BASELINES}
    losses = [{arm: item[0] for arm, item in p.items()} for p in people]
    effects = {term: interval([contrast(row, term) for row in losses]) for term in FACTORS}
    versus = {arm: interval([row["111"] - row[arm] for row in losses])
              for arm in ("000", *BASELINES)}
    return dict(arms=means, effects=effects, all_on_minus=versus)


def run():
    results, paired = {}, [[] for _ in range(N)]
    pending = 0
    for g in GENERATORS:
        for name, drift in DRIFTS.items():
            people = []
            for uid in range(N):
                tape = schedule(stream(uid, g, *drift))
                pending += sum(map(len, tape[2][END:]))
                row = {a: evaluate(tape, a) for a in CELLS + BASELINES}
                people.append(row)
                paired[uid].append(row)
            results[f"{g}/{name}"] = summarize(people)
    # Average within person first. Repeated generator and drift runs are paired.
    pooled = [{a: tuple(map(fmean, zip(*(row[a] for row in rows))))
               for a in CELLS + BASELINES} for rows in paired]
    return dict(status="PARTIAL", synthetic_only=True, seed=SEED, n_people=N,
                calibration_steps=CAL, test_steps=END - CAL, change_at=CHANGE,
                read_slots=list(SLOTS), delay_steps=[1, 5], label_accuracy=[.65, .95],
                feedback_queued=N * END * len(results), pending_at_end=pending,
                bits="R skip and probe, T adaptive weight, W high-reliability writes",
                arm_columns=["logloss", "post_change_logloss", "reads", "writes", "probes"],
                counts="Mean test long-term accesses per person. Probes included in reads.",
                effects_scale="Repeated on-off logloss differences, averaged over other bits",
                interval_columns=["mean", "paired_normal_95_low", "paired_normal_95_high"],
                pooled=summarize(pooled), results=results)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
