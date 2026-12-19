"""Synthetic forward prediction of hint use, with exogenous dated experiences.

Each person's event stream continues across the lock. A reported event ages
from occurrence, and is usable from its release day, before that day's choice.
Choices never become events. Only rolling_study permits the previous answer
as a separate predictor. Random numbers are shared across response laws.
"""

from collections.abc import Iterator
from functools import lru_cache
from itertools import islice
from math import exp, log1p, sqrt
from statistics import fmean, stdev
from typing import NamedTuple

from .memory import Memory, predict, sigmoid
from .simulation import _uniform

PEOPLE = 96
BLOCKS = 12  # per phase
PROBES = (2, 4, 10, 24)
DELAYS = (0, 0, 1, 3, 7)
LOCK = 28 * BLOCKS
PERSON_STEP = 0x9E3779B9
# One intercept, three draws for each of three events and two per probe per block.
DRAWS_PER_PERSON = 1 + 2 * BLOCKS * (3 * 3 + 2 * len(PROBES))
WORLDS = ("dual", "single", "null", "no_context")
SELECTION_WORLDS = WORLDS + ("stable", "switch")
TYPE_DAYS = (1.5, 12.0)
ROLLING_WORLDS = {
    "dual_ar": ("dual", 0.7), "single_ar": ("single", 0.7), "ar": ("null", 0.7),
    "dual": ("dual", 0.0), "null": ("null", 0.0),
}
AR_GRID = (0.0, -0.8, 0.8)
KERNELS = ("single", "hyperbolic", "dual", "dual_no_context")
SEARCHES = ("standard", "wide", "dense", "fine-gains", "fine-time")
STRATEGIES = {
    "S": "shared time scale and gain",
    "T": "individual time scale at S's gain; gain zero keeps the static fit",
    "P": "individual time scale and gain",
}


class Search(NamedTuple):
    days: tuple[float, ...]
    gains: tuple[float, ...]
    features: tuple[tuple[str, float | None], ...]


@lru_cache(maxsize=len(SEARCHES))
def _search(name):
    """Vary the tuning budget symmetrically across all four kernels."""
    if name not in SEARCHES:
        raise ValueError("unknown search grid")
    octaves = 9 if name in ("wide", "dense") else 6
    steps = 4 if name in ("fine-time", "dense") else 2
    days = tuple(2 ** (i / steps) for i in range(octaves * steps + 1))
    stride = 1 if name in ("fine-gains", "dense") else 3
    gains = tuple(3 * i / 5 for i in range(stride, 10, stride))
    features = (("recent", None), ("equal", None)) + tuple(
        (model, h) for model in KERNELS for h in days
    )
    return Search(days, gains, features)


DEFAULT = _search("standard")


class Event(NamedTuple):
    memory: Memory
    released: int
    context: int


class Row(NamedTuple):
    day: int
    features: tuple[float, ...]
    answers: tuple[int, ...]


class Fit(NamedTuple):
    feature: int | None
    gain: float
    intercepts: tuple[float, ...]
    ar: float = 0.0


def _kernel(name, h, age):
    if name == "single":
        return 2 ** (-age / h)
    if name == "hyperbolic":
        return 1 / (1 + age / h)
    # h=8 gives the reference 2/45 day pair. Only the common scale varies.
    return (2 ** (-age / (h / 4)) + 2 ** (-age / (45 * h / 8))) / 2


@lru_cache(maxsize=160)
def _ages(name, h):
    """Only deterministic kernel values enter the cache, never observations."""
    return tuple(_kernel(name, h, t) for t in range(2 * LOCK))


def _snapshot(events, day, context, grid=DEFAULT, *, selection_index=None):
    """Compute evidence on the study's integer days; recent uses occurrence time."""
    visible = [e for e in events if e.memory.day <= day and e.released <= day]
    memories = [e.memory for e in visible]
    matches = {e.memory.key: 1.0 if e.context == context else 0.1 for e in visible}
    if any((day - m.day) % 1 or day - m.day >= 2 * LOCK for m in memories):
        raise ValueError("age outside the study's integer-day table")
    raw = [(int(day - m.day), m.confidence, m.value) for m in memories]
    matched = [(t, q * matches[m.key], v) for m, (t, q, v) in zip(memories, raw)]

    def evidence(rows, table=None):
        signed = total = 0.0
        for t, q, v in rows:
            w = q if table is None else q * table[t]
            signed += w * v
            total += w
        return signed / (1 + total)

    last = [min(matched, key=lambda r: r[0])] if matched else []
    features = (evidence(last), evidence(matched)) + tuple(
        evidence(raw if name == "dual_no_context" else matched, _ages(name, h))
        for name, h in grid.features[2:]
    )

    # Off-grid generator. Its shape, gain and intercepts are hidden from fitting.
    def dual(k):
        return predict(memories, day, matches=k, fast_days=1.4, slow_days=57).evidence

    single = evidence([(t, q * 2 ** (-t / 6.5), v) for t, q, v in matched])
    signals = (dual(matches), single, 0.0, dual(None))
    if selection_index is not None:
        # The hidden type changes only the response law, never the feature vector.
        k = selection_index % 2
        stable = evidence(matched, _ages("single", TYPE_DAYS[k]))
        switch = stable if day <= LOCK else evidence(matched, _ages("single", TYPE_DAYS[1 - k]))
        signals += (stable, switch)
    return features, signals


def _person(seed: int, grid=DEFAULT, *, rolling=False, selection_index=None) -> Iterator[Row]:
    rng = _uniform(seed)
    baseline = 2.5 * (next(rng) - 0.5)
    if rolling:
        laws = [(WORLDS.index(key), ar) for key, ar in ROLLING_WORLDS.values()]
        previous = [0] * len(laws)
    events = []
    for start in range(1, 2 * LOCK + 1, 28):
        for day in range(start, start + 3):
            sign = 1 if next(rng) < 0.5 else -1
            context = int(next(rng) < 0.5)
            delay = DELAYS[int(len(DELAYS) * next(rng))]
            events.append(Event(Memory(str(day), day, sign, 0.5), day + delay, context))
        for offset in PROBES:
            day = start + offset
            features, signals = _snapshot(events, day, int(next(rng) < 0.5), grid,
                                          selection_index=selection_index)
            u = next(rng)
            if rolling:
                answers = tuple(int(u < sigmoid(baseline + 3.25 * signals[j] + ar * lag))
                                for (j, ar), lag in zip(laws, previous))
                previous = [2 * y - 1 for y in answers]
            else:
                answers = tuple(int(u < sigmoid(baseline + 3.25 * z)) for z in signals)
            yield Row(day, features, answers)


def _profile(logits, y):
    """Profile a person's logit intercept with fixed unit ridge penalty."""
    count = sum(y)
    factors = [exp(-x) for x in logits]
    b = 0.0
    for _ in range(32):
        scale = exp(-b)
        residual, info = count - b, 1.0
        for factor in factors:
            p = 1 / (1 + scale * factor)
            residual -= p
            info += p * (1 - p)
        step = max(-2.0, min(2.0, residual / info))
        b += step
        if abs(step) < 1e-9:
            break
    else:
        raise RuntimeError("intercept fit did not converge")
    loss = sum(log1p(exp(x + b)) - a * (x + b) for x, a in zip(logits, y))
    return loss + b * b / 2, b


def _fit(past, world, grid=DEFAULT, *, rolling=False, candidates=None):
    """Minimize pooled penalized training loss, with one intercept per person."""
    if any(r.day > LOCK for rows in past for r in rows):
        raise ValueError("future row in training")
    labels = [[row.answers[world] for row in rows] for rows in past]
    fits, costs = {}, {}
    if rolling:
        lags = [[0] + [2 * a - 1 for a in y[:-1]] for y in labels]
        names = ("single", "dual")
    else:
        pooled = [a for y in labels for a in y]
        _, common = _profile([0.0] * len(pooled), pooled)
        fits["constant"] = Fit(None, 0.0, (common,) * len(past))
        names = tuple(dict.fromkeys(name for name, _ in grid.features))

    def consider(j, gain, targets):
        offsets = [[gain * r.features[j] for r in rows] if j is not None else [0.0] * len(rows)
                   for rows in past]
        for ar in (AR_GRID if rolling else (0.0,)):
            xs = offsets if ar == 0 else [
                [x + ar * lag for x, lag in zip(xx, ll)] for xx, ll in zip(offsets, lags)
            ]
            trials = [_profile(x, y) for x, y in zip(xs, labels)]
            cost = sum(loss for loss, _ in trials)
            keys = list(targets) if ar == 0 else []
            if rolling:
                keys.extend(k + "_ar" for k in targets)
            for key in keys:
                if candidates is not None and key in candidates:
                    candidates[key].append((j, gain, trials))
                if key not in costs or cost < costs[key]:  # first wins ties
                    fits[key] = Fit(j, gain, tuple(b for _, b in trials), ar)
                    costs[key] = cost

    consider(None, 0.0, ("personal", *names))
    # Preserve original feature indices, including the two static evidence columns.
    for j, (name, _) in enumerate(grid.features):
        if name in names:
            for gain in grid.gains:
                consider(j, gain, (name,))
    return fits


def _selection_fits(past, world, grid=DEFAULT):
    """Reuse the exact pooled search and lock all three rules before evaluation."""
    menus = {name: [] for name in KERNELS}
    pooled = _fit(past, world, grid, rolling=False, candidates=menus)
    shared = {name: [(fit.feature, fit.gain, b) for b in fit.intercepts]
              for name, fit in pooled.items() if name in menus or name == "personal"}
    locks = {s: shared.copy() for s in STRATEGIES}
    for name, menu in menus.items():
        fixed = [c for c in menu if c[1] == pooled[name].gain]
        for strategy, options in (("T", fixed), ("P", menu)):
            selected = []
            for i in range(len(past)):
                j, gain, trials = min(options, key=lambda c: c[2][i][0])
                selected.append((j, gain, trials[i][1]))
            locks[strategy][name] = selected
    return locks


def _paired(values):
    """Conditional on the locked fits, one paired difference per person."""
    mean = fmean(values)
    se = stdev(values) / sqrt(len(values))
    return {"mean": mean, "se": se, "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def _person_losses(rows, world, j, gain, b, ar=0.0, lag=0):
    loss = brier = 0.0
    for row in rows:
        z = b if j is None else b + gain * row.features[j]
        if ar:
            z += ar * lag
        y = row.answers[world]
        loss += log1p(exp(z)) - y * z
        brier += (sigmoid(z) - y) ** 2
        if ar:
            lag = 2 * y - 1
    return loss / len(rows), brier / len(rows)


def _selection_score(locks, future, world):
    if any(r.day <= LOCK for rows in future for r in rows):
        raise ValueError("training row in evaluation")
    scores = {
        s: {name: [_person_losses(rows, world, *params)
                   for rows, params in zip(future, choices, strict=True)]
            for name, choices in models.items()}
        for s, models in locks.items()
    }
    pairs = (("single", "dual"), ("hyperbolic", "dual"), ("dual", "personal"),
             ("dual_no_context", "dual"), ("dual", "shared_dual"), ("shared_single", "single"))
    result = {}
    for s, models in scores.items():
        row = {"dual_nonzero_gain_rate": fmean(g > 0 for _, g, _ in locks[s]["dual"]),
               "models": {k: dict(log_loss=fmean(x for x, _ in rows),
                                  brier=fmean(y for _, y in rows)) for k, rows in models.items()}}
        reference = dict(models, shared_dual=scores["S"]["dual"], shared_single=scores["S"]["single"])
        for i, metric in enumerate(("log_loss", "brier")):
            row[metric] = {f"{a}_minus_{b}": fmean(x[i] - y[i] for x, y in zip(reference[a], reference[b]))
                           for a, b in pairs}
        result[s] = row
    return result


def _score(fits, future, world, grid=DEFAULT, *, last_choices=None):
    if any(r.day <= LOCK for rows in future for r in rows):
        raise ValueError("training row in evaluation")
    reference = "dual_ar" if last_choices is not None else "dual"
    scores, models = {}, {}
    for name, (j, gain, intercepts, ar) in fits.items():
        results = []
        for i, (b, rows) in enumerate(zip(intercepts, future, strict=True)):
            lag = 0 if last_choices is None else 2 * last_choices[i] - 1
            results.append(_person_losses(rows, world, j, gain, b, ar, lag))
        scores[name] = results
        h = grid.features[j][1] if j is not None else None
        halves = [] if h is None else ([h / 4, 45 * h / 8] if name.startswith("dual") else [h])
        models[name] = dict(log_loss=fmean(x for x, _ in results),
                            brier=fmean(y for _, y in results), gain=gain,
                            half_lives_days=halves)
        if last_choices is not None:
            models[name]["ar"] = ar
    paired, person_rows = {}, []
    for name, results in scores.items():
        diffs = [(a - x, b - y) for (a, b), (x, y) in zip(results, scores[reference])]
        paired[name] = {"log_loss": _paired([d[0] for d in diffs]),
                        "brier": _paired([d[1] for d in diffs])}
        for i, (score, diff) in enumerate(zip(results, diffs)):
            person_rows.append([i + 1, name, fits[name].intercepts[i], *score, *diff])
    return dict(models=models, paired=paired, person_rows=person_rows)


def study(seed: int, *, search: str = "standard") -> dict:
    """Fit on days 1..336, then generate and score the same people on days 337..672."""
    return _run(seed, search, rolling=False)


def rolling_study(seed: int, *, search: str = "standard") -> dict:
    """Compare fixed event kernels with and without one observed answer lag."""
    return _run(seed, search, rolling=True)


def selection_study(seed: int) -> dict:
    """Compare shared and individual tuning under homogeneous, stable and switching laws."""
    return _run(seed, "standard", rolling=False, selection=True)


def _run(seed, search, *, rolling, selection=False):
    if type(seed) is not int or not 1 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer in [1, 2147483647]")
    grid = _search(search)
    names = tuple(ROLLING_WORLDS) if rolling else WORLDS
    streams = [_person(seed + PERSON_STEP * i, grid, rolling=rolling,
                       selection_index=i if selection else None) for i in range(PEOPLE)]
    n = BLOCKS * len(PROBES)
    past = [tuple(islice(stream, n)) for stream in streams]
    if selection:
        names = SELECTION_WORLDS
        # Switch and stable share all training answers and the very same locked predictors.
        fits = [_selection_fits(past, w, grid) for w in range(len(names) - 1)]
        fits.append(fits[names.index("stable")])
    else:
        fits = [_fit(past, w, grid, rolling=rolling) for w in range(len(names))]
    future = [tuple(stream) for stream in streams]
    worlds = {}
    for w, name in enumerate(names):
        if selection:
            worlds[name] = _selection_score(fits[w], future, w)
            continue
        last = [rows[-1].answers[w] for rows in past] if rolling else None
        worlds[name] = _score(fits[w], future, w, grid, last_choices=last)
    design = dict(
        people=PEOPLE, train_days=[1, LOCK], lock_day=LOCK, test_days=[LOCK + 1, 2 * LOCK],
        train_per_person=n, test_per_person=n, block_days=28, probe_offsets=list(PROBES),
        event_offsets=[0, 1, 2], release_delay_draws_days=list(DELAYS),
        visible="released by probe day; age from occurrence; recent uses latest occurrence",
        history="exogenous events only; no choice feedback or post-lock parameter updates",
        generator=dict(dual_days=[1.4, 57], single_days=6.5, slow_share=0.5,
                       gain=3.25, baseline_uniform=[-1.25, 1.25], mismatch_weight=0.1,
                       null="personal intercept only", no_context="dual with all matches equal to 1"),
        search=search, choices_per_kernel=1 + len(grid.days) * len(grid.gains),
        grid_days=list(grid.days), dual_days="[h/4, 45h/8]", gains=[0.0, *grid.gains],
        fit="sum of training log losses plus sum of squared intercepts / 2",
        paired="competitor minus dual; mean +/- 1.96 sample SD / sqrt(people), fixed fits",
        person_columns=["person", "model", "intercept", "log_loss", "brier",
                        "log_loss_minus_dual", "brier_minus_dual"],
    )
    if rolling:
        design["generator"].pop("no_context")
        design["generator"]["laws"] = {
            name: dict(signal=signal, ar=ar) for name, (signal, ar) in ROLLING_WORLDS.items()
        }
        design.update(
            history="lag = 2 * previous answer - 1, zero at first visit only; "
                    "carry last training answer forward; update lag after scoring, no refit",
            reference="dual_ar", ar_grid=list(AR_GRID),
            choices_without_ar=design["choices_per_kernel"],
            choices_per_kernel=design["choices_per_kernel"] * len(AR_GRID),
            paired=design["paired"].replace("minus dual", "minus dual_ar"),
        )
        design["person_columns"][-2:] = ["log_loss_minus_dual_ar", "brier_minus_dual_ar"]
    if selection:
        design.pop("person_columns")
        design["generator"].update(
            stable=dict(kernel="single", zero_based_even_days=TYPE_DAYS[0],
                        zero_based_odd_days=TYPE_DAYS[1], type_visible_to_fit=False),
            switch=dict(swap_from_day=LOCK + 1, training_and_fits="stable",
                        rule="swap readout half-lives for all visible events; "
                             "keep events, intercepts and uniform draws fixed"),
        )
        design.update(strategies=STRATEGIES.copy(),
                      fit="profile training log loss plus squared intercept / 2 per person; "
                          "minimize sum for S, individual loss for T and P; first wins ties",
                      paired="mean within-person loss difference; shared_dual and shared_single "
                             "refer to S; positive shared_single_minus_single favors individual tuning")
    return dict(synthetic=True, seed=seed, design=design, worlds=worlds)
