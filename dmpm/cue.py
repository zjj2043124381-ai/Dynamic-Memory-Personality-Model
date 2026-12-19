"""Synthetic 28-day prospective test. No carry-over, missingness or real people.

Six context labels recur across domains. An early success favours repeating the
action, a failure favours switching. Context match is binary, confidence is 1.
Natural choices share the fitted readout family. In success_only, the cue
changes repeat probability directly, without reweighting any memory. Only the
simulator sees the latent traits. No test answer enters a fit or a forecast.
"""

from math import exp, isfinite, log, sqrt
from random import Random
from statistics import fmean
from typing import NamedTuple


class Event(NamedTuple):
    day: int
    context: int
    action: int
    success: int


class History(NamedTuple):
    pid: str
    events: tuple[Event, ...]


class Item(NamedTuple):
    day: int
    context: int
    target: int | None = None


class Answers(NamedTuple):
    pid: str
    transfer: tuple[int, ...]
    trial: tuple[tuple[int, int], ...]  # (randomized arm, observed action)


class Model(NamedTuple):
    rate: float
    halves: tuple[float, float]
    shared: float
    rho: float
    constant_g: float
    best: str
    dev_losses: tuple[float, ...]
    single_half: float
    g_by_success: tuple[float, float]  # failure, success
    g_symmetric: tuple[float, float]  # opposite effects from one development estimate


class Locked(NamedTuple):
    history: History
    intercept: float
    slow: float
    partner: int | None
    transfer: tuple[tuple[float, ...], ...]  # model order NAMES
    swapped: tuple[float, ...] | None
    arms: tuple[tuple[float, float], ...]  # (neutral, related)
    repeat: tuple[tuple[float, float], ...]  # locked q0, q1 for repeating the old action
    swapped_repeat: tuple[tuple[float, float], ...] | None


EARLY = (1, 3, 5, 7)
LATE = (10, 14, 21, 28)
SCHEDULE = tuple(
    item for i, day in enumerate(LATE)
    for item in ([Item(day, (2*i + j) % 6) for j in range(2)] +
                 [Item(day, (i+j) % 6, 6*j + (i+j) % 6) for j in range(4)])
)
TRANSFER = tuple(q for q in SCHEDULE if q.target is None)
TRIAL = tuple(q for q in SCHEDULE if q.target is not None)
BASELINES = ("population", "frequency", "recent", "shared", "single")
NAMES = BASELINES + ("personal",)
WORLDS = ("heterogeneous", "homogeneous", "reversed", "success_only")
DIRECT_STEP = .12  # Additive repeat probability, independent of the fitted log multiplier.
DIRECT_CLIP = (DIRECT_STEP, 1. - DIRECT_STEP)
RHO_GRID = (0., -.55, .55, -1.1, 1.1, -1.65, 1.65)
SINGLE_GRID = (.5, 1., 1.5, 2., 3., 4., 6., 9., 14., 21., 28., 35.)
SHARED_GRID = tuple(((f, s), d) for f in (.5, 2.) for s in (14., 35.)
                    for d in (.2, .5, .8))


def _p(events, item, b, slow, halves, rho=0.):
    # Divide all terms by max(1, exp(rho)) to avoid overflow.
    fast_h, slow_h = halves
    scale = exp(-max(rho, 0.))
    total, signed = scale, 0.
    for j, e in enumerate(events):
        if e.context != item.context:
            continue
        age = item.day - e.day
        w = (1-slow)*2**(-age/fast_h) + slow*2**(-age/slow_h)
        w *= exp(min(0., rho)) if j == item.target else scale
        total += w
        signed += w * (2*e.action-1) * (2*e.success-1)
    return 1 / (1 + exp(-b - 3.6*signed/total))


def _traits(seed, pid, world):
    if world not in WORLDS:
        raise ValueError("unknown synthetic world")
    rng = Random(f"{seed}/{pid}/traits")
    return rng.uniform(-1.1, 1.1), .5 if world == "homogeneous" else rng.choice((.02, .98))


def simulate_history(seed, n, cohort="test", world="heterogeneous"):
    if cohort not in ("dev", "test") or n < 1:
        raise ValueError("expected a nonempty dev or test cohort")
    people = []
    for i in range(n):
        pid = f"{cohort}/{i}"
        b, slow = _traits(seed, pid, world)
        rng = Random(f"{seed}/{pid}/early")
        events = []
        for day in EARLY:
            for c in range(6):
                p = _p(events, Item(day, c), b, slow, (.5, 14.))
                events.append(Event(day, c, int(rng.random() < p), int(rng.random() < .65)))
        people.append(History(pid, tuple(events)))
    return tuple(people)


def _direct_repeat(p_a, old):
    """Reserve headroom in both arms before applying a fixed success-only shift."""
    raw = p_a if old.action else 1-p_a
    lo, hi = DIRECT_CLIP
    neutral = min(hi, max(lo, raw))
    return neutral, neutral + DIRECT_STEP*(2*old.success-1)


def _draw(seed, history, world, effect):
    """Independent fair coins at entry. Only the assigned outcome is observed."""
    pid, events = history
    b, slow = _traits(seed, pid, world)
    if not isfinite(effect):
        raise ValueError("effect must be finite")
    if world == "reversed" and pid.startswith("test/"):
        effect = -effect  # only test cue response shifts, not natural choices
    allocation = Random(f"{seed}/{pid}/allocation")
    outcomes = Random(f"{seed}/{pid}/future")
    transfer, trial = [], []
    for q in SCHEDULE:
        z = int(q.target is not None and allocation.random() < .5)
        if world == "success_only" and q.target is not None:
            old = events[q.target]
            repeat = _direct_repeat(_p(events, q, b, slow, (.5, 14.)), old)[z]
            p = repeat if old.action else 1-repeat
        else:
            p = _p(events, q, b, slow, (.5, 14.), effect if z else 0.)
        y = int(outcomes.random() < p)
        if q.target is None:
            transfer.append(y)
        else:
            trial.append((z, y))
    return Answers(pid, tuple(transfer), tuple(trial))


def _loss(y, p):
    p = min(.9999, max(.0001, p))
    return -log(p if y else 1-p)


def _check_histories(histories, cohort):
    ids = [h.pid for h in histories]
    if (not ids or len(set(ids)) != len(ids)
            or any(not pid.startswith(cohort + "/") for pid in ids)):
        raise ValueError("cohort or participant mismatch")
    for h in histories:
        if len(h.events) != 24 or any(
            e.day != EARLY[j // 6] or e.context != j % 6
            or e.action not in (0, 1) or e.success not in (0, 1)
            for j, e in enumerate(h.events)
        ):
            raise ValueError("expected the 24 ordered early events only")


def _check(histories, answers, cohort):
    _check_histories(histories, cohort)
    if [h.pid for h in histories] != [a.pid for a in answers]:
        raise ValueError("cohort or participant mismatch")
    for a in answers:
        if (len(a.transfer) != 8 or len(a.trial) != 16
                or any(y not in (0, 1) for y in a.transfer)
                or any(z not in (0, 1) or y not in (0, 1) for z, y in a.trial)):
            raise ValueError("incomplete or nonbinary observations")


def _baseline(events, rate):
    freq = (sum(e.action for e in events) + 6*rate) / 30
    recent = (sum(e.action for e in events[-6:]) + 6*freq) / 12
    return log(freq/(1-freq)), freq, recent


def _personal(events, b, halves, shared):
    # Plug-in intercept, then an early likelihood with a prior centred at shared.
    grid = (.02, .25, .5, .75, .98)
    scores = [
        -.5*((d-shared)/.4)**2 - sum(
            _loss(e.action, _p(events[:j], Item(e.day, e.context), b, d, halves))
            for j, e in enumerate(events))
        for d in grid
    ]
    weights = [exp(s-max(scores)) for s in scores]
    return sum(d*w for d, w in zip(grid, weights)) / sum(weights)


def fit(dev, answers):
    """Only developers contribute to the grid search, comparator and cue fit."""
    _check(dev, answers, "dev")
    rate = (1 + sum(e.action for h in dev for e in h.events))/(2 + 24*len(dev))
    bases = [_baseline(h.events, rate) for h in dev]

    def score(pair, d):
        return fmean(_loss(y, _p(h.events, q, b, d, pair))
                     for h, a, (b, _, _) in zip(dev, answers, bases)
                     for q, y in zip(TRANSFER, a.transfer))

    shared_loss, halves, shared = min((score(pair, d), pair, d) for pair, d in SHARED_GRID)
    # Same 12-candidate budget, early intercept, events, transfer items and loss.
    single_loss, single_half = min((score((h, h), 0.), h) for h in SINGLE_GRID)
    losses = tuple(fmean(_loss(y, (rate, freq, recent)[k])
                         for a, (_, freq, recent) in zip(answers, bases)
                         for y in a.transfer) for k in range(3)) + (shared_loss, single_loss)
    best = BASELINES[min(range(len(losses)), key=losses.__getitem__)]
    # Centring the dev randomized contrast at the control forecast reduces
    # variance. Its conditional expectation is unchanged under 1/2 assignment.
    errors = {rho: 0. for rho in RHO_GRID}
    contrasts = []
    by_success = ([], [])
    for h, a, (b, _, _) in zip(dev, answers, bases):
        d = _personal(h.events, b, halves, shared)
        for q, (z, y) in zip(TRIAL, a.trial):
            old = h.events[q.target]
            sign = 2*old.action-1
            # A fixed 1/2 centre avoids using personal parameters in the two groups.
            by_success[old.success].append((2*z-1)*(2*int(y == old.action)-1))
            p0 = _p(h.events, q, b, d, halves)
            contrast = 2*(2*z-1)*sign*(y-p0)
            contrasts.append(contrast)
            for rho in RHO_GRID:
                g = sign*(_p(h.events, q, b, d, halves, rho)-p0)
                errors[rho] += (contrast-g)**2
    constant = max(-1., min(1., fmean(contrasts)))
    groups = tuple((sum(xs)+6*constant)/(len(xs)+6) if xs else constant for xs in by_success)
    # Mean of (2S-1)(2Z-1)(2R-1) over all development trials, including imbalanced groups.
    amplitude = (sum(by_success[1])-sum(by_success[0]))/len(contrasts)
    return Model(rate, halves, shared, min(errors, key=errors.get),
                 constant, best, losses, single_half, groups, (-amplitude, amplitude))


def _counts(h):
    return sum(e.action for e in h.events), sum(e.success for e in h.events)


def match_pairs(histories):
    """Disjoint greedy matches using early action and success counts only."""
    counts = [_counts(h) for h in histories]
    candidates = []
    for i, (a, s) in enumerate(counts):
        for j in range(i):
            da, ds = abs(a-counts[j][0]), abs(s-counts[j][1])
            if da <= 1 and ds <= 2:
                candidates.append((da, ds, j, i))
    pairs, used = [], set()
    for _, _, i, j in sorted(candidates):
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update((i, j))
    return tuple(pairs)


def lock_predictions(test, model):
    """Immutable predictions, with neither test allocations nor outcomes as inputs."""
    _check_histories(test, "test")
    mates = {}
    for i, j in match_pairs(test):
        mates[i], mates[j] = j, i
    bases = [_baseline(h.events, model.rate) for h in test]
    ds = [_personal(h.events, b, model.halves, model.shared)
          for h, (b, _, _) in zip(test, bases)]
    result = []
    for i, (h, (b, freq, recent)) in enumerate(zip(test, bases)):
        def forecast(q, d, rho=0.):
            return _p(h.events, q, b, d, model.halves, rho)

        def cue_arms(d):
            return tuple((forecast(q, d), forecast(q, d, model.rho)) for q in TRIAL)

        def repeat_probs(arms):
            return tuple(ps if h.events[q.target].action else (1-ps[0], 1-ps[1])
                         for q, ps in zip(TRIAL, arms))

        transfer = tuple((model.rate, freq, recent, forecast(q, model.shared),
                          _p(h.events, q, b, 0., (model.single_half,)*2),
                          forecast(q, ds[i])) for q in TRANSFER)
        swap = tuple(forecast(q, ds[mates[i]]) for q in TRANSFER) if i in mates else None
        arms = cue_arms(ds[i])
        swapped_repeat = repeat_probs(cue_arms(ds[mates[i]])) if i in mates else None
        result.append(Locked(h, b, ds[i], mates.get(i), transfer, swap, arms,
                             repeat_probs(arms), swapped_repeat))
    return tuple(result)


def randomize(seed, locked, world="heterogeneous", effect=.55):
    """The log multiplier effect only applies to memory-weight interventions."""
    return tuple(_draw(seed, row.history, world, effect) for row in locked)


def _resamples(n, seed, draws):
    if draws == 0:
        return None
    rng = Random(f"{seed}/bootstrap/{n}")
    return [rng.choices(range(n), k=n) for _ in range(draws)]


def _ci(values, samples, counts=None):
    """Cluster percentile interval, or linearized normal interval for a fast run."""
    if counts is None:
        counts = [1]*len(values)
    n = sum(c > 0 for c in counts)
    estimate = sum(values)/sum(counts) if n else None
    if n < 2:
        return dict(estimate=estimate, ci95=None, clusters=n)
    if samples is None:
        # Linearize the ratio sum(values)/sum(counts) at the cluster level.
        m = len(values)
        ss = sum((v-estimate*c)**2 for v, c in zip(values, counts))
        width = 1.959963984540054 * sqrt(m/(m-1)*ss)/sum(counts)
        return dict(estimate=estimate, ci95=[estimate-width, estimate+width], clusters=n)
    boot = []
    for indices in samples:
        size = sum(counts[i] for i in indices)
        if size:
            boot.append(sum(values[i] for i in indices)/size)
    boot.sort()
    interval = [boot[round(p*(len(boot)-1))] for p in (.025, .975)] if boot else None
    return dict(estimate=estimate, ci95=interval, clusters=n)


def _trial_summary(locked, answers, model, samples, pairs=(), pair_samples=None):
    rows, assigned = [], []
    for l, a in zip(locked, answers):
        person = []
        for q, ps, (q0, q1), (z, y) in zip(TRIAL, l.arms, l.repeat, a.trial):
            old = l.history.events[q.target]
            r = int(y == old.action)
            ht = 2*(2*z-1)*r
            centered = (2*z-1)*(2*r-q1-q0)
            person.append((q1-q0, ht, old.success, centered))
            assigned.append((z, y, ps[z]))
        rows.append(person)

    def contrast(group, signed=False, adjusted=False):
        selected = [[(g, c if adjusted else ht) for g, ht, ok, c in row if group(g, ok)]
                    for row in rows]
        sizes = [len(row) for row in selected]

        def stat(fn):
            return _ci([sum(fn(g, ht)*((1 if g > 0 else -1) if signed else 1)
                            for g, ht in row) for row in selected], samples, sizes)

        return dict(n=sum(sizes), predicted=stat(lambda g, ht: g),
                    observed=stat(lambda g, ht: ht), error=stat(lambda g, ht: g-ht))

    def gain(g, ref, outcome):
        # Keep the recipient's pseudo-outcome fixed. Positive favours g.
        return (g-ref)*(2*outcome-g-ref)

    def mse_gain(refs, adjusted=False):
        return _ci([fmean(gain(g, refs[ok], c if adjusted else ht)
                          for g, ht, ok, c in row)
                    for row in rows], samples)

    def swap_cost(i):
        return fmean(gain(g, r1-r0, c) for (g, _, _, c), (r0, r1) in
                     zip(rows[i], locked[i].swapped_repeat))

    swapped = _ci([(swap_cost(i)+swap_cost(j))/2 for i, j in pairs], pair_samples)
    swapped["coverage"] = 2*len(pairs)/len(locked)
    constant, zero = (model.constant_g,)*2, (0., 0.)
    return dict(
        treated=sum(z for z, _, _ in assigned),
        assigned_nll=fmean(_loss(y, p) for _, y, p in assigned),
        assigned_brier=fmean((y-p)**2 for _, y, p in assigned),
        overall=contrast(lambda g, ok: True),
        signed=contrast(lambda g, ok: g != 0, signed=True),
        success=contrast(lambda g, ok: ok), failure=contrast(lambda g, ok: not ok),
        mse=fmean((ht-g)**2 for row in rows for g, ht, _, _ in row),
        gain_vs_constant=mse_gain(constant), gain_vs_zero=mse_gain(zero),
        centered=dict(
            overall=contrast(lambda g, ok: True, adjusted=True),
            signed=contrast(lambda g, ok: g != 0, signed=True, adjusted=True),
            gain_vs_constant=mse_gain(constant, adjusted=True),
            gain_vs_zero=mse_gain(zero, adjusted=True),
            gain_vs_success=mse_gain(model.g_by_success, adjusted=True),
            gain_vs_symmetric=mse_gain(model.g_symmetric, adjusted=True),
            gain_vs_swapped=swapped))


def evaluate(model, locked, answers, seed=417, draws=499):
    """Fixed-fit uncertainty. No resampling of developers, items or matching."""
    _check([l.history for l in locked], answers, "test")
    samples = _resamples(len(locked), seed, draws)
    losses, scores, penalties = {}, {}, {}
    for j, name in enumerate(NAMES):
        losses[name] = [fmean(_loss(y, ps[j]) for ps, y in zip(l.transfer, a.transfer))
                        for l, a in zip(locked, answers)]
        scores[name] = dict(nll=fmean(losses[name]), brier=fmean(
            (y-ps[j])**2 for l, a in zip(locked, answers) for ps, y in zip(l.transfer, a.transfer)))
    for name in NAMES:
        scores[name]["gain_vs_shared"] = _ci(
            [s-p for s, p in zip(losses["shared"], losses[name])], samples)
    gain = _ci([b-p for b, p in zip(losses[model.best], losses["personal"])], samples)
    for i, (l, a) in enumerate(zip(locked, answers)):
        if l.partner is not None:
            swapped = fmean(_loss(y, p) for y, p in zip(a.transfer, l.swapped))
            penalties[i] = swapped-losses["personal"][i]
    pairs = [(i, locked[i].partner) for i in penalties if i < locked[i].partner]
    paired = [(penalties[i]+penalties[j])/2 for i, j in pairs]
    pair_samples = _resamples(len(pairs), seed, draws)
    gaps = [tuple(abs(x-y)/24 for x, y in zip(_counts(locked[i].history),
                                              _counts(locked[j].history))) for i, j in pairs]
    return dict(
        no_cue=dict(models=scores, best=model.best, personal_gain=gain),
        matching=dict(pairs=len(pairs), coverage=2*len(pairs)/len(locked),
                      max_action_gap=max((g[0] for g in gaps), default=None),
                      max_success_gap=max((g[1] for g in gaps), default=None),
                      swap_cost=_ci(paired, pair_samples)),
        trial=_trial_summary(locked, answers, model, samples, pairs, pair_samples))


def _simulation_check(seed, locked, model, world, true_rho):
    """Post-score audit using latent probabilities. Never passed to the learner."""
    slow, shared, true, signed, squared = [], [], [], [], []
    clipped, success_squared, symmetric_squared = 0, [], []
    for l in locked:
        b, d = _traits(seed, l.history.pid, world)
        slow.append(abs(l.slow-d))
        shared.append(abs(model.shared-d))
        events = l.history.events
        for q, (p0, p1) in zip(TRIAL, l.arms):
            old = events[q.target]
            sign = 2*old.action-1
            g = sign*(p1-p0)
            neutral = _p(events, q, b, d, (.5, 14.))
            if world == "success_only":
                r0, r1 = _direct_repeat(neutral, old)
                clipped += int(r0 != (neutral if old.action else 1-neutral))
                tau = r1-r0
                success_squared.append((tau-model.g_by_success[old.success])**2)
            else:
                tau = sign*(_p(events, q, b, d, (.5, 14.), true_rho) - neutral)
            symmetric_squared.append((tau-model.g_symmetric[old.success])**2)
            true.append(tau)
            if g:
                signed.append(tau if g > 0 else -tau)
            squared.append((tau-g)**2)
    check = dict(slow_mae=fmean(slow), shared_slow_mae=fmean(shared),
                 true_effect=fmean(true), true_abs_effect=fmean(map(abs, true)),
                 true_signed_effect=fmean(signed) if signed else None,
                 effect_rmse=sqrt(fmean(squared)),
                 true_gain_vs_symmetric=fmean(symmetric_squared)-fmean(squared))
    if world == "success_only":
        check.update(neutral_clip_fraction=clipped/len(true),
                     true_gain_vs_zero=fmean(t*t for t in true)-fmean(squared),
                     true_gain_vs_success=fmean(success_squared)-fmean(squared))
    return check


def run(seed=417, n_dev=64, n_test=96, world="heterogeneous", effect=.55, draws=499):
    """effect is a generating log multiplier. The learner never receives it.

    success_only fixes the direct repeat shift at +/-0.12 in both cohorts
    and ignores the memory log multiplier. The learner still fits its own rho.
    """
    if draws < 0:
        raise ValueError("draws must be nonnegative")
    dev = simulate_history(seed, n_dev, "dev", world)
    model = fit(dev, tuple(_draw(seed, h, world, effect) for h in dev))
    test = simulate_history(seed, n_test, "test", world)
    locked = lock_predictions(test, model)
    answers = randomize(seed, locked, world, effect)
    result = evaluate(model, locked, answers, seed, draws)
    test_rho = -effect if world == "reversed" else effect
    intervention = {}
    if world == "success_only":
        test_rho = None
        intervention = dict(cue_mechanism="additive shift in repeat probability in both cohorts",
                            repeat_delta_by_success=(-DIRECT_STEP, DIRECT_STEP),
                            neutral_repeat_clip=DIRECT_CLIP,
                            clip_rule="clip neutral repeat probability before adding the shift")
    method = "cluster percentile bootstrap" if draws else "cluster normal approximation"
    return dict(
        synthetic=True,
        design=dict(seed=seed, n_dev=n_dev, n_test=n_test, world=world,
                    rho_dev=None if world == "success_only" else effect, rho_test=test_rho,
                    rho_grid=RHO_GRID, **intervention,
                    single_grid=SINGLE_GRID, shared_grid=SHARED_GRID,
                    early_days=EARLY, future_days=LATE, history=24, transfer=8, trial=16,
                    allocation="independent Bernoulli(0.5)", bootstrap_draws=draws,
                    cue_reference="development constant_g and g_by_success, group shrinkage 6",
                    symmetric_reference="equal and opposite effects, fitted on all development trials",
                    ci=method + ", fixed fit and items, fixed pairs for swaps, people otherwise"),
        fit={**model._asdict(), "dev_losses": dict(zip(BASELINES, model.dev_losses))},
        simulation_check=_simulation_check(seed, locked, model, world, test_rho),
        **result)


def run_suite(seed=417, n_dev=64, n_test=96, draws=499):
    return {case: run(seed, n_dev, n_test, world, effect, draws)
            for case, world, effect in (
                ("heterogeneous", "heterogeneous", .55),
                ("homogeneous", "homogeneous", .55),
                ("null", "heterogeneous", 0.),
                ("reversed", "reversed", .55),
                ("success_only", "success_only", 0.))}
