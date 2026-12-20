"""Five-fold transfer to new people, followed by a fresh 72-trial block.

Only block one is available to _freeze. Global slopes and grid choices come
from other people. A new participant can calibrate local offsets and reselect
a feature column, but cannot update any shared coefficients. No row-level
predictions or identifiers leave study().
"""

from typing import NamedTuple

import numpy as np

from . import bandit as b


SEED = 724039
FOLDS = 5
_REGIMES = ("intercept_only", "with_inertia")
_SCALES = ("single", "dual", "q")
_WEIGHTS = {"hard": 1., "primary": .25, "sensitivity": .5}
_SHARED = ("strong",) + _SCALES
_MODELS = ("zero_history_strong",) + _SHARED + tuple("personal_" + k for k in _SCALES)
_PAIRS = (
    ("zero_history_strong", "strong"),
    ("single", "dual"), ("single", "q"), ("q", "dual"),
    ("personal_single", "personal_dual"), ("personal_single", "personal_q"),
    ("personal_q", "personal_dual"),
) + tuple((k, "personal_" + k) for k in _SCALES) + tuple(
    ("strong", k) for k in _MODELS if k not in ("zero_history_strong", "strong")
)


class _Locked(NamedTuple):
    fits: dict[str, b._Fit]
    personal: dict[str, np.ndarray]
    gradient: float
    ties: dict


def _folds(n, seed):
    """Balanced, outcome-independent assignment in the supplied person order."""
    if n < FOLDS:
        raise ValueError("five folds require at least five people")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be a nonnegative 64-bit integer")
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    ids = np.empty(n, dtype=int)
    for fold, people in enumerate(np.array_split(order, FOLDS)):
        ids[people] = fold
    return ids


def _local(offset, y, previous=None):
    """Unit-ridge logistic fit conditional on fixed global logits.

    A second coefficient, if present, is an offset from the global previous-
    action slope. Limit each Newton step to one logit unit for saturated rows.
    """
    x = np.ones((len(y), 1 + int(previous is not None)))
    if previous is not None:
        x[:, 1] = previous
    theta = np.zeros(x.shape[1])
    for _ in range(200):
        p = b._prob(offset + x @ theta)
        grad = x.T @ (y - p) - theta
        norm = float(np.max(np.abs(grad)))
        if norm <= 1e-9:
            return theta, norm
        hess = x.T @ ((p * (1-p))[:, None] * x) + np.eye(len(theta))
        step = np.linalg.solve(hess, grad)
        theta += step / max(1., float(np.max(np.abs(x @ step))))
    raise RuntimeError("personal calibration failed to converge")


def _calibrate(global_fits, x, y, inertia):
    """One person's block one. Never import a training participant's intercept."""
    zero = np.zeros(1)
    zero.flags.writeable = False
    fits = {"zero_history_strong": global_fits["strong"]._replace(intercepts=zero)}
    personal, worst, ties = {}, 0., {}
    for name in _SHARED:
        fit = global_fits[name]
        offset = x[:, fit.cols] @ fit.slopes
        local, norm = _local(offset, y, x[:, 0] if inertia else None)
        worst = max(worst, norm)
        slopes = fit.slopes.copy()
        if inertia:
            slopes[0] += local[1]
        intercept = local[:1].copy()
        intercept.flags.writeable = slopes.flags.writeable = False
        fits[name] = fit._replace(intercepts=intercept, slopes=slopes)
        if name in _SCALES:
            # Same intercept and slope(s) for all scales, including the shared one.
            flags = {}
            personal[name] = b._reselect(fits[name], b._PERSONAL[name], x[None], y[None],
                                         audit=flags)
            ties[name] = {k: bool(v[0]) for k, v in flags.items()}
    return _Locked(fits, personal, worst, ties)


def _freeze(actions, rewards, ids):
    """Fit each training fold once, then calibrate its held-out people separately."""
    locks = {key: [None] * len(actions) for key in _REGIMES}
    folds = []
    for fold in range(FOLDS):
        train = ids != fold
        test = np.flatnonzero(~train)
        fits, _, norm = b._fit(actions[train], rewards[train])
        folds.append(dict(fold=fold+1, train_people=int(train.sum()), test_people=len(test),
                          scales={k: fits[k].scale for k in _SCALES}, max_abs_gradient=norm))
        rows = np.stack(list(b._features(actions[test], rewards[test])), axis=1)
        for i, x in zip(test, rows):
            y = (actions[i] == 2).astype(float)
            for key in _REGIMES:
                locks[key][i] = _calibrate(fits, x, y, key == "with_inertia")
    return locks, folds


def _score(actions, rewards, locks):
    """Use the existing prequential scorer with each person's frozen slopes."""
    scores = {k: np.empty((len(actions), len(b._METRICS))) for k in _MODELS}
    for i, lock in enumerate(locks):
        row, _ = b._score(actions[i:i+1], rewards[i:i+1], lock.fits, lock.personal)
        for name, values in row.items():
            scores[name][i] = values[0]
    return scores


def _paired(diff, ids):
    out = b._paired(diff)
    for metric, values in zip(b._METRICS, diff.T):
        means = [float(values[ids == k].mean()) for k in range(FOLDS)]
        out[metric].update(ties=int((values == 0).sum()), fold_means=means,
                           positive_folds=sum(v > 0 for v in means))
    return out


def _report(scores, locks, ids):
    counts, same, sensitivity = {}, {}, {}
    for name in _SCALES:
        chosen = np.array([lock.personal[name][0] for lock in locks])
        counts[name] = (chosen[:, None] == b._PERSONAL[name]).sum(axis=0).tolist()
        shared = np.array([lock.fits[name].cols[-1] for lock in locks])
        mask = shared == chosen
        if not np.array_equal(scores[name][mask], scores["personal_" + name][mask]):
            raise ArithmeticError("same feature column produced unequal losses")
        same[name] = int(mask.sum())
        fallback = np.array([lock.ties[name]["fallback"] for lock in locks])
        gain = scores[name] - scores["personal_" + name]
        # If training did not distinguish the two, use the frozen shared prediction.
        sensitivity[name] = dict(
            tied_people=sum(lock.ties[name]["multiple"] for lock in locks),
            changed_people=int(fallback.sum()),
            gain=_paired(np.where(fallback[:, None], 0., gain), ids),
        )
    return dict(
        prefer_shared_on_tie=sensitivity,
        models={k: dict(zip(b._METRICS, map(float, v.mean(axis=0)))) for k, v in scores.items()},
        paired={f"{left}_minus_{right}": _paired(scores[left]-scores[right], ids)
                for left, right in _PAIRS},
        diagnostics=dict(max_abs_local_gradient=max(l.gradient for l in locks),
                         personal_counts=counts, same_as_shared=same))


def _prediction_pair(actions, rewards, locks, name):
    """Freeze the same local offset and slopes for both scale columns."""
    fits = [lock.fits[name] for lock in locks]
    intercepts = np.array([f.intercepts[0] for f in fits])
    slopes = np.stack([f.slopes for f in fits])
    cols = np.array([[f.cols[-1] for f in fits], [lock.personal[name][0] for lock in locks]])
    people = np.arange(len(locks))
    logits = np.empty((2, *actions.shape))
    for t, x in enumerate(b._features(actions, rewards)):
        base = intercepts + (x[:, :2] * slopes[:, :2]).sum(axis=1)
        logits[:, :, t] = base + x[people, cols] * slopes[:, 2]
    return logits


def _mix_loss(shared, hard, w):
    """Negative log of the arithmetic probability mixture and excess over shared.

    Factor out the larger observed-outcome probability. Its multiplier is
    1 + weight_on_smaller * expm1(-abs(diff)), even if both probabilities
    underflow. Excess over shared is at most -log(1-w) when 0 < w < 1.
    """
    diff = hard - shared
    if w == 1:
        return hard, diff
    weight_on_smaller = np.where(diff >= 0, w, 1 - w)
    correction = -np.log1p(weight_on_smaller * np.expm1(-np.abs(diff)))
    return np.minimum(shared, hard) + correction, np.minimum(diff, 0.) + correction


def _risk(loss, extra, identical):
    """Rates include all people. Keep near ties distinct from identical forecasts."""
    avg = loss.mean(axis=1)
    change = extra.mean(axis=1)
    tol = 32 * np.finfo(float).eps * np.maximum(1., np.maximum(avg, avg - change))
    return dict(mean=float(avg.mean()), gain=float((-change).mean()),
                improved_rate=float((change < -tol).mean()),
                harmed_rate=float((change > tol).mean()),
                other_ties=int(((np.abs(change) <= tol) & ~identical).sum()),
                mean_positive_excess=float(np.maximum(change, 0.).mean()))


def _mixture(y, shared, hard):
    """Mix probabilities on each trial, never the logits or average scores."""
    identical = np.all(shared == hard, axis=1)
    sign = 1. - 2. * y
    a, h = np.logaddexp(0., sign * shared), np.logaddexp(0., sign * hard)
    # For a binary outcome, the squared probability of the opposite outcome is Brier.
    qa, qh = -np.expm1(-a), -np.expm1(-h)
    out = dict(identical_predictions=int(identical.sum()),
               shared=dict(log_loss=float(a.mean(axis=1).mean()),
                           brier=float((qa ** 2).mean(axis=1).mean())))
    for label, w in _WEIGHTS.items():
        loss, extra = _mix_loss(a, h, w)
        bound = float(-np.log1p(-w)) if w < 1 else None
        largest = float(extra.max(initial=0.))
        if bound is not None and largest > bound + 1e-14:
            raise ArithmeticError("mixture exceeded its per-trial log-loss bound")
        q = qh if w == 1 else qa + w * (qh - qa)
        out[label] = dict(
            weight=w, log_bound=bound,
            log_loss=dict(**_risk(loss, extra, identical), max_trial_excess=largest),
            brier=_risk(q ** 2, w * (qh - qa) * (q + qa), identical),
        )
    return out


def _probability_mixture(actions, rewards, locks):
    design = dict(
        people=len(actions), weights=dict(_WEIGHTS),
        rule="Fixed weight on the personal probability. No block-two tuning.",
        gain="Shared loss minus alternative. Positive excess averages the positive part "
             "of each person's mean alternative loss minus shared, including zeros.",
        ties="Identical logits on every trial count separately. Other ties are within "
             "32 float64 eps times the largest of 1 and the two mean losses.",
        bound="Maximum additional natural log loss per trial is -log(1-weight) for weight < 1.",
    )
    return dict(design=design, **{
        key: {name: _mixture(actions == 2, *_prediction_pair(actions, rewards, rows, name))
              for name in _SCALES}
        for key, rows in locks.items()
    })


# Positive inverse temperatures preserve the ordering of forecasts.
_TEMPS = np.array(sorted(range(25, 201), key=lambda i: (abs(i-100), i)), float)/100
_TEMPS.flags.writeable = False


def _temperature_costs(logits, y):
    """Per-person totals by inverse temperature, split at trial 24."""
    z = (1.-2.*y)*logits
    loss = np.logaddexp(0., z[:, :, None]*_TEMPS)
    brier = np.expm1(-loss)**2
    return tuple(np.stack([m[:, a:b].sum(axis=1) for m in (loss, brier)], axis=-1)
                 for a, b in ((0, 24), (24, 72)))


def _peer_scales(costs, weights):
    """Separate each participant from every resampled copy of their own outcomes."""
    diff = costs-costs[:, :1]
    out = np.empty(weights.shape, dtype=int)
    for start in range(0, len(weights), 64):
        sl = slice(start, start+64)
        part = weights[sl, :, None]*diff
        remaining = np.zeros_like(part)
        remaining[:, 1:] = np.cumsum(part[:, :-1], axis=1)
        remaining[:, :-1] += np.cumsum(part[:, :0:-1], axis=1)[:, ::-1]
        out[sl] = remaining.argmin(axis=2)
    # If everybody else has zero multiplicity, keep the raw forecast.
    out[weights.sum(axis=1, keepdims=True) == weights] = 0
    return out


def _pav_bound(logits, y):
    """Test-label oracle. Pool exact ties first. No smoothing and no forecasts."""
    _, inv, total = np.unique(logits.ravel(), return_inverse=True, return_counts=True)
    ones = np.bincount(inv.ravel(), y.ravel()).astype(int)
    pool = []
    for a, b in zip(ones.tolist(), total.tolist()):
        while pool and pool[-1][0]*b >= pool[-1][1]*a:
            u, v = pool.pop()
            a, b = a+u, b+v
        pool.append((a, b))
    # Endpoints are permitted only because this is an optimistic lower bound on loss.
    ll = sum(k*np.log(n/k) for a, n in pool for k in (a, n-a) if k)
    br = sum(a*(n-a)/n for a, n in pool)
    return dict(levels=len(pool), log_loss=float(ll/y.size), brier=float(br/y.size))


def _within_rank(y, logits, stratified, weights):
    """AUC per person. Compare every pair once. Missing pairs do not count as ties."""
    score = []
    eligible = []
    pairs = 0
    for i, outcomes in enumerate(y):
        hit = np.flatnonzero(outcomes)
        miss = np.flatnonzero(~outcomes)
        left, right = np.repeat(hit, len(miss)), np.tile(miss, len(hit))
        if stratified:
            previous = np.r_[-1, outcomes.astype(int)[:-1]]
            keep = previous[left] == previous[right]
            left, right = left[keep], right[keep]
        if len(left):
            pairs += len(left)
            eligible.append(i)
            d = logits[:, i, left]-logits[:, i, right]
            score.append(((d > 0)+.5*(d == 0)).mean(axis=1))
    if not eligible:
        return dict(people=0, pairs=0)
    value = np.asarray(score)
    gap = value[:, 1]-value[:, 0]
    out = dict(people=len(eligible), pairs=pairs, single=float(value[:, 0].mean()),
               q=float(value[:, 1].mean()), q_minus_single=float(gap.mean()),
               q_higher=int((gap > 0).sum()), tied=int((gap == 0).sum()))
    if len(weights) > 1:
        w = weights[1:, eligible]
        w = w[w.sum(axis=1) > 0]
        if len(w):
            out.update(interval=np.quantile((w@gap)/w.sum(axis=1), [.025, .975]).tolist(),
                       draws=len(w))
    return out


def _calibration(y, logits, ids, draws=1999, seed=824039):
    """Keep first-block fits fixed. Resample whole people within their held-out folds."""
    n = len(y)
    groups = [np.flatnonzero(ids == i) for i in np.unique(ids)]
    weights = np.ones((draws+1, n))
    weights[1:] = _counts(ids, draws, seed)
    names = ("single", "q")
    models = {}
    curves = {}
    people = {}
    bounds_by_model = {}
    grid = _TEMPS
    for name, raw in zip(names, logits):
        early, late = _temperature_costs(raw, y)
        all_rows = early+late
        totals, by_person, scales = {}, {}, {}

        def save(key, take, table, length):
            # Take is either a fixed choice per person or one choice per resample.
            idx = np.arange(n)
            picked = table[idx, take]/length
            if picked.ndim == 2:
                totals[key] = (weights@picked)/n
                by_person[key] = picked
            else:
                totals[key] = np.einsum("di,dij->dj", weights, picked)/n
                by_person[key] = picked[0]
                take = take[0]
            if key not in ("raw", "raw_late"):
                scales[key] = np.quantile(grid[take], [0., .5, 1.]).tolist()

        save("raw", 0, all_rows, 72)
        save("raw_late", 0, late, 48)
        for key, train, test, length in (("peers", all_rows, all_rows, 72),
                                         ("peers_early", early, late, 48)):
            take = np.empty(weights.shape, dtype=int)
            for group in groups:
                take[:, group] = _peer_scales(train[group, :, 0], weights[:, group])
            save(key, take, test, length)
        personal = (early[:, :, 0]+2*(grid-1)**2).argmin(axis=1)
        save("self_early", personal, late, 48)
        curves[name] = totals
        people[name] = by_person
        models[name] = dict(inverse_temperature_min_median_max=scales, **{
            k: dict(log_loss=float(x[0, 0]), brier=float(x[0, 1])) for k, x in totals.items()})
        bounds = [_pav_bound(raw[g], y[g]) for g in groups]
        bounds_by_model[name] = dict(pooled=_pav_bound(raw, y), per_fold={
            metric: float(sum(len(g)*b[metric] for g, b in zip(groups, bounds))/n)
            for metric in b._METRICS})
    comparisons = {}
    for key in curves["single"]:
        z = curves["single"][key]-curves["q"][key]
        d = people["single"][key]-people["q"][key]
        record = dict(log_loss=float(z[0, 0]), brier=float(z[0, 1]),
                      q_better=int((d[:, 0] > 1e-12).sum()), ties=int((abs(d[:, 0]) <= 1e-12).sum()),
                      median=float(np.median(d[:, 0])))
        if draws:
            record["interval"] = np.quantile(z[1:, 0], [.025, .975]).tolist()
        comparisons[key] = record
    return dict(people=n, refits=draws, seed=seed, models=models, single_minus_q=comparisons,
                auc=_within_rank(y, logits, False, weights),
                auc_same_previous=_within_rank(y, logits, True, weights),
                test_label_lower_bounds=bounds_by_model,
                design=dict(fixed="block-one fits and fold assignments",
                            refit="within-fold resampling of people, reselect peer scales",
                            scale="multiply logit by 0.25 to 2.00 by .01, nearest 1 first",
                            peers="other held-out people, full block, exclude all own copies",
                            early="fit scales on trials 1-24, score 25-72",
                            self="own early trials, penalty 2*(scale-1)^2",
                            bounds="optimistic scores using test labels, never prospective"))


def _track(loss, flip):
    """Two running predictors. Mix before scoring, update only after the outcome."""
    if not 0 <= flip <= .5:
        raise ValueError("switch probability must lie between 0 and 1/2")
    n, t = loss.shape[1:]
    scores = np.empty((n, t))
    second = np.empty((n, t))
    prior = np.full((2, n), -np.log(2.))
    for j in range(t):
        second[:, j] = np.exp(prior[1])
        joint = prior-loss[:, :, j]
        if flip == .5:
            scores[:, j] = -np.logaddexp(*joint)
            continue
        # Normalize in relative coordinates so unlikely answers cannot erase the odds.
        difference = joint[0]-joint[1]
        scores[:, j] = -np.logaddexp(*joint)
        posterior = -np.logaddexp(0., np.stack((-difference, difference)))
        if flip:
            prior = np.logaddexp(np.log1p(-flip)+posterior, np.log(flip)+posterior[::-1])
        else:
            prior = posterior
    return scores, second


def _hindsight(loss):
    """Test labels select one convex weight per person. No prospective use."""
    relative = np.exp(loss.min(axis=0)-loss)
    first, second = relative
    lo, hi = np.zeros(len(first)), np.ones(len(first))
    for _ in range(48):
        w = (lo+hi)*.5
        grad = ((second-first)/(first*(1-w[:, None])+second*w[:, None])).sum(axis=1)
        lo = np.where(grad > 0, w, lo)
        hi = np.where(grad < 0, w, hi)
        flat = grad == 0
        lo[flat] = hi[flat] = w[flat]
    w = (lo+hi)*.5
    w[lo == 0] = 0.
    w[hi == 1] = 1.
    w[np.all(first == second, axis=1)] = .5
    with np.errstate(divide="ignore"):
        curve = -np.logaddexp(np.log1p(-w[:, None])-loss[0], np.log(w[:, None])-loss[1])
    return curve, w


def _ordering(loss, primary, flip, draws, seed):
    """Move pairs of already scored predictions, never raw choices or features."""
    reverse = _track(loss[:, :, ::-1], flip)[0]
    rng = np.random.default_rng(seed)
    n, t = primary.shape
    shuffled = []
    for start in range(0, draws, 20):
        chunk = min(20, draws-start)
        order = rng.permuted(np.broadcast_to(np.arange(t), (chunk, n, t)), axis=-1)
        paired = np.take_along_axis(loss[:, None], order[None], axis=3)
        values = _track(paired.reshape(2, -1, t), flip)[0].reshape(chunk, n, t)
        shuffled.extend((values.mean(axis=(1, 2))-primary.mean()).tolist())
    return dict(
        draws=draws, seed=seed,
        max_total_reversal_error=float(np.max(abs(reverse.sum(axis=1)-primary.sum(axis=1)))),
        shuffled_minus_actual=float(np.mean(shuffled)),
        central_range=np.quantile(shuffled, [.025, .975]).tolist(),
    )


def _online_scores(loss):
    single, q = loss
    models = dict(single=single, q=q)
    movement = {}
    for key, flip in (("equal", .5), ("posterior", 0.), ("rare", 1/72),
                      ("switch", 1/24), ("frequent", 1/8)):
        curve, w = _track(loss, flip)
        models[key] = curve
        movement[key] = dict(flip=flip, mean_q_weight=float(w.mean()),
                             mean_absolute_step=float(np.abs(np.diff(w, axis=1)).mean()))
    primary = models["switch"]
    models["anchored"] = _track(np.stack((primary, q)), 0.)[0]
    models["anchored_static"] = _track(np.stack((models["posterior"], q)), 0.)[0]
    models["fixed_75"] = -np.logaddexp(np.log(.25)-single, np.log(.75)-q)
    return models, movement


def _counts(ids, draws, seed):
    """Keep all copies in their original folds, preserving both blocks."""
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, len(ids)), dtype=int)
    for fold in np.unique(ids):
        group = np.flatnonzero(ids == fold)
        m = len(group)
        weights[:, group] = rng.multinomial(m, np.full(m, 1./m), size=draws)
    return weights


def _online(y, logits, ids, draws=1999, seed=924039, shuffles=499):
    """Sequential mixtures of the two personal forecasts retained in calibration."""
    n = len(y)
    weights = _counts(ids, draws, seed).astype(float)
    loss = np.logaddexp(0., (1.-2.*y)*logits)
    models, movement = _online_scores(loss)
    q, primary = models["q"], models["switch"]
    oracle, opt = _hindsight(loss)
    better = primary.sum(axis=1) < oracle.sum(axis=1)-1e-10

    def contrast(left, right):
        change = (left-right).mean(axis=1)
        return dict(mean=float(change.mean()), median=float(np.median(change)),
                    positive=int((change > 1e-12).sum()), tied=int((abs(change) <= 1e-12).sum()),
                    bottom_decile=float(np.sort(change)[:(n+9)//10].mean()),
                    interval=np.quantile((weights@change)/n, [.025, .975]).tolist())

    summary = {}
    for key, x in models.items():
        extra = (x-q).cumsum(axis=1)
        summary[key] = dict(
            log_loss=float(x.mean()), brier=float((np.expm1(-x)**2).mean()),
            vs_q=contrast(q, x), early=float((q-x)[:, :24].mean()),
            late=float((q-x)[:, 24:].mean()), max_prefix_extra=float(extra.max(initial=0.)),
            **movement.get(key, {}))
    return dict(
        people=n, seed=seed, draws=draws, models=summary,
        switch_gains={k: contrast(models[k], primary) for k in ("posterior", "equal")},
        anchored_gains={k: contrast(models[k], models["anchored"])
                        for k in ("anchored_static", "fixed_75", "switch")},
        test_label_oracle=dict(loss=float(oracle.mean()), only_q=int((opt == 1).sum()),
                               only_single=int((opt == 0).sum()),
                               switch_better=int(better.sum())),
        order=_ordering(loss, primary, 1/24, shuffles, seed+100000),
        design="Fixed block-one fits. Positive gains favor the evaluated model. "
               "Equal initial weights. Flip after observing the current action, never restart "
               "the underlying histories. Anchored mixes the entire switch and Q sequences. "
               "Intervals resample people within folds. Shuffled scores are diagnostics only.",
    )


def _refit_logits(train, future, outcomes, ids):
    """Refit only the two candidates needed for the online comparisons."""
    from .clocks import _grid_fits, _adapt_columns

    logits = np.empty((2, *outcomes.shape))
    selected = np.empty((2, FOLDS), dtype=int)
    for fold in range(FOLDS):
        use = ids != fold
        for row, name in enumerate(("single", "q")):
            cols = b._PERSONAL[name]
            signal = np.take(train, cols, axis=2)
            k, fitted = _grid_fits(train[use, :, :2], signal[use], outcomes[use])
            selected[row, fold] = k
            for i in np.flatnonzero(~use):
                level, slope, j = _adapt_columns(train[i, :, :2], signal[i], outcomes[i],
                                                  k, fitted[k])
                logits[row, i] = (level + future[i, :, :2] @ slope[:2]
                                  + future[i, :, cols[j]]*slope[-1])
    return logits, selected


def _online_gaps(y, logits):
    scores, _ = _online_scores(np.logaddexp(0., (1.-2.*y)*logits))
    pairs = (("q", "switch"), ("q", "posterior"), ("q", "anchored"),
             ("q", "anchored_static"), ("posterior", "switch"),
             ("anchored_static", "anchored"), ("fixed_75", "anchored"))
    return {left+"_minus_"+right: (scores[left]-scores[right]).mean(axis=1)
            for left, right in pairs}


def _refit_sample(actions, rewards, ids, weights):
    """Fit each resample without moving any copies between folds."""
    draws = len(weights)
    train, future = (np.stack(list(b._features(actions[:, j], rewards[:, j])), axis=1)
                     for j in (0, 1))
    outcomes = (actions[:, 0] == 2).astype(float)
    y = actions[:, 1] == 2
    initial, _ = _refit_logits(train, future, outcomes, ids)
    original = _online_gaps(y, initial)
    estimates = {k: np.empty(draws) for k in original}
    hist = {k: np.zeros(len(b._PERSONAL[k]), dtype=int) for k in ("single", "q")}
    for i, counts in enumerate(weights):
        take = np.repeat(np.arange(len(ids)), counts)
        logits, selected = _refit_logits(train[take], future[take], outcomes[take], ids[take])
        for key, diff in _online_gaps(y[take], logits).items():
            estimates[key][i] = diff.mean()
        for key, grid in zip(hist, selected):
            hist[key] += np.bincount(grid, minlength=len(hist[key]))
    return original, estimates, hist


def _refit_summary(weights, original, estimates, hist, seed):
    report = {}
    for key, values in estimates.items():
        fixed = (weights @ original[key])/weights.shape[1]
        report[key] = dict(mean=float(original[key].mean()),
                           fixed=np.quantile(fixed, [.025, .975]).tolist(),
                           refit=np.quantile(values, [.025, .975]).tolist(),
                           opposite=int((values*fixed < 0).sum()))
    return dict(draws=len(weights), seed=seed, comparisons=report,
                fold_counts={key: totals.tolist() for key, totals in hist.items()},
                design="Each copy keeps its two blocks and original fold. One new "
                       "intercept and penalty per training copy. Five grid picks per draw.")


def _online_refit(actions, rewards, draws, seed=924039):
    """Same participants as the conditional bootstrap, now learning all slopes anew."""
    ids = _folds(len(actions), SEED)
    weights = _counts(ids, draws, seed)
    sample = _refit_sample(actions, rewards, ids, weights)
    return _refit_summary(weights, *sample, seed)


def study(actions, rewards, *, seed=SEED, readout=False):
    """Aligned arrays (people, 2, 72), actions 1/2, observed rewards 1..99.

    The input order fixes the subject permutation for each seed. Keep that order
    across analyses. Fold means are stability diagnostics, not five replicates.
    """
    a, r = np.asarray(actions), np.asarray(rewards)
    if a.ndim != 3 or a.shape[1:] != (2, 72) or r.shape != a.shape:
        raise ValueError("expected matching (people, 2, 72) arrays")
    if (a.dtype.kind not in "iuf" or r.dtype.kind not in "iuf"
            or not np.all((a == 1) | (a == 2)) or not np.all((r >= 1) & (r <= 99))):
        raise ValueError("actions must be 1 or 2 and chosen rewards in [1, 99]")
    r = r.astype(float, copy=False)
    ids = _folds(len(a), seed)
    locks, folds = _freeze(a[:, 0], r[:, 0], ids)
    plain, adjusted = (_score(a[:, 1], r[:, 1], locks[k]) for k in _REGIMES)
    reductions = {k: plain[k]-adjusted[k] for k in _MODELS}
    result = dict(
        design=dict(people=len(a), folds=FOLDS, seed=seed, trials_per_block=72,
                    assignment="PCG64 permutation of aligned rows, five near-equal parts",
                    h_grid=list(b.GRID), alpha_grid=list(b.ALPHAS), ridge=1.,
                    training="other four folds, block 1 only, choose scales and global slopes",
                    intercept_only="new person's block 1, ridge intercept at global scale",
                    with_inertia="joint ridge intercept and deviation from previous-action slope",
                    zero_history_strong="global strong slopes, zero intercept, no personal block 1",
                    personal="reselect column in block 1 with calibrated coefficients fixed",
                    ties="Primary: first minimizer. Sensitivity: prefer shared when "
                         "within 1e-12 total training nats of the minimum.",
                    scoring="reset history, then predict before observing each block 2 outcome",
                    paired="left loss minus right loss, equal people, positive favors right",
                    intervals="descriptive person-level normal intervals conditional on fits, "
                              "ignoring dependence from overlapping training folds",
                    gain_reduction="plain personal gain minus inertia-adjusted personal gain"),
        folds=folds,
        intercept_only=_report(plain, locks["intercept_only"], ids),
        with_inertia=_report(adjusted, locks["with_inertia"], ids),
        probability_mixture=_probability_mixture(a[:, 1], r[:, 1], locks),
        inertia_adjustment=dict(
            loss_reduction={k: _paired(reductions[k], ids) for k in _MODELS
                            if k != "zero_history_strong"},
            personal_gain_reduction={
                k: _paired(reductions[k]-reductions["personal_" + k], ids) for k in _SCALES}))
    logits = np.stack([_prediction_pair(a[:, 1], r[:, 1], locks["with_inertia"], name)[1]
                       for name in ("single", "q")])
    y = a[:, 1] == 2
    result["online_gains"] = {k: float(v.mean()) for k, v in _online_gaps(y, logits).items()}
    if readout:
        result["calibration"] = _calibration(y, logits, ids)
        result["online"] = _online(y, logits, ids)
    return result
