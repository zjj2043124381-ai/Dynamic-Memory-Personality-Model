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


def study(actions, rewards, *, seed=SEED):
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
    return dict(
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
