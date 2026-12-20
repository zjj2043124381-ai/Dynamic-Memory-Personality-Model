"""Does allowing individual response strengths close a prediction gap?

Wyart v1 partial feedback. Outer folds hold out people. Inner folds hold out
both people and later trials. Histories are reset only between full blocks.
"""

import argparse
from itertools import combinations
import json

import numpy as np

from . import bandit as b
from . import transfer as tr

SPREAD = (0., .25, .5, 1., 2.)
MODELS = ("single", "q")
COLS = np.array([b._PERSONAL[k] for k in MODELS])
CUTOFF = 48


def _features(a, r):
    # Use identical previous action and previous signed reward for both models.
    return np.stack(list(b._features(a, r)), axis=1)


def _fit(train, y):
    """Person intercepts are nuisance parameters. Only slopes and scales transfer."""
    scales = np.ones(train.shape[-1])
    scales[2:] = np.sqrt(np.mean(train[:, :, 2:] ** 2, axis=(0, 1)))
    scales[scales < 1e-12] = 1.
    slopes = np.empty((*COLS.shape, 3))
    objective = np.empty(COLS.shape)
    for i, indices in enumerate(COLS):
        for j, k in enumerate(indices):
            cols = [0, 1, k]
            x = train[:, :, cols] / scales[cols]
            objective[i, j], _, slopes[i, j], _ = b._solve(x, y)
    return scales[COLS], slopes, np.argmin(objective, axis=1)


def _personal(offset, outcomes, previous, signal):
    """Ridge deviations in intercept, previous action and scaled signal slope.

    Shape convention: person, model, time-scale candidate, spread, trial.
    The three columns of the local design are 1, previous, signal.
    The signal includes the spread, allowing exactly zero deviation at zero.
    """
    ones = np.ones_like(signal)
    x = np.stack((ones, np.broadcast_to(previous, signal.shape), signal), axis=-1)
    theta = np.zeros((*signal.shape[:-1], 3))
    for _ in range(80):
        z = offset + (x @ theta[..., None])[..., 0]
        prob = b._prob(z)
        grad = (np.swapaxes(x, -1, -2) @ (outcomes - prob)[..., None])[..., 0] - theta
        if np.max(np.abs(grad)) < 1e-9:
            err = np.logaddexp(0., (1 - 2.*outcomes) * z).sum(axis=-1)
            return theta, err + .5 * (theta**2).sum(axis=-1)
        weight = prob * (1. - prob)
        hess = np.swapaxes(x, -1, -2) @ (x * weight[..., None]) + np.eye(3)
        step = np.linalg.solve(hess, grad[..., None])[..., 0]
        # Limit the largest change of log odds for each separate fit.
        max_step = np.max(np.abs(x @ step[..., None]), axis=(-2, -1))
        theta += step / np.maximum(1., max_step[..., None] / 2.)
    raise RuntimeError("personal response fit failed to converge")


def _predict(fit, past, y, future):
    """No test responses are accepted. Trial t uses history strictly before t."""
    scale, slopes, shared = fit
    spreads = np.asarray(SPREAD)[None, None, None, :, None]

    def design(x):
        signal = np.take(x, COLS, axis=2).transpose(0, 2, 3, 1) / scale[..., None]
        common = np.einsum("ntd,mkd->nmkt", x[:, :, :2], slopes[..., :2])
        offset = common + slopes[..., 2, None] * signal
        return offset[..., None, :], x[:, None, None, None, :, 0], signal[..., None, :] * spreads

    old, previous, signal = design(past)
    theta, costs = _personal(old, y[:, None, None, None, :], previous, signal)
    new, prev, sig = design(future)
    logits = (new + theta[..., 0, None] + theta[..., 1, None] * prev
              + theta[..., 2, None] * sig)
    k = costs.argmin(axis=2)
    chosen = np.take_along_axis(logits, k[:, :, None, :, None], axis=2)[:, :, 0]
    fixed = logits[:, np.arange(len(MODELS)), shared]
    return chosen, fixed, k


def _loss(y, logits):
    return np.logaddexp(0., (1 - 2.*y) * logits)


def _fit_people(past, y, future, folds):
    """Reuse each inner fit in the two outer folds where it is eligible."""
    n = len(past)
    losses = np.zeros((tr.FOLDS, len(MODELS), len(SPREAD)))
    fixed_losses = np.zeros_like(losses)
    paths = np.empty((n, len(MODELS), len(SPREAD), future.shape[1]))
    fixed = np.empty_like(paths)
    indices = np.empty(paths.shape[:-1], dtype=int)
    for i, j in combinations(range(tr.FOLDS), 2):
        train = (folds != i) & (folds != j)
        fit = _fit(past[train, :CUTOFF], y[train, :CUTOFF])
        for outer, validation in ((i, j), (j, i)):
            v = folds == validation
            z, baseline, _ = _predict(fit, past[v, :CUTOFF], y[v, :CUTOFF],
                                      past[v, CUTOFF:])
            outcome = y[v, None, None, CUTOFF:]
            losses[outer] += _loss(outcome, z).sum(axis=(0, 3))
            fixed_losses[outer] += _loss(outcome, baseline).sum(axis=(0, 3))
    for outer in range(tr.FOLDS):
        train = folds != outer
        fit = _fit(past[train], y[train])
        paths[~train], fixed[~train], indices[~train] = _predict(
            fit, past[~train], y[~train], future[~train])
    return paths, fixed, losses.argmin(axis=2), fixed_losses.argmin(axis=2), indices


def _choose(paths, selected, folds):
    return paths[np.arange(len(paths))[:, None], np.arange(2), selected[folds]]


def _summarize(y, z):
    loss = _loss(y[:, None, :], z).mean(axis=-1)
    gap = loss[:, 0] - loss[:, 1]
    brier = ((b._prob(z) - y[:, None, :]) ** 2).mean(axis=-1)
    return gap, dict(loss=loss.mean(axis=0).tolist(), gap=float(gap.mean()),
                     benefit_q=int((gap > 0).sum()), ties=int((gap == 0).sum()),
                     brier=brier.mean(axis=0).tolist(),
                     median=float(np.median(gap)))


def _evaluate(past, train_y, future, test_y, folds):
    paths, fixed, selected, shared, indices = _fit_people(past, train_y, future, folds)
    use = _choose(paths, selected, folds)
    by_fold = _choose(fixed, shared, folds)
    scores = {}
    tuned, scores["tuned"] = _summarize(test_y, use)
    zero, scores["zero"] = _summarize(test_y, paths[:, :, 0])
    common, scores["common_scale"] = _summarize(test_y, by_fold)
    frozen, scores["common_zero"] = _summarize(test_y, fixed[:, :, 0])
    curve = _loss(test_y[:, None, None, :], paths).mean(axis=(0, 3))
    scores.update(
        loss_curve=curve.tolist(), tuned_spreads=np.asarray(SPREAD)[selected].tolist(),
        common_spreads=np.asarray(SPREAD)[shared].tolist(),
        changed_scale=(_choose(indices, selected, folds) != indices[:, :, 0]).sum(axis=0).tolist())
    gaps = dict(tuned=tuned, zero=zero, reduction=zero-tuned, common_scale=common,
                common_zero=frozen, common_reduction=frozen-common)
    for m, name in enumerate(MODELS):
        gaps[name + "_improvement"] = (
            _loss(test_y, paths[:, m, 0]) - _loss(test_y, use[:, m])).mean(axis=1)
    return gaps, scores


def _resample(folds, rng):
    """All rows of a sampled person keep their original fold in both loops."""
    sample = np.empty(len(folds), dtype=int)
    for f in range(tr.FOLDS):
        idx = np.flatnonzero(folds == f)
        sample[idx] = rng.choice(idx, size=len(idx))
    return sample


def _draw(x, y, future, target, folds, rows):
    gaps, _ = _evaluate(x[rows], y[rows], future[rows], target[rows], folds[rows])
    return {k: float(v.mean()) for k, v in gaps.items()}


def _intervals(draws):
    return {k: np.quantile([row[k] for row in draws], [.025, .975]).tolist()
            for k in draws[0]}


def _switch_counts(a):
    return (a[:, :, 1:] != a[:, :, :-1]).sum(axis=2)


def _groups(switches, gap):
    """Partition by first-block behavior only, before any test choice."""
    masks = dict(low=switches <= 12, middle=(switches > 12) & (switches < 24),
                 high=switches >= 24)
    return {k: dict(n=int(mask.sum()), gap=float(gap[mask].mean()) if mask.any() else None,
                    contribution=float(gap[mask].sum()/len(gap)),
                    benefit_q=int((gap[mask] > 0).sum())) for k, mask in masks.items()}


def study(actions, rewards, *, draws=0, seed=tr.SEED):
    """Return only aggregates. Bootstrap intervals condition on the five folds."""
    a, r = np.asarray(actions), np.asarray(rewards)
    if (a.dtype.kind not in "iuf" or r.dtype.kind not in "iuf"
            or a.ndim != 3 or a.shape[1:] != (2, 72) or a.shape != r.shape
            or not np.isin(a, (1, 2)).all() or not np.isfinite(r).all()
            or (r < 1).any() or (r > 99).any()):
        raise ValueError("need two aligned 72-trial blocks with actions 1–2 and rewards 1–99")
    if type(draws) is not int or draws < 0 or draws == 1:
        raise ValueError("bootstrap needs zero or at least two draws")
    folds = tr._folds(len(a), seed)
    past, future = (_features(a[:, k], r[:, k]) for k in (0, 1))
    train_y, test_y = a[:, 0] == 2, a[:, 1] == 2
    args = (past, train_y, future, test_y, folds)
    gaps, scores = _evaluate(*args)
    counts = _switch_counts(a)
    corr = None
    if np.all(counts.std(axis=0) > 0):
        corr = float(np.corrcoef(counts.T)[0, 1])
    result = dict(
        people=len(a), models=list(MODELS), spreads=list(SPREAD), seed=seed,
        scores=scores, contrasts={k: float(v.mean()) for k, v in gaps.items()},
        switches=dict(total=counts.sum(axis=0).tolist(), zero=(counts == 0).sum(axis=0).tolist(),
                      at_most_two=(counts <= 2).sum(axis=0).tolist(), correlation=corr,
                      quantiles=np.quantile(counts, [.10, .25, .50, .75, .90], axis=0).tolist()),
        by_first_block=_groups(counts[:, 0], gaps["tuned"]), draws=draws)
    if draws:
        rng = np.random.default_rng(seed + 300000)
        result["ci95"] = _intervals([_draw(*args, _resample(folds, rng)) for _ in range(draws)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="original NoisyRNN_fulldata_behavior.zip")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="number of full nested refits, much slower than the point estimates")
    args = parser.parse_args()
    try:
        with open(args.archive, "rb") as source:
            actions, rewards = b.load_public(source)
        result = study(actions, rewards, draws=args.bootstrap)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
