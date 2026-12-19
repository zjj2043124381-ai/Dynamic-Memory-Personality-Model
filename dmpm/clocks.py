"""Post hoc clock and amplitude controls for the two-block bandit study.

All histories start empty. Fits, the choice of alpha and each third-column
scale use block one only. The public result contains aggregate scores only.
"""

from typing import NamedTuple

import numpy as np

from . import bandit


def _anchor(ratio):
    """Multipliers of h making the equally weighted kernel reach 1/2 at age h."""
    lo, hi = 1., ratio
    for _ in range(60):
        c = (lo + hi) / 2
        if 2 ** (-c) + 2 ** (-c / ratio) > 1:
            lo = c
        else:
            hi = c
    return 1 / c, ratio / c


_ANCHORS = {"dual_2": _anchor(2), "dual_8": _anchor(8), "dual_22_5": _anchor(22.5),
            "legacy_22_5": (1 / 4, 45 / 8)}
_CLOCKS = ("trial_raw", "arm_raw", "trial_norm", "arm_norm")
_NAMES = (*_CLOCKS, *_ANCHORS)


def _half_lives(alphas):
    return -np.log(2.) / np.log1p(-np.asarray(alphas, dtype=float))


def _features(actions, rewards, alphas, *, reference=50.):
    """Yield features before reading each action and its chosen reward."""
    n, trials = actions.shape
    alpha = np.asarray(alphas, dtype=float)
    offset = alpha / (1 - alpha)
    people = np.arange(n)
    prev = np.zeros((n, 2))
    z, mass = np.zeros((n, len(alpha))), np.zeros(len(alpha))
    q = np.zeros((n, 2, len(alpha)))
    arm_mass = np.zeros_like(q)
    halves = np.array(list(_ANCHORS.values()))[:, None, :] * _half_lives(alpha)[:, None]
    decay = np.exp2(-1 / halves)
    dual_z, dual_mass = np.zeros((n, *decay.shape)), np.zeros_like(decay)
    for t in range(trials):
        arm = q[:, 1] - q[:, 0]
        dual = dual_z.sum(axis=-1) / (2 + dual_mass.sum(axis=-1))
        yield np.column_stack((prev, z, arm, z / (offset + mass),
                               arm / (offset + arm_mass.sum(axis=1)), dual.reshape(n, -1)))

        chosen = people, (actions[:, t] == 2).astype(int)
        reward = (np.asarray(rewards[:, t], dtype=float) - 50.) / 49
        prev[:, 0] = 2 * chosen[1] - 1
        prev[:, 1] = prev[:, 0] * reward
        reward = reward + (50. - reference) / 49
        u = prev[:, 0] * reward
        z += alpha * (u[:, None] - z)
        mass += alpha * (1 - mass)
        q[chosen] += alpha * (reward[:, None] - q[chosen])
        arm_mass[chosen] += alpha * (1 - arm_mass[chosen])
        dual_z = (dual_z + u[:, None, None, None]) * decay
        dual_mass = (dual_mass + 1) * decay


class _Fit(NamedTuple):
    index: int | None
    column: int | None
    rms: float
    divisor: float
    cost: float
    intercepts: np.ndarray
    slopes: np.ndarray


def _fit(actions, rewards, alphas):
    """Select on penalized training loss. The earliest alpha wins exact ties."""
    size = len(alphas)
    x = np.empty((*actions.shape, 2 + size * len(_NAMES)))
    for t, row in enumerate(_features(actions, rewards, alphas)):
        x[:, t] = row
    y = (actions == 2).astype(float)
    gradients = []

    def solve(index=None, column=None, scale=False):
        rms, divisor = 0., 1.
        design = x[:, :, :2]
        if column is not None:
            design = np.take(x, (0, 1, column), axis=2)
            rms = float(np.sqrt(np.mean(design[:, :, 2] ** 2)))
            if scale and rms > 0:
                divisor = rms
                design[:, :, 2] /= divisor
        cost, b, w, norm = bandit._solve(design, y)
        b.flags.writeable = w.flags.writeable = False
        gradients.append(norm)
        return _Fit(index, column, rms, divisor, cost, b, w)

    strong = solve()
    locked, zero = {}, 0
    for mode in ("raw", "rms"):
        grid = {
            name: [solve(i, 2 + k * size + i, mode == "rms") for i in range(size)]
            for k, name in enumerate(_NAMES)
        }
        zero = sum(f.rms == 0 for row in grid.values() for f in row)
        best = {name: min(row, key=lambda f: f.cost) for name, row in grid.items()}
        q, single = best["arm_raw"].index, best["trial_norm"].index
        locked[mode] = dict(
            tuned=dict(strong=strong, **best),
            fixed_clock={k: grid[k][q] for k in _CLOCKS},
            fixed_shape={k: grid[k][single] for k in ("trial_norm", *_ANCHORS)},
        )
    return locked, dict(fits=len(gradients), max_abs_gradient=max(gradients),
                        zero_rms_columns=zero)


def _score(actions, rewards, alphas, locked):
    """No fitting or selection here. Score after generating all logits at t."""
    fits = {(mode, view, k): f for mode, views in locked.items()
            for view, group in views.items() for k, f in group.items()}
    scores = {key: np.zeros((len(actions), 2)) for key in fits}
    for t, row in enumerate(_features(actions, rewards, alphas)):
        logits = {}
        for key, fit in fits.items():
            z = fit.intercepts + row[:, :2] @ fit.slopes[:2]
            if fit.column is not None:
                z += (row[:, fit.column] / fit.divisor) * fit.slopes[2]
            logits[key] = z
        y = (actions[:, t] == 2).astype(float)
        for key, z in logits.items():
            scores[key][:, 0] += np.logaddexp(0, (1 - 2 * y) * z)
            scores[key][:, 1] += (bandit._prob(z) - y) ** 2
    return {key: value / actions.shape[1] for key, value in scores.items()}


def _contrasts(scores):
    pairs = {}
    if "arm_raw" in scores:
        tr, ar, tn, an = (scores[k] for k in _CLOCKS)
        # Average the two paths from normalized trial time to raw arm time.
        pairs.update(trial_norm_minus_arm_raw=tn - ar, trial_raw_minus_arm_raw=tr - ar,
                     trial_norm_minus_arm_norm=tn - an, trial_norm_minus_trial_raw=tn - tr,
                     arm_norm_minus_arm_raw=an - ar, interaction=(tn - an) - (tr - ar),
                     clock_component=((tr - ar) + (tn - an)) / 2,
                     amplitude_component=((tn - tr) + (an - ar)) / 2)
    if "dual_2" in scores:
        for k in _ANCHORS:
            pairs["trial_norm_minus_" + k] = scores["trial_norm"] - scores[k]
        pairs["legacy_22_5_minus_dual_22_5"] = scores["legacy_22_5"] - scores["dual_22_5"]
    if "strong" in scores:
        for k in ("trial_norm", "arm_raw"):
            pairs["strong_minus_" + k] = scores["strong"] - scores[k]
    return {key: bandit._paired(diff) for key, diff in pairs.items()}


def study(actions, rewards, alphas=bandit.ALPHAS) -> dict:
    """Compare both factors and fixed-ratio mixtures on one ordered alpha grid."""
    a, r = np.asarray(actions), np.asarray(rewards)
    if a.ndim != 3 or not len(a) or a.shape[1:] != (2, 72) or r.shape != a.shape:
        raise ValueError("expected matching nonempty (people, 2, 72) arrays")
    if (a.dtype.kind not in "iuf" or r.dtype.kind not in "iuf"
            or not np.all((a == 1) | (a == 2)) or not np.all((r >= 1) & (r <= 99))):
        raise ValueError("actions must be 1 or 2 and chosen rewards in [1, 99]")
    grid = np.asarray(alphas, dtype=float)
    if (grid.ndim != 1 or not grid.size or not np.all((1 - grid < 1) & (grid < 1))
            or not np.all(np.diff(grid) > 0)):
        raise ValueError("need increasing alphas with 0 < 1-alpha < 1")
    r = r.astype(float, copy=False)
    locked, diagnostics = _fit(a[:, 0], r[:, 0], grid)
    scores = _score(a[:, 1], r[:, 1], grid, locked)
    h = _half_lives(grid)
    design = dict(
        people=len(a), train_block=1, test_block=2, trials_per_block=72,
        alphas=grid.tolist(), equivalent_h=h.tolist(), anchors={k: list(v) for k, v in _ANCHORS.items()},
        scale="RMS of the third column across all training rows only, no centering, zero uses 1",
        clock="trial uses all trials, arm only selections of the rewarded arm, ages start at 1",
        amplitude="raw is z, norm is z/(alpha/(1-alpha)+mass)",
        fixed_clock="alpha of arm_raw (Q) in block one",
        fixed_shape="alpha of trial_norm (single exponential) in block one",
        components="Average path effects from trial_norm to arm_raw. Interaction is normalized "
                   "minus raw trial-to-arm loss contrast. All intervals condition on the fits.",
    )
    report = dict(design=design, diagnostics=diagnostics)
    for mode, views in locked.items():
        report[mode] = {}
        for view, group in views.items():
            sample = {k: scores[mode, view, k] for k in group}
            models = {}
            for k, fit in group.items():
                info = dict(zip(bandit._METRICS, map(float, sample[k].mean(axis=0))))
                i = fit.index
                if i is not None:
                    info.update(alpha=float(grid[i]), h=float(h[i]), train_rms=fit.rms,
                                divisor=fit.divisor, at_boundary=i in (0, len(grid) - 1))
                    if k in _ANCHORS:
                        info["halves"] = [float(h[i] * v) for v in _ANCHORS[k]]
                models[k] = info
            part = dict(models=models, paired=_contrasts(sample))
            if view == "tuned":
                report[mode].update(part)
            else:
                part["alpha"] = models["trial_norm"]["alpha"]
                report[mode][view] = part
    report["raw_minus_rms"] = {
        k: bandit._paired(scores["raw", "tuned", k] - scores["rms", "tuned", k])
        for k in _NAMES
    }
    return report


def _block_matrix(actions, rewards, reference, grid=bandit.ALPHAS):
    """Change the zero of stored rewards only. The immediate controls stay fixed."""
    size = 2 + len(_CLOCKS) * len(grid)
    rows = _features(actions, rewards, grid, reference=reference)
    return np.stack([x[:, :size] for x in rows], axis=1)


def _personal_clock(x, y, ids, columns, rescale):
    """Fit population and person parameters before looking at any future block."""
    from .transfer import FOLDS, _local

    n = len(y)
    intercept = np.empty(n)
    slopes = np.empty((n, 3))
    choices = np.empty(n, dtype=int)
    population = []
    for fold in range(FOLDS):
        train = ids != fold
        base = x[train, :, :2]
        history = np.take(x[train], columns, axis=-1)
        divisors = np.ones(len(columns))
        if rescale:
            rms = np.sqrt(np.mean(history ** 2, axis=(0, 1)))
            divisors = np.where(rms > 0, rms, 1.)
        best = None
        for k in range(len(columns)):
            feature = history[:, :, k:k+1] / divisors[k]
            design = np.concatenate((base, feature), axis=-1)
            cost, _, weights, _ = bandit._solve(design, y[train])
            if best is None or cost < best[0]:
                best = cost, k, weights
        _, k, weights = best
        population.append(k)
        for i in np.flatnonzero(~train):
            common = x[i, :, :2]
            signal = np.take(x[i], columns, axis=-1) / divisors
            offset = common @ weights[:2] + signal[:, k] * weights[2]
            local, _ = _local(offset, y[i], common[:, 0])
            slope = weights.copy()
            slope[0] += local[1]
            familiar = local[0] + common @ slope[:2]
            logits = familiar[:, None] + signal * slope[2]
            loss = np.logaddexp(0., (1 - 2*y[i, :, None]) * logits).sum(axis=0)
            j = int(np.argmin(loss))
            choices[i] = j
            intercept[i] = local[0]
            slope[2] /= divisors[j]
            slopes[i] = slope
    return intercept, slopes, choices, population


def _clock_logits(x, columns, lock):
    intercept, slopes, choices, _ = lock
    picked = np.asarray(columns)[choices]
    selected = x[np.arange(len(x)), :, picked]
    return (intercept[:, None] + np.einsum("ntk,nk->nt", x[:, :, :2], slopes[:, :2])
            + selected * slopes[:, 2, None])


def _strata(actions, rewards, gain):
    """Partition the same total three ways. Stay/switch uses the outcome."""
    prev = np.zeros_like(actions)
    prev[:, 1:] = actions[:, :-1]
    first = prev == 0
    same = actions == prev
    run = np.zeros(actions.shape, dtype=int)
    for t in range(1, actions.shape[1]):
        run[:, t] = 1 + same[:, t-1] * run[:, t-1]
    last = np.zeros_like(gain)
    last[:, 1:] = rewards[:, :-1]
    masks = dict(first=first, stay=same, switch=~(first | same),
                 run_one=run == 1, run_two_three=(run == 2) | (run == 3),
                 run_four_plus=run >= 4, low=(last < 50) & ~first,
                 neutral=last == 50, high=last > 50)
    return {
        key: dict(n=int(mask.sum()), people=int(mask.any(axis=1).sum()),
                  conditional=float(gain[mask].mean()) if mask.any() else None,
                  contribution=float(gain[mask].sum() / gain.size))
        for key, mask in masks.items()
    }


def _clock_report(x, y, ids, rescale, future, actions, rewards, grid=bandit.ALPHAS):
    losses, models, means = {}, {}, {}
    for k, name in enumerate(_CLOCKS):
        columns = 2 + k * len(grid) + np.arange(len(grid))
        lock = _personal_clock(x, y, ids, columns, rescale)
        z = _clock_logits(future, columns, lock)
        sign = np.where(actions == 2, -1., 1.)
        loss = np.logaddexp(0., sign * z)
        losses[name] = loss
        means[name] = np.column_stack((loss.mean(axis=1),
                                       (bandit._prob(sign * z) ** 2).mean(axis=1)))
        models[name] = dict(
            log_loss=float(means[name][:, 0].mean()), brier=float(means[name][:, 1].mean()),
            fold_alpha=[grid[j] for j in lock[3]],
            personal_counts=np.bincount(lock[2], minlength=len(columns)).tolist(),
        )
    gain = losses["trial_norm"] - losses["arm_raw"]
    per_person = gain.mean(axis=1)
    return dict(
        models=models, paired=_contrasts(means),
        trial_norm_minus_arm_raw=dict(
            fold_means=[float(per_person[ids == j].mean()) for j in range(ids.max()+1)],
            strata=_strata(actions, rewards, gain),
        ),
    )


def transfer_check(actions, rewards, *, seed, wide=None):
    """Matched-clock analysis for already validated, aligned bandit data."""
    from .transfer import _folds

    a = np.asarray(actions)
    r = np.asarray(rewards, dtype=float)
    y = (a[:, 0] == 2).astype(float)
    ids = _folds(len(a), seed)
    report = {}
    for reference in (50, 40, 60):
        history = _block_matrix(a[:, 0], r[:, 0], reference)
        future = _block_matrix(a[:, 1], r[:, 1], reference)
        for rescale in ((True, False) if reference == 50 else (True,)):
            name = ("rms_" if rescale else "raw_") + str(reference)
            report[name] = _clock_report(history, y, ids, rescale, future, a[:, 1], r[:, 1])
    if wide is not None:
        x = _block_matrix(a[:, 0], r[:, 0], 50, wide)
        future = _block_matrix(a[:, 1], r[:, 1], 50, wide)
        report["wide_50"] = _clock_report(x, y, ids, True, future, a[:, 1], r[:, 1], wide)
        report["wide_50"]["alphas"] = list(wide)
    return dict(
        seed=seed, alphas=list(bandit.ALPHAS), people=len(a),
        design="Five person folds. Train on others' block 1. Unit-ridge calibration of "
               "intercept and inertia on own block 1 at shared alpha, then reselect one "
               "alpha with fixed coefficients. Raw or per-candidate RMS of training "
               "people's signal. Only the memory term changes its reward reference. "
               "Reset for block 2, then score before update.",
        groups="Each partition includes first trials. Stay vs switch uses the current "
               "outcome and is descriptive. Run length and previous reward use only "
               "past trials. Low/high compare previous reward with 50. Contributions "
               "share the full denominator. Inference conditions on overlapping fits.",
        **report,
    )
