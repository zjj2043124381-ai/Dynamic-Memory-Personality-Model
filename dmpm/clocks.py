"""Post hoc clock and amplitude controls for the two-block bandit study.

All histories start empty. Fits, the choice of alpha, projections and column
scales use block one only. The public result contains aggregate scores only.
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


def _grid_fits(base, signal, y):
    """Fit each candidate independently with population-training people only."""
    costs, coefficients = [], []
    for k in range(signal.shape[-1]):
        design = np.concatenate((base, signal[:, :, k:k+1]), axis=-1)
        cost, _, weights, _ = bandit._solve(design, y)
        costs.append(cost)
        coefficients.append(weights)
    return int(np.argmin(costs)), np.asarray(coefficients)


def _adapt_columns(common, signal, outcomes, k, weights):
    """Local offset and inertia at the common grid point, then select a column."""
    from .transfer import _local

    offset = common @ weights[:-1] + signal[:, k] * weights[-1]
    local, _ = _local(offset, outcomes, common[:, 0])
    slope = weights.copy()
    slope[0] += local[1]
    familiar = local[0] + common @ slope[:-1]
    logits = familiar[:, None] + signal * slope[-1]
    loss = np.logaddexp(0., (1 - 2*outcomes[:, None]) * logits).sum(axis=0)
    return local[0], slope, int(np.argmin(loss))


def _divisors(x):
    rms = np.sqrt(np.mean(x ** 2, axis=(0, 1)))
    return np.where(rms > 0, rms, 1.)


def _personal_clock(x, y, ids, columns, rescale):
    """Fit population and person parameters before looking at any future block."""
    from .transfer import FOLDS

    n = len(y)
    intercept = np.empty(n)
    slopes = np.empty((n, 3))
    choices = np.empty(n, dtype=int)
    population = []
    for fold in range(FOLDS):
        train = ids != fold
        history = np.take(x[train], columns, axis=-1)
        divisors = _divisors(history) if rescale else np.ones(len(columns))
        k, fitted = _grid_fits(x[train, :, :2], history / divisors, y[train])
        weights = fitted[k]
        population.append(k)
        for i in np.flatnonzero(~train):
            signal = np.take(x[i], columns, axis=-1) / divisors
            level, slope, j = _adapt_columns(x[i, :, :2], signal, y[i], k, weights)
            choices[i] = j
            intercept[i] = level
            slope[-1] /= divisors[j]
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


def _clock_report(x, y, ids, rescale, future, actions, rewards, grid=bandit.ALPHAS, *, locks=None):
    losses, models, means = {}, {}, {}
    for k, name in enumerate(_CLOCKS):
        columns = 2 + k * len(grid) + np.arange(len(grid))
        lock = _personal_clock(x, y, ids, columns, rescale)
        if locks is not None and name in _COMPARE:
            locks[name] = lock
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


# Same 12 choice histories for both reward models. A trace is the value
# of the corresponding history under a constant reward of 99 and a reference of 50.
_COMPARE = ("trial_norm", "arm_raw")


def _history_pair(actions, rewards, reference=50.):
    cols = np.concatenate([_indices(k) for k in _COMPARE])
    return np.stack([_block_matrix(actions[:, j], rewards[:, j], reference)[:, :, cols]
                     for j in range(2)], axis=1)


def _indices(name):
    n = len(bandit.ALPHAS)
    return 2 + _CLOCKS.index(name)*n + np.arange(n)


def _project(history, trace, train, shift):
    """One through-origin coefficient per column. Train on others' block one."""
    # Make reduction order independent of the held-out array's memory layout.
    t = np.ascontiguousarray(trace[train, 0])
    h = np.ascontiguousarray(history[train, 0])
    den = np.sum(t*t, axis=(0, 1))
    num = np.sum(t*h, axis=(0, 1))
    slope = np.divide(num, den, where=den > 0, out=np.full_like(num, shift))
    residual = history - trace*slope
    # Do not standardize tiny numerical ghosts of a constant reward.
    supported = np.mean(residual[train, 0]**2, axis=(0, 1)) > 1.e-24
    residual[..., ~supported] = 0.
    return residual, slope


def _profile(common, signal, outcomes, weights):
    """Local offsets for every column, each with its own fitted global slopes."""
    from .transfer import _local

    fit = common @ weights[:, :-1].T + signal * weights[:, -1]
    previous = common[:, :, 0]
    local = np.array([_local(z, outcomes, previous[0])[0] for z in fit[0].T])
    fit += local[:, 0] + previous[:, :, None]*local[:, 1]
    cost = np.logaddexp(0., (1-2*outcomes[:, None])*fit[0]).sum(axis=0)
    cost += .5*(local**2).sum(axis=1)
    return fit[1], int(np.argmin(cost))


def _trace_models(a, r, ids, history, trace, shift=0.):
    """Fit only on block one. Block two supplies forward scores after each choice of slopes."""
    from .transfer import FOLDS

    n, size = len(a), len(bandit.ALPHAS)
    immediate = np.zeros((*a.shape, 2))
    immediate[:, :, 1:, 0] = np.where(a[:, :, :-1] == 2, 1., -1.)
    immediate[:, :, 1:, 1] = immediate[:, :, 1:, 0]*(r[:, :, :-1]-50.)/49
    y = (a[:, 0] == 2).astype(float)
    zero = np.zeros((*a.shape, 1))
    logits, choices, shared = {}, {}, {}

    for fold in range(FOLDS):
        train = ids != fold
        m = trace / _divisors(trace[train, 0])
        base = np.concatenate((immediate, m), axis=-1)
        residual, _ = _project(history, trace, train, shift)
        variants = {"controls": zero}
        for kind, source in (("raw", history), ("residual", residual)):
            values = source / _divisors(source[train, 0])
            for j, model in enumerate(_COMPARE):
                variants[kind+"_"+model] = values[..., j*size:(j+1)*size]
        for name, signal in variants.items():
            k, weights = _grid_fits(base[train, 0], signal[train, 0], y[train])
            shared.setdefault(name, []).append(k)
            options = (name,) if name == "controls" else (name, "shared_"+name, "profile_"+name)
            for label in options:
                if fold == 0:
                    logits[label] = np.empty_like(y)
                    choices[label] = np.zeros(n, dtype=int)
            for i in np.flatnonzero(~train):
                intercept, slope, j = _adapt_columns(base[i, 0], signal[i, 0], y[i], k, weights[k])
                choices[name][i] = j
                logits[name][i] = (intercept + base[i, 1] @ slope[:-1]
                                   + signal[i, 1, :, j] * slope[-1])
                if name != "controls":
                    paths, selected = _profile(base[i], signal[i], y[i], weights)
                    for label, index in zip(options[1:], (k, selected)):
                        choices[label][i] = index
                        logits[label][i] = paths[:, index]
    return logits, choices, shared


def _trace_summary(actions, rewards, ids, predictions, choices, shared):
    sign = np.where(actions[:, 1] == 2, -1., 1.)
    scores, losses, models, paired = {}, {}, {}, {}
    for name, z in predictions.items():
        loss = np.logaddexp(0., sign*z)
        losses[name] = loss
        score = np.column_stack((loss.mean(axis=1), (bandit._prob(sign*z)**2).mean(axis=1)))
        scores[name] = score
        row = dict(log_loss=float(score[:, 0].mean()), brier=float(score[:, 1].mean()))
        if name != "controls":
            counts = np.bincount(choices[name], minlength=len(bandit.ALPHAS))
            row.update(personal_counts=counts.tolist())
            if name in shared:
                row["fold_alpha"] = [bandit.ALPHAS[j] for j in shared[name]]
        models[name] = row

    def compare(left, right, name):
        delta = scores[left] - scores[right]
        gain = losses[left] - losses[right]
        strata = _strata(actions[:, 1], rewards[:, 1], gain)
        d = delta[:, 0]
        leave_one = (d.sum()-d)/(len(d)-1)
        paired[name] = dict(
            **bandit._paired(delta), median=float(np.median(d)),
            drop_one_range=[float(leave_one.min()), float(leave_one.max())],
            fold_means=[float(delta[ids == k, 0].mean()) for k in np.unique(ids)],
            first_stay_switch={k: strata[k]["contribution"] for k in ("first", "stay", "switch")},
        )

    for prefix in ("", "shared_", "profile_"):
        for kind in ("raw", "residual"):
            trial, arm = (prefix+kind+"_"+key for key in _COMPARE)
            compare(trial, arm, prefix+kind+"_gap")
            for model in (trial, arm):
                compare("controls", model, "gain_"+model)
    return dict(models=models, paired=paired)


def _fixed_grid(x, columns, ids, fit, chosen):
    """Keep a person's original column, with newly fitted slopes and scales."""
    level, slopes, new, shared = fit
    adjusted = slopes.copy()
    for fold in np.unique(ids):
        take = ids == fold
        scale = _divisors(np.take(x[~take], columns, axis=-1))
        adjusted[take, -1] *= scale[new[take]] / scale[chosen[take]]
    return level, adjusted, chosen, shared


def _reference_paths(a, r, ids, matrices, locks):
    """Change historical inputs, then refit, then let each person change grid point."""
    sign = np.where(a[:, 1] == 2, -1., 1.)
    paths = {}
    for reference in (40, 60):
        train, test = matrices[reference]
        losses, changed = {}, {}
        for name in _COMPARE:
            cols = _indices(name)
            old, new = locks[50][name], locks[reference][name]
            changed[name] = int((old[2] != new[2]).sum())
            keep = _fixed_grid(train, cols, ids, new, old[2])
            for stage, fit in (("frozen", old), ("refit", keep), ("reselected", new)):
                z = _clock_logits(test, cols, fit)
                losses.setdefault(stage, {})[name] = np.logaddexp(0., sign*z)
        row = dict(changed=changed)
        for stage, pair in losses.items():
            gap = pair["trial_norm"] - pair["arm_raw"]
            strata = _strata(a[:, 1], r[:, 1], gap)
            row[stage] = dict(gap=float(gap.mean()), **{
                k: strata[k]["contribution"] for k in ("first", "stay", "switch")})
        paths[str(reference)] = row
    return paths


def _choice_check(actions, rewards, ids, matrices, locks):
    trace = _history_pair(actions, np.full_like(rewards, 99.))
    indices = np.concatenate([_indices(name) for name in _COMPARE])
    history = np.stack([x[:, :, indices] for x in matrices[50]], axis=1)
    z, chosen, shared = _trace_models(actions, rewards, ids, history, trace)
    check = _trace_summary(actions, rewards, ids, z, chosen, shared)
    check["centers"] = {}
    check["paths"] = _reference_paths(actions, rewards, ids, matrices, locks)
    error = 0.
    for reference in (40, 60):
        shift = (50.-reference)/49
        other = np.stack([x[:, :, indices] for x in matrices[reference]], axis=1)
        error = max(error, float(np.max(np.abs(other - history - shift*trace))))
        scores, picks, fitted = _trace_models(actions, rewards, ids, other, trace, shift)
        peaks = {}
        for key in scores:
            if key == "controls":
                continue
            peaks[key] = dict(logit_max_change=float(np.max(np.abs(scores[key]-z[key]))),
                              personal_changes=int((picks[key] != chosen[key]).sum()))
            if key in fitted:
                peaks[key]["population_changes"] = sum(
                    i != j for i, j in zip(fitted[key], shared[key]))
        check["centers"][str(reference)] = peaks
    check["identity_max_error"] = error
    check["design"] = (
        "Immediate action and its signed reward plus the same twelve choice histories. "
        "Raw reward signal or its residual against the matching choice history. "
        "Through-origin projection and RMS use only other people's block one. "
        "Shared uses a single grid point. Unprefixed reselects with slopes fixed. "
        "Profile recalibrates at each column with its own population fit. "
        "Drop-one ranges omit one score at a time without refitting. "
        "In paths the gap is normalized trial minus raw selected-arm loss. "
        "Refit allows a new shared grid point but holds each personal grid point fixed."
    )
    return check


def transfer_check(actions, rewards, *, seed, wide=None, traces=False):
    """Matched-clock analysis for already validated, aligned bandit data."""
    from .transfer import _folds

    a = np.asarray(actions)
    r = np.asarray(rewards, dtype=float)
    y = (a[:, 0] == 2).astype(float)
    ids = _folds(len(a), seed)
    report = {}
    matrices, locks = {}, {}
    for reference in (50, 40, 60):
        history = _block_matrix(a[:, 0], r[:, 0], reference)
        future = _block_matrix(a[:, 1], r[:, 1], reference)
        if traces:
            matrices[reference] = history, future
            locks[reference] = {}
        for rescale in ((True, False) if reference == 50 else (True,)):
            name = ("rms_" if rescale else "raw_") + str(reference)
            capture = locks[reference] if traces and rescale else None
            report[name] = _clock_report(history, y, ids, rescale, future, a[:, 1], r[:, 1],
                                         locks=capture)
    if traces:
        report["choice_traces"] = _choice_check(a, r, ids, matrices, locks)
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
