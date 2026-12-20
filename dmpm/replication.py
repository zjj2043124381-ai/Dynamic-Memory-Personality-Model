"""Transport frozen two-option predictors to three partial-feedback samples."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import bandit, clocks, older


# Original .mat files from hrl-team/decay_1. No participants' records shipped.
COMMIT = "9cc1d05cdfe86dfe572215f5f92b72a6a239d80f"
FILES = {
    "L2017a": (50, 4, "fd338cea134809a5af789f9dcd2fc8eac0b6771507ca5bd81a2839f912e5aae7"),
    "L2017b": (35, 4, "1486944e5fdc37b933ddae0ea23a8c9943e6091cc79c36c1d7e2ba6636bf3ddd"),
    "P2017a": (20, 8, "8e0f33b677df618e1e2fde4f69426731fb1fca1180a08a5103285bea15f7ff0b"),
    "S2021p": (143, 8, "d7168afcdf693a75757121bb910ef6fb287b07e49379bc4ac69374b02c282fe3"),
}
FAMILIES = ("trial_raw", "arm_raw", "trial_norm", "arm_norm", "recent", "older_arm", "older_trial")
RATES = older.WIDE


class Sequences(NamedTuple):
    action: np.ndarray
    reward: np.ndarray
    position: np.ndarray  # original within-context presentation, 1..24, zero for padding
    owner: np.ndarray


def sequences(state, action, reward):
    """Compact valid choices within each pair. Missing trials retain their slot in the split."""
    if not (state.shape == action.shape == reward.shape and state.ndim == 2):
        raise ValueError("expected matching person-by-presentation matrices")
    rows = []
    for i, (s, a, r) in enumerate(zip(state, action, reward)):
        for context in np.unique(s):
            mask = s == context
            if mask.sum() != 24:
                raise ValueError("expected 24 presentations per context")
            valid = np.isin(a[mask], (1, 2))
            chosen = a[mask][valid]
            earned = r[mask][valid]
            if not np.isin(earned, (-1, 1)).all():
                raise ValueError("invalid outcome for observed choice")
            slots = np.flatnonzero(valid) + 1
            # Only trailing padding is synthetic. It cannot affect a valid forecast.
            pad = 24 - len(slots)
            rows.append((np.pad(chosen, (0, pad), constant_values=1),
                         np.pad(earned, (0, pad)), np.pad(slots, (0, pad)), i))
    if not rows:
        raise ValueError("no participants")
    return Sequences(*(np.asarray(col, dtype=int) for col in zip(*rows)))


def read_file(name, raw):
    """Validate exact bytes before handing a public release to SciPy."""
    n, pairs, digest = FILES[name]
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected version of {name}.mat")
    from scipy.io import loadmat
    suffix = "p" if name == "S2021p" else ""
    keys = [field + suffix for field in ("sta", "cho", "out")]
    data = loadmat(io.BytesIO(raw), variable_names=keys, squeeze_me=True)
    arrays = [np.stack(data[key]).astype(float) for key in keys]
    if any(v.shape != (n, 24 * pairs) for v in arrays):
        raise ValueError("unexpected dimensions")
    return sequences(*arrays)


def features(seq):
    """Only within-pair histories. Convert -1/+1 to the 1/99 reward endpoints."""
    a, r = seq.action, 50 + 49 * seq.reward
    width = len(RATES)
    recent = older._matrix(a, r, RATES)
    arrays = [row[:, 2:2+4*width] for row in clocks._features(a, r, RATES)]
    return np.concatenate((recent[:, :, :8], np.stack(arrays, axis=1),
                           recent[:, :, 8:8+2*width]), axis=2)


def columns(model):
    if model == "recent":
        yield list(range(8))
        return
    active = [name for name in FAMILIES if name != "recent"]
    start = 8 + active.index(model) * len(RATES)
    for j in range(len(RATES)):
        yield list(range(8 if model.startswith("older_") else 2)) + [start + j]


class Frozen(NamedTuple):
    slopes: np.ndarray  # feature by rate
    index: int
    gradient: float


def fit(train, families=FAMILIES):
    good = train.position > 0
    x = features(train)[good]
    y = (train.action[good] == 2).astype(float)
    return _fit_matrix(x, y, families)


def _fit_matrix(x, y, families):
    y = y[None, :]
    scale = np.sqrt((x*x).mean(axis=0))
    scale[scale == 0] = 1.
    fitted = {}
    for model in families:
        costs, betas, gradients = [], [], []
        for idx in columns(model):
            z = x[:, idx] / scale[idx]
            value, _, beta, g = bandit._solve(z[None, :, :], y, intercepts=False)
            full = np.zeros(x.shape[1])
            full[idx] = beta / scale[idx]
            costs.append(value)
            betas.append(full)
            gradients.append(g)
        fitted[model] = Frozen(np.stack(betas, axis=1), int(np.argmin(costs)), max(gradients))
    return fitted


def per_person(values, seq):
    late = seq.position > 12
    counts = np.bincount(seq.owner, weights=late.sum(axis=1))
    if (counts == 0).any():
        raise ValueError("participant with no late responses")
    return np.bincount(seq.owner, weights=(values * late).sum(axis=1)) / counts


_MIX_PAIRS = {"choice": ("trial_norm", "arm_raw"), "history": ("older_arm", "recent")}
_MIX_COLUMNS = ("fixed_75", "anchored_static", "anchored")


def _bag_tail(seq):
    """Average over orders of *older* rewards within each option, at each prefix."""
    n, t = seq.action.shape
    row = np.arange(n)
    rates = np.asarray(RATES)
    count = np.zeros((n, 2), int)
    total, last = np.zeros((n, 2)), np.zeros((n, 2))
    x = np.empty((n, t, len(rates)))
    for j in range(t):
        length = np.maximum(count-1, 0)
        means = (total-last)/np.maximum(length, 1)
        mass = (1.-(1.-rates)**length[:, :, None])/rates
        signals = means[:, :, None]*mass
        x[:, j] = signals[:, 1]-signals[:, 0]
        seen = seq.position[:, j] > 0
        key = row[seen], (seq.action[seen, j] == 2).astype(int)
        count[key] += 1
        total[key] += seq.reward[seen, j]
        last[key] = seq.reward[seen, j]
    return x


def _tail_fit(x, y, unordered, fitted):
    """Fix the original slopes for ablations, then separately retrain the unordered model."""
    cols = np.array([c[-1] for c in columns("older_arm")])
    j = fitted.index
    old = fitted.slopes[:, j]
    projection = np.linalg.lstsq(x[:, :8], x[:, cols[j]], rcond=None)[0]
    replacement = x.copy()
    replacement[:, cols] = unordered
    alternative = _fit_matrix(replacement, y, ("older_arm",))["older_arm"]
    k = alternative.index
    return dict(original=old[:8], projected=old[:8]+projection*old[cols[j]],
                original_rate=j, original_gain=old[cols[j]],
                refit=alternative.slopes[:8, k], refit_rate=k,
                refit_gain=alternative.slopes[cols[k], k])


def _order_comparisons(seq, x, unordered, locked, candidates):
    """Keep 75% of the recent prediction in every mixture."""
    base, older = candidates["recent"], candidates["older_arm"]
    immediate = x[:, :, :8]
    truncated = immediate @ locked["original"]
    ablations = {
        "drop": truncated,
        "project": immediate @ locked["projected"],
        "bag": truncated + locked["original_gain"]*unordered[:, :, locked["original_rate"]],
        "bag_refit": (immediate @ locked["refit"]
                      + locked["refit_gain"]*unordered[:, :, locked["refit_rate"]]),
    }

    def blend(other):
        return -np.logaddexp(np.log(.75)-base, np.log(.25)-other)
    fixed = blend(older)
    out = {"history_diversity": per_person(.75*base+.25*older-fixed, seq)}
    for method, z in ablations.items():
        other = np.logaddexp(0., (3-2*seq.action)*z)
        out["history_"+method+"_gap"] = per_person(blend(other)-fixed, seq)
        if method == "bag_refit":
            out["order_alone"] = per_person(other-older, seq)
    return out


def _candidate_scores(x, seq, locked):
    """One chronological loss sequence per context. Other contexts cannot leak in."""
    signs = 3 - 2*seq.action
    out = {}
    for name in ("trial_norm", "arm_raw", "older_arm", "recent"):
        fit = locked[name]
        coef = fit.slopes[:, fit.index]
        idx = np.flatnonzero(coef)
        out[name] = np.logaddexp(0., signs*(x[:, :, idx] @ coef[idx]))
    return out


def _mixtures(loss, position, reset):
    """A neutral early likelihood resets score mixing, never the underlying histories."""
    from .transfer import _track

    keep = position > (12 if reset else 0)
    observed = np.where(keep, loss, 0.)
    first, baseline = observed
    switched = _track(observed, 1/24)[0]
    per_trial = -np.logaddexp(np.log(.25)-first, np.log(.75)-baseline)
    protected = _track(np.stack((switched, baseline)), 0.)[0]
    # Per-context cumulative 25:75 prior. Difference to obtain each predictive loss.
    c1, c2 = observed.cumsum(axis=2)
    static = -np.logaddexp(np.log(.25)-c1, np.log(.75)-c2)
    fixed = np.diff(static, axis=1, prepend=0.)
    return {k: np.where(keep, x, 0.) for k, x in
            zip(_MIX_COLUMNS, (per_trial, fixed, protected))}


def _cumulative_diagnostics(route, baseline, position):
    """Compute prefix risk both from the first trial and within the late period."""
    extra = route-baseline
    early = np.where((position > 0) & (position <= 12), extra, 0.)
    late = np.where(position > 12, extra, 0.)
    full = (early+late).cumsum(axis=1)
    since = late.cumsum(axis=1)
    return dict(full=float(full.max(initial=0.)), late=float(since.max(initial=0.)),
                late_above_log2=int((since.max(axis=1) > np.log(2.)+1.e-10).sum()))


def _online_comparisons(seq, candidates, *, audit=True):
    results, risk = {}, {}
    for pair, (one, two) in _MIX_PAIRS.items():
        loss = np.stack((candidates[one], candidates[two]))
        for reset in (False, True):
            key = pair + ("_reset" if reset else "_warm")
            forecasts = _mixtures(loss, seq.position, reset)
            for model, curve in forecasts.items():
                name = key+"_"+model
                results[name] = per_person(loss[1]-curve, seq)
            preferred = forecasts["anchored"]
            results[key+"_switch_gain"] = per_person(forecasts["anchored_static"]-preferred, seq)
            results[key+"_update_gain"] = per_person(forecasts["fixed_75"]-preferred, seq)
            if pair == "choice":
                results[key+"_vs_single"] = per_person(candidates["trial_norm"]-preferred, seq)
                results[key+"_vs_recent"] = per_person(candidates["recent"]-preferred, seq)
            if audit:
                base = np.where(seq.position > (12 if reset else 0), loss[1], 0.)
                risk[key] = _cumulative_diagnostics(preferred, base, seq.position)
    return results, risk


def evaluate(seq, locked, *, matrix=None):
    """Evaluate fixed rates and rates chosen using the prefix of the same pair only."""
    early = (seq.position > 0) & (seq.position <= 12)
    x = features(seq) if matrix is None else matrix
    signs = 3 - 2 * seq.action
    loss, brier = {}, {}
    for model, lock in locked.items():
        z = x @ lock.slopes
        trials = np.logaddexp(0, signs[:, :, None] * z)
        prefix = np.where(early[:, :, None], trials, 0.).sum(axis=1)
        chosen = np.where(early.any(axis=1), prefix.argmin(axis=1), lock.index)
        for select in ([False] if model == "recent" else [False, True]):
            name = model + ("_local" if select else "")
            index = chosen if select else np.full(len(seq.owner), lock.index)
            take = np.arange(len(seq.owner)), slice(None), index
            loss[name] = per_person(trials[take], seq)
            brier[name] = per_person((bandit._prob(z[take]) - (seq.action == 2))**2, seq)
    return loss, brier


def differences(loss):
    def gap(a, b):
        return loss[a] - loss[b]
    clock = (gap("trial_raw", "arm_raw") + gap("trial_norm", "arm_norm")) / 2
    amplitude = (gap("trial_norm", "trial_raw") + gap("arm_norm", "arm_raw")) / 2
    return {"primary": gap("trial_norm", "arm_raw"),
            "clock": clock, "denominator": amplitude,
            "local_gap": gap("trial_norm_local", "arm_raw_local"),
            "local_exp_gain": gap("trial_norm", "trial_norm_local"),
            "local_q_gain": gap("arm_raw", "arm_raw_local"),
            "q_over_recent": gap("recent", "arm_raw"),
            "older_over_recent": gap("recent", "older_arm"),
            "older_clock": gap("older_trial", "older_arm")}


def _interval(point, bootstrap):
    low, high = np.quantile(bootstrap, [.025, .975])
    return {"mean": float(point), "ci95": [float(low), float(high)]}


def study(samples, draws=1999):
    train = samples["L2017a"]
    mask = train.position > 0
    x = features(train)[mask]
    y = (train.action[mask] == 2).astype(float)
    locked = _fit_matrix(x, y, FAMILIES)
    bag = _tail_fit(x, y, _bag_tail(train)[mask], locked["older_arm"])
    rates = {m: RATES[f.index] for m, f in locked.items() if m != "recent"}
    rates["bag_refit"] = RATES[bag["refit_rate"]]
    rng = np.random.default_rng(20261220)
    output = {"training": "L2017a", "grid": list(RATES), "rates": rates,
              "training_valid": int((samples["L2017a"].position > 0).sum()),
              "gradient": max(f.gradient for f in locked.values()), "draws": draws,
              "test": {}}
    pooled = {}
    for name in ("L2017b", "P2017a", "S2021p"):
        seq = samples[name]
        matrix = features(seq)
        loss, brier = evaluate(seq, locked, matrix=matrix)
        n = len(loss["recent"])
        idx = rng.integers(0, n, (draws, n))
        row = {"participants": n, "pairs": len(seq.owner),
               "valid": int((seq.position > 0).sum()), "scored": int((seq.position > 12).sum()),
               "log_loss": {m: float(v.mean()) for m, v in loss.items()},
               "brier": {m: float(v.mean()) for m, v in brier.items()}, "contrasts": {}}
        for key, d in differences(loss).items():
            boot = d[idx].mean(axis=1)
            pooled.setdefault(key, []).append((d.mean(), boot))
            row["contrasts"][key] = {**_interval(d.mean(), boot), "positive": int((d > 0).sum())}
        candidates = _candidate_scores(matrix, seq, locked)
        gaps, bounds = _online_comparisons(seq, candidates)
        gaps.update(_order_comparisons(seq, matrix, _bag_tail(seq), bag, candidates))
        row["online"] = dict(contrasts={}, cumulative_extra=bounds)
        for key, gap in gaps.items():
            boot = gap[idx].mean(axis=1)
            pooled.setdefault(key, []).append((gap.mean(), boot))
            row["online"]["contrasts"][key] = dict(
                **_interval(gap.mean(), boot), positive=int((gap > 1.e-12).sum()))
        output["test"][name] = row
    output["online_design"] = (
        "Equal people within sample. Histories reset between pairs. Score positions 13-24. "
        "Warm uses early responses to update mixture weights. Reset keeps histories but "
        "starts the mixture at scoring. Choice uses single and Q, history uses older-arm "
        "and recent. Gains subtract mixture from Q or recent. Switch and update gains "
        "compare the anchored switch with the static posterior and 75% per-trial mixture. "
        "Tail gaps subtract the original 25% ordered mixture from its control. "
        "Order alone compares refitted unordered minus ordered without mixing."
    )
    output["equal_samples"] = {
        k: _interval(np.mean([a for a, _ in z]), np.mean([b for _, b in z], axis=0))
        for k, z in pooled.items()}
    return output


def _resamples(samples, draws):
    sizes = {k: int(v.owner.max())+1 for k, v in samples.items()}
    rng = np.random.default_rng(41093)
    # Keep the legacy draw order, including each late sample.
    for _ in range(draws):
        yield {k: rng.integers(0, sizes[k], sizes[k]) for k in FILES}


def _replicates(samples, draws):
    """Resample people once per file. Three held-out samples share one new training fit."""
    train = samples["L2017a"]
    mask = train.position > 0
    x = features(train)[mask]
    y = (train.action[mask] == 2).astype(float)
    ids = np.broadcast_to(train.owner[:, None], mask.shape)[mask]
    people = [np.flatnonzero(ids == u) for u in np.unique(ids)]
    unordered = _bag_tail(train)[mask]
    test = {k: (samples[k], features(samples[k]), _bag_tail(samples[k]))
            for k in ("L2017b", "P2017a", "S2021p")}
    models = ("trial_norm", "arm_raw", "recent", "older_arm")
    for chosen in draws:
        idx = np.concatenate([people[i] for i in chosen["L2017a"]])
        lock = _fit_matrix(x[idx], y[idx], models)
        grid = {name: fit.index for name, fit in lock.items() if name != "recent"}
        bag = _tail_fit(x[idx], y[idx], unordered[idx], lock["older_arm"])
        grid["bag_refit"] = bag["refit_rate"]
        rows = {}
        for k, (seq, matrix, alt) in test.items():
            candidates = _candidate_scores(matrix, seq, lock)
            gap = per_person(candidates["trial_norm"]-candidates["arm_raw"], seq)
            contrasts, _ = _online_comparisons(seq, candidates, audit=False)
            contrasts.update(_order_comparisons(seq, matrix, alt, bag, candidates))
            contrasts["primary"] = gap
            rows[k] = {name: float(v[chosen[k]].mean()) for name, v in contrasts.items()}
        yield grid, rows


def _refit_summary(reps):
    grids, scores = zip(*reps)
    hist = {key: np.bincount([g[key] for g in grids], minlength=len(RATES)).tolist()
            for key in grids[0]}
    test = list(scores[0])
    statistics = {}
    for name in scores[0][test[0]]:
        boot = {key: np.array([row[key][name] for row in scores]) for key in test}
        boot["equal_samples"] = np.mean(list(boot.values()), axis=0)
        statistics[name] = {k: np.quantile(v, [.025, .975]).tolist() for k, v in boot.items()}
    return dict(draws=len(scores), seed=41093, rate_counts=hist,
                primary_ci95=statistics.pop("primary"), online_ci95=statistics)


def refit(samples, draws):
    """Preserve entire people when resampling the source and all three target files."""
    if not isinstance(draws, int) or isinstance(draws, bool) or draws < 2:
        raise ValueError("use at least two bootstrap draws")
    return _refit_summary(_replicates(samples, _resamples(samples, draws)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help=f"directory with four .mat files at {COMMIT}")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="refit primary and sequential comparisons, e.g. 1999 draws")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.bootstrap == 1:
        parser.error("use 0 or at least 2 refits")
    try:
        samples = {k: read_file(k, (args.folder / (k + ".mat")).read_bytes()) for k in FILES}
        result = study(samples)
        if args.bootstrap:
            result["refit"] = refit(samples, args.bootstrap)
    except (OSError, KeyError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
