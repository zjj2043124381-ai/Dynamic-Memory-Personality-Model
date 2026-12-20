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


def evaluate(seq, locked):
    """Evaluate fixed rates and rates chosen using the prefix of the same pair only."""
    early = (seq.position > 0) & (seq.position <= 12)
    x = features(seq)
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
    locked = fit(samples["L2017a"])
    rates = {m: RATES[f.index] for m, f in locked.items() if m != "recent"}
    rng = np.random.default_rng(20261220)
    output = {"training": "L2017a", "grid": list(RATES), "rates": rates,
              "training_valid": int((samples["L2017a"].position > 0).sum()),
              "gradient": max(f.gradient for f in locked.values()), "draws": draws,
              "test": {}}
    pooled = {}
    for name in ("L2017b", "P2017a", "S2021p"):
        seq = samples[name]
        loss, brier = evaluate(seq, locked)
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
        output["test"][name] = row
    output["equal_samples"] = {
        k: _interval(np.mean([a for a, _ in z]), np.mean([b for _, b in z], axis=0))
        for k, z in pooled.items()}
    return output


def _late(seq):
    late = seq.position > 12
    owner = np.broadcast_to(seq.owner[:, None], late.shape)[late]
    return features(seq)[late], (3 - 2 * seq.action[late]), owner


def _late_gap(table, fitted):
    x, signs, owner = table
    def losses(name):
        f = fitted[name]
        b = f.slopes[:, f.index]
        idx = np.flatnonzero(b)
        return np.logaddexp(0, signs * (x[:, idx] @ b[idx]))
    gap = losses("trial_norm") - losses("arm_raw")
    return np.bincount(owner, weights=gap) / np.bincount(owner)


def refit(samples, draws):
    """Resample whole people in all four files. One shared training draw per replicate."""
    if not isinstance(draws, int) or isinstance(draws, bool) or draws < 2:
        raise ValueError("use at least two bootstrap draws")
    train = samples["L2017a"]
    mask = train.position > 0
    x = features(train)[mask]
    y = (train.action[mask] == 2).astype(float)
    ids = np.broadcast_to(train.owner[:, None], mask.shape)[mask]
    people = [np.flatnonzero(ids == u) for u in np.unique(ids)]
    test = {k: _late(samples[k]) for k in ("L2017b", "P2017a", "S2021p")}
    models = ("trial_norm", "arm_raw")
    hist = {m: np.zeros(len(RATES), dtype=int) for m in models}
    boot = {k: np.empty(draws) for k in test}
    rng = np.random.default_rng(41093)
    for b in range(draws):
        draw = rng.integers(0, len(people), len(people))
        idx = np.concatenate([people[i] for i in draw])
        lock = _fit_matrix(x[idx], y[idx], models)
        for model in models:
            hist[model][lock[model].index] += 1
        for k, table in test.items():
            gap = _late_gap(table, lock)
            who = rng.integers(0, len(gap), len(gap))
            boot[k][b] = gap[who].mean()
    boot["equal_samples"] = np.mean(list(boot.values()), axis=0)
    return {"draws": draws, "seed": 41093, "rate_counts": {k: v.tolist() for k, v in hist.items()},
            "primary_ci95": {k: np.quantile(v, [.025, .975]).tolist() for k, v in boot.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help=f"directory with four .mat files at {COMMIT}")
    parser.add_argument("--bootstrap", type=int, default=0, help="refit primary comparison, e.g. 1999 draws")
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
