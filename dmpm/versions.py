"""Old/new joint recognition after modified conversations (OSF 8dnsg).

The XLSX file is local. No voice samples or person-level data are exported.
Recognition of both versions does not identify preference or source memory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import beta, f, studentized_range, t

DIGEST = "0d456fee5b64fb6bbd4ea0bb4cc30b988cf3e0e540c4d24aafabf0881409a663"
MODS = ("GL", "GH", "SL", "SH")
TARGETS = ("O", "M")


def read_source(raw):
    import openpyxl
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("wrong data.xlsx version")
    book = openpyxl.load_workbook(BytesIO(raw), read_only=True, data_only=True)
    try:
        it = iter(book["Sheet1"].values)
        header = next(it)
        use = {"id", "dia_name", "mod", "type", "en_freq", "diff_rating"}
        use.update(f"{k}_{j}" for k in ("conf", "weighted", "corr")
                   for j in ("O", "M", "Lure1", "Lure2"))
        idx = {k:header.index(k) for k in use}
        rows = [{k:r[i] for k,i in idx.items()} for r in it]
    finally:
        book.close()
    if len({(r["id"], r["dia_name"]) for r in rows}) != len(rows):
        raise ValueError("ambiguous person-dialogue key")
    return rows


def _score(r, target):
    raw = r["conf_" + target]
    if raw is None:
        return None
    if raw not in range(1, 7):
        raise ValueError("confidence outside 1-6")
    score = max(raw - 3, 0)
    if score != r["weighted_" + target] or int(score > 0) != r["corr_" + target]:
        raise ValueError("inconsistent target coding")
    return score


def old_version(rows):
    """Equal-person, equal-cell 3x2 within-subject contrasts for the old version."""
    cells = defaultdict(list)
    for r in rows:
        if r["mod"] not in (*MODS, "Unchanging_repeated"):
            continue
        x = _score(r, "O")
        if x is not None:
            cells[r["id"], r["type"], r["en_freq"]].append(x)
    people = sorted({r["id"] for r in rows})
    kinds = ("Original", "Surface", "Gist")
    means = np.array([[[np.mean(cells[p, k, m]) if cells[p,k,m] else np.nan
                        for m in (3,5)] for k in kinds] for p in people])
    if not np.isfinite(means).all() or len(people) < 2:
        raise ValueError("missing participant cell")
    n = len(people)
    y = means.mean(axis=2)
    effects = y.mean(axis=0) - y.mean()
    errors = y - y.mean(axis=1, keepdims=True) - effects
    gram = errors.T @ errors
    if np.trace(gram) <= 0:
        raise ValueError("undefined within-subject variance")
    F = n * (effects @ effects) * (n - 1) / np.trace(gram)
    eps = np.trace(gram)**2 / (2 * np.sum(gram**2))
    df = [2 * eps, 2 * (n - 1) * eps]
    pairwise = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        d = y[:, a] - y[:, b]
        se = float(d.std(ddof=1) / np.sqrt(n))
        if se <= 0:
            raise ValueError("undefined pairwise contrast")
        q = np.sqrt(2) * abs(d.mean()) / se
        pairwise[kinds[a] + "_minus_" + kinds[b]] = {
            "estimate": float(d.mean()), "se": se,
            "tukey_p": float(studentized_range.sf(q, 3, n - 1))}
    delta = (means[:,:,1] - means[:,:,0]).mean(axis=1)
    half = t.ppf(.975, n - 1) * delta.std(ddof=1) / np.sqrt(n)
    lo, hi = delta.mean() - half, delta.mean() + half
    return dict(people=n, order=kinds, means_3_5=means.mean(axis=0).tolist(),
                type_F=float(F), df=[2, 2*n-2], p=float(f.sf(F, 2, 2*n-2)),
                gg_df=df, gg_p=float(f.sf(F, *df)), comparisons=pairwise,
                five_minus_three=float(delta.mean()), interval=[float(lo), float(hi)])


def summarize(rows):
    included = [r for r in rows if r["mod"] in MODS]
    results = {}
    for target in TARGETS:
        scores = [_score(r, target) for r in included]
        results[target] = {"valid":sum(v is not None for v in scores),
                           "hits":sum(bool(v) for v in scores)}
    for lure in ("Lure1","Lure2"):
        valid = [r for r in rows if r["conf_"+lure] is not None]
        results[lure] = {"valid":len(valid), "weight_mismatch":sum(
            max(0, 4-r["conf_"+lure]) != r["weighted_"+lure] for r in valid),
            "binary_mismatch":sum(int(r["conf_"+lure] <= 3) != r["corr_"+lure]
                                  for r in valid),
            "missing_weight":sum(r["weighted_"+lure] is None for r in valid)}
    complete = [r for r in included if all(r["conf_"+k] is not None for k in TARGETS)]
    combo = Counter((r["corr_O"], r["corr_M"]) for r in complete)
    return dict(rows=len(rows), changed=len(included), targets=results, complete=len(complete),
                both_old_new_neither=[combo[v] for v in ((1,1),(1,0),(0,1),(0,0))],
                old=old_version(rows)), complete


def partitions(rows, folds=5):
    """Test every record once, sharing neither listener nor dialogue with its fit."""
    if not isinstance(folds, int) or folds < 2:
        raise ValueError("at least two folds")
    def group(field):
        values = sorted({r[field] for r in rows})
        if len(values) < folds:
            raise ValueError("too few groups")
        index = {v:i % folds for i, v in enumerate(values)}
        return np.array([index[r[field]] for r in rows])
    people, items = group("id"), group("dia_name")
    for i in range(folds):
        for j in range(folds):
            test = (people == i) & (items == j)
            if test.any():
                train = (people != i) & (items != j)
                if not train.any():
                    raise ValueError("empty training rectangle")
                yield train, test


def _features(rows):
    """Available *after* seeing the change, before the surprise recognition test."""
    from .plasticity import Rule
    freq = np.array([r["en_freq"] for r in rows])
    diff = np.asarray([r["diff_rating"] for r in rows], float)
    if not np.isin(freq, [3,5]).all() or not np.isin(diff, np.arange(1,8)).all():
        raise ValueError("unexpected exposure or difference rating")
    mod = np.array([MODS.index(r["mod"]) for r in rows])
    task = np.eye(8)[mod * 2 + (freq == 5)]
    d = (diff - 4) / 3
    linear = np.column_stack((task, d))
    # A deliberately fallible proxy: repeated exposure sets prior strength,
    # perceived difference sets cue match. Neither is a measured synaptic state.
    w = freq / (freq + 2.0)
    curve = Rule()

    def proxy(strength, distance):
        activation = (1 - distance) / 2 * (.5 + strength/2)
        drive = np.array([curve.response(float(a)) for a in activation])
        return drive * np.where(drive > 0, 1 - strength, strength)

    change = proxy(w, d)
    return {"design": task, "rating": linear,
            "write_proxy": np.column_stack((linear, change)),
            "constant_prior": np.column_stack((linear, proxy(np.full_like(w, 2/3), d))),
            "reverse_match": np.column_stack((linear, proxy(w, -d))),
            "quadratic": np.column_stack((linear, d*d)),
            "interaction": np.column_stack((task, d[:, None] * task))}


def _forecast(x, y, xt, penalty):
    """Ridge softmax with four mutually exclusive recognition outcomes."""
    def loss_gradient(flat):
        b = flat.reshape(x.shape[1], 4)
        z = x @ b
        logp = z - logsumexp(z, axis=1, keepdims=True)
        loss = -np.sum(y * logp) / len(x)
        gradient = x.T @ (np.exp(logp) - y) / len(x)
        return loss + .5*penalty*(flat @ flat), gradient.ravel() + penalty*flat
    fit = minimize(loss_gradient, np.zeros(x.shape[1]*4), jac=True, method="L-BFGS-B",
                   options={"maxiter":400, "gtol":1e-9, "ftol":1e-13})
    if not fit.success or np.max(np.abs(fit.jac)) > 1e-5:
        raise ArithmeticError("nonconverged softmax")
    logits = xt @ fit.x.reshape(x.shape[1], 4)
    return logits - logsumexp(logits, axis=1, keepdims=True)


def predict_joint(rows, folds=5, penalty=.001, seed=1234, draws=4999):
    if not np.isfinite(penalty) or penalty <= 0 or draws < 1:
        raise ValueError("positive penalty and draws required")
    features = _features(rows)
    labels = np.asarray([2*int(r["corr_O"]) + int(r["corr_M"]) for r in rows])
    if any(r["corr_O"] not in (0,1) or r["corr_M"] not in (0,1) for r in rows):
        raise ValueError("binary labels required")
    y = np.eye(4)[labels]
    losses = {name:np.full(len(y), np.nan) for name in features}
    for train, test in partitions(rows, folds):
        for name, x in features.items():
            logp = _forecast(x[train], y[train], x[test], penalty)
            losses[name][test] = -(y[test] * logp).sum(axis=1)
    if any(not np.isfinite(z).all() for z in losses.values()):
        raise ArithmeticError("missing held-out predictions")

    def grouped(field):
        keys, inv = np.unique([r[field] for r in rows], return_inverse=True)
        return {name:np.bincount(inv, weights=v)/np.bincount(inv) for name,v in losses.items()}

    def report(values):
        delta = values["rating"] - values["write_proxy"]
        rng = np.random.default_rng(seed)
        idx = rng.integers(len(delta), size=(draws, len(delta)))
        samples = delta[idx].mean(axis=1)
        margins = {}
        for name, baseline in values.items():
            if name == "write_proxy":
                continue
            diff = baseline - values["write_proxy"]
            interval = np.quantile(diff[idx].mean(axis=1), [.025, .975])
            margins[name] = {"gain":float(diff.mean()), "conditional_interval":interval.tolist()}
        return {"n":len(delta), "comparisons":margins,
                "loss":{k:float(v.mean()) for k,v in values.items()},
                "gain":float(delta.mean()), "worse":int((delta < 0).sum()),
                "conditional_interval":np.quantile(samples,[.025,.975]).tolist()}
    return {"folds_per_axis":folds, "penalty":penalty, "seed":seed, "draws":draws,
            "person":report(grouped("id")), "dialogue":report(grouped("dia_name"))}


def source_bound(n, both, correct, anchors, per_cell, *, equal_order, drift=.03):
    """Lower bound for passing both content checks AND knowing both sources.

    Synthetic or independently calibrated counts only. The two anchor rows
    correspond to question orders. Columns: both known, old only, new only,
    neither known. All anchors condition on passing the content checks.
    Equal order requires randomization after these checks independent of
    latent source state. The transfer margin is imposed, never estimated.
    """
    if (any(type(x) is not int for x in (n, both, correct, per_cell))
            or not 0 <= correct <= both <= n or min(n, per_cell) < 1):
        raise ValueError("invalid joint counts or denominator")
    if (type(equal_order) is not bool or type(drift) not in (int, float)
            or not 0 <= drift <= 1):
        raise ValueError("specify order assignment and a probability margin")
    if (len(anchors) != 2 or any(len(row) != 4 for row in anchors)
            or any(type(x) is not int or not 0 <= x <= per_cell
                   for row in anchors for x in row)):
        raise ValueError("require two orders of four source states")

    def lower(k, total, tail):
        return 0. if k == 0 else float(beta.ppf(tail, k, total-k+1))

    def cap(k, tail):
        return 1. if k == per_cell else float(beta.isf(tail, k+1, per_cell-k))

    limits = []
    for j, counts in enumerate(zip(*anchors, strict=True)):
        by_order = [cap(k, .005/2 if j == 0 else .02/6) for k in counts]
        pooled = sum(by_order)/2 if equal_order else max(by_order)
        limits.append(min(1., pooled + drift))
    s, g = limits[0], max(limits[1:])
    d = lower(both, n, .01)
    q = lower(correct, both, .015)
    compatible = q <= max(s, g)
    bound = None
    if compatible:
        bound = 0. if q <= g else d * (q-g)/(s-g)

    # First strictly positive numerator at fixed number of content passes.
    left, right = 0, both+1
    while left < right:
        mid = (left+right)//2
        if lower(mid, both, .015) > g:
            right = mid
        else:
            left = mid+1
    first = left if left <= both and lower(left, both, .015) <= s else None
    return dict(equal_order=equal_order, drift=drift, d_lower=d, q_lower=q,
                guess_cap=g, knowledge_cap=s, compatible=compatible,
                joint_lower=bound, first_positive_count=first)


def source_demo():
    """A fixed synthetic calibration example, unrelated to the OSF workbook."""
    anchors = ((318, 105, 118, 44), (316, 105, 104, 54))
    return {"source": "synthetic counts", "cases": [
        source_bound(2400, 1476, 689, anchors, 400, equal_order=order, drift=margin)
        for order, margin in ((True, .03), (False, .03), (True, .10))
    ]}


def analyze(raw, **kwargs):
    summary, complete = summarize(read_source(raw))
    summary["prediction"] = predict_joint(complete, **kwargs)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    p.add_argument("--source-demo", action="store_true", help="synthetic counts only")
    p.add_argument("--penalty", type=float)
    p.add_argument("--folds", type=int)
    args = p.parse_args()
    if args.source_demo:
        if args.data is not None or args.penalty is not None or args.folds is not None:
            p.error("--source-demo is separate from workbook analysis")
        result = source_demo()
    else:
        if args.data is None:
            p.error("supply the local workbook path or --source-demo")
        result = analyze(args.data.read_bytes(),
                         penalty=.001 if args.penalty is None else args.penalty,
                         folds=5 if args.folds is None else args.folds)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
