"""Compare recorded personality states with a baseline questionnaire and later days.

Inputs are local copies of the listed public releases. Report only aggregates.
Each person has unit weight, irrespective of the number of completed reports.
"""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from datetime import date, datetime
from itertools import permutations
from pathlib import Path

import numpy as np

from .states import TRAITS


# OSF wavxe (pre, experience sampling, post) and 2bcv7 (author-scored states).
FILES = {
    "pre_questionnaire.xlsx": "0ba4425b1e9b8c4022e0d835e2fa5b92d67e8a2bfe737d737a380f27fa5676a1",
    "esm_questionnaire.xlsx": "30ac07ffc2fbdab1481483b5a08cc824811e5a20d73885b8d073ad85e3673702",
    "post_questionnaire.xlsx": "3af3fd2324ea0d6eef549b0fe6218b893986b3a1087602fe7cf81ac9d81776eb",
    "esm.analysis.csv": "09623139d4fa0393b8c79e4412106b6d1ddfeada864753e55555fc8a9f4ebce2",
}
_DAYS = (0, 1, 2, 4, 5, 6)


def _read(folder, name):
    data = (Path(folder) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"expected the original release of {name}")
    return data


def _survey(folder, prefix):
    from openpyxl import load_workbook
    data = _read(folder, prefix + "_questionnaire.xlsx")
    book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].values
        header = [cell.strip() for cell in next(rows)]
        if len(set(header)) != len(header):
            raise ValueError("duplicate survey field")
        for row in rows:
            yield dict(zip(header, row))
    finally:
        book.close()


def _index(rows):
    keep = {}
    for row in rows:
        key = row["id"]
        if key is None or key in keep:
            raise ValueError("expected one record per person and form")
        keep[key] = row
    return keep


def _items(row, labels):
    # Neuroticism items here are keyed for emotional stability.
    raw = [[row[t + ".p"], row[t + ".m"]] for t in labels]
    if not all(x in range(1, 8) for pair in raw for x in pair):
        return None
    return [[p, 8 - m] for p, m in raw]


def _allow(row, post):
    return (row["consent"] == 1 and post is not None and post["data.quality.5"] == 1
            and row["data.quality.1"] == 4 and row["data.quality.2"] == 2
            and (post["data.quality.3"] == 5 or post["data.quality.4"] == 4))


def _dates(times):
    # Use a single date format across the entire file. Never infer it per row.
    if not all(isinstance(t, str) and t.strip() for t in times):
        raise ValueError("missing survey dates")
    values = [t.split()[0] for t in times]
    valid = []
    for fmt in ("%m/%d/%Y", "%d/%m/%Y"):
        try:
            valid.append([datetime.strptime(t, fmt).date() for t in values])
        except ValueError:
            pass
    if len(valid) != 1:
        raise ValueError("ambiguous or invalid survey dates")
    return valid[0]


def _daily(rows):
    start = min(t for t, _ in rows)
    days = defaultdict(list)
    for when, scores in rows:
        days[(when - start).days].append(scores)
    return {d: np.mean(values, axis=0) for d, values in days.items()}


def _cohort(pre, esm, post):
    pre, post = _index(pre), _index(post)
    baseline = {}
    for key, row in pre.items():
        if _allow(row, post.get(key)):
            answers = _items(row, "EACNO")
            if answers is not None:
                baseline[key] = answers
    records = []
    for row in esm:
        if row["id"] in baseline:
            scores = _items(row, "eacno")
            if scores is not None:
                records.append((row["id"], row["start.date"], scores))
    survey = defaultdict(list)
    for (k, _, scores), when in zip(records, _dates([r[1] for r in records])):
        survey[k].append((when, scores))
    ids = sorted(k for k, values in survey.items() if len(values) >= 5)
    start = np.asarray([baseline[k] for k in ids], dtype=float)
    averages = np.asarray([np.mean([s for _, s in survey[k]], axis=0) for k in ids])
    days = [_daily([(t, np.mean(x, axis=1)) for t, x in survey[k]]) for k in ids]
    counts = dict(pre_forms=len(pre), post_forms=len(post), eligible_baseline=len(baseline),
                  people=len(ids), reports=sum(len(survey[k]) for k in ids))
    return start, averages, days, counts


def read_kritzler(folder):
    return _cohort(*(_survey(folder, name) for name in ("pre", "esm", "post")))


def read_chung(folder):
    data = _read(folder, "esm.analysis.csv")
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        raw = [row[c] for c in ("EXT", "AGR", "CON", "NEU", "OPE")]
        if any(x.strip() in ("", "NA", "NaN") for x in raw):
            continue
        scores = np.asarray(raw, dtype=float)
        if not np.all(np.abs(scores) <= 3):
            raise ValueError("invalid published scale")
        scores[3] *= -1  # align direction with the first sample
        day = date.fromisoformat(row["ResponseTime"][:10])  # as recorded, no time-zone guess
        groups[row["ID"]].append((day, scores))
    daily = [_daily(groups[k]) for k in sorted(groups)]
    return daily, dict(people=len(groups), reports=sum(map(len, groups.values())))

def _unit(x):
    centered = x - x.mean(axis=-2, keepdims=True)
    denom = np.sqrt(np.sum(centered**2, axis=-2, keepdims=True))
    if not np.all(np.isfinite(denom) & (denom > 0)):
        raise ValueError("constant or missing measure in a sample or resample")
    return centered / denom


def _corr(left, right):
    return np.clip(_unit(left).swapaxes(-2, -1) @ _unit(right), -1, 1)


def _diagonal(matrix):
    return np.diagonal(matrix, axis1=-2, axis2=-1)


def _rivals(matrix):
    # For trait i consider both r[i,j] and r[j,i] with j != i.
    n = len(TRAITS)
    index = np.arange(n)
    others = np.stack([index[index != i] for i in index])
    return np.concatenate((matrix[..., index[:, None], others],
                           matrix[..., others, index[:, None]]), axis=-1)


def _convergence(pre, mean):
    matrix = _corr(pre.mean(axis=-1), mean.mean(axis=-1))
    same = _diagonal(matrix)
    rivals = _rivals(matrix)
    margin = same - np.max(np.abs(rivals), axis=-1)
    # Preserve both signed comparisons before applying absolute values or maxima.
    diffs = same[..., None] - np.concatenate([rivals, -rivals], axis=-1)
    items = _corr(pre.reshape(*pre.shape[:-2], 10), mean.reshape(*mean.shape[:-2], 10))
    match = (_diagonal(items[..., ::2, ::2]) + _diagonal(items[..., 1::2, 1::2])) / 2
    cross = (_diagonal(items[..., ::2, 1::2]) + _diagonal(items[..., 1::2, ::2])) / 2
    return dict(matrix=matrix, same=same, gap=margin, matched=match, crossed=cross,
                wording_gap=match-cross, contrasts=np.concatenate([same[..., None], diffs], axis=-1))


def _temporal(values):
    # values: people × six fixed dates × traits. No compression of missing days.
    a, b = values[..., :3, :], values[..., 3:, :]
    pooled = _diagonal(_corr(a.mean(axis=-2), b.mean(axis=-2)))
    # Per trait, cross every early day with every late day (3 x 3).
    grid = _corr(np.moveaxis(a, -1, -3), np.moveaxis(b, -1, -3))
    pairs = _diagonal(grid).swapaxes(-1, -2)
    single = pairs.mean(axis=-2)
    other = grid[..., ~np.eye(3, dtype=bool)].mean(axis=-1)
    # Static random intercept with independent equal-variance daily errors.
    rho = np.maximum(single, 0.0)
    reference = 3*rho/(1+2*rho)
    return dict(three=pooled, daily=single, central=pairs[..., 1, :],
                gain=pooled-single, gain_center=pooled-pairs[..., 1, :], day_pairs=pairs,
                unequal_days=other, matched_excess=single-other, static_prediction=reference,
                static_residual=pooled-reference)


def _bootstrap(fn, arrays, seed, draws):
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("at least two participant bootstrap draws are required")
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, draws, 64):
        idx = rng.integers(0, n, size=(min(64, draws-start), n))
        batches.append(fn(*(x[idx] for x in arrays)))
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def _ci(x):
    return np.quantile(x, [.025, .975], axis=0).T.tolist()


def _band(observed, samples):
    """Common two-sided radius for the largest absolute deviation within one family."""
    errors = np.abs(samples-observed).reshape(len(samples), -1)
    return float(np.quantile(errors.max(axis=1), .95))


def convergence(pre, mean, draws=4999):
    """Use the same participants for all 25 correlations and all cutoffs."""
    if pre.shape != mean.shape or pre.shape[1:] != (5, 2) or len(pre) < 20:
        raise ValueError("need two aligned people x five traits x two items arrays, n >= 20")
    point = _convergence(pre, mean)
    boot = _bootstrap(_convergence, (pre, mean), 62271, draws)
    radius = _band(point.pop("contrasts"), boot["contrasts"])
    same, gap = point["same"], point["gap"]
    tests = dict(pass_point=((same > .30) & (gap >= .10)).tolist(),
                 pass_lower=((same-radius > .30) & (gap-radius >= .10)).tolist())
    return dict(people=len(pre), seed=62271, draws=draws,
                estimate={k: v.tolist() for k, v in point.items()},
                ci95={k: _ci(boot[k]) for k in point if k != "matrix"},
                joint_radius95=radius, **tests)


def _complete(days):
    return np.asarray([[p[d] for d in _DAYS] for p in days if all(d in p for d in _DAYS)],
                      dtype=float)


def retest(days, seed, draws=4999):
    values = _complete(days)
    counts = dict(eligible=len(days), complete=len(values), relative_days=list(_DAYS))
    if len(values) < 20:
        return dict(**counts, reason="fewer than 20 complete participants")
    if values.shape[1:] != (6, 5):
        raise ValueError("need five finite day means per person and date")
    point = _temporal(values)
    boot = _bootstrap(_temporal, (values,), seed, draws)
    bands = {k: _band(point[k], boot[k]) for k in ("gain", "matched_excess", "static_residual")}
    return dict(**counts, seed=seed, draws=draws,
                estimate={k: v.tolist() for k, v in point.items()},
                ci95={k: _ci(boot[k]) for k in point if k != "day_pairs"},
                joint_radii95=bands, min_gain=float(min(point["gain"])),
                positive_lower=(point["gain"] > bands["gain"]).tolist())


# Three observed days describe each predictor. Three later days define the target.
_COMPARISONS = {
    "level_gain": ("source", "level"),
    "profile_gain": ("level", "mean"),
    "calibration_gain": ("raw", "mean"),
    "over_raw": ("raw", "ordered"),
    "over_mean": ("mean", "ordered"),
    "over_sorted": ("sorted", "ordered"),
    "over_reverse": ("reversed", "ordered"),
    "over_permutations": ("permuted", "ordered"),
}
_ORDER_CLAIM = ("over_raw", "over_mean", "over_sorted", "over_reverse")


def _components(x):
    level = x.mean(axis=-1, keepdims=True)
    return level, x-level


def _fit_component(x, y, w):
    """Batched weighted least squares pooling a slope across the trait coordinates."""
    values = np.concatenate([x, y[:, None, :]], axis=1)
    n, k, d = values.shape
    # Shift before forming raw moments so nearly constant columns stay well conditioned.
    shift = values[0]
    values = values-shift
    mu = (w @ values.reshape(n, k*d)).reshape(len(w), k, d)
    products = values @ values.swapaxes(1, 2)
    gram = (w @ products.reshape(n, k*k)).reshape(len(w), k, k)
    gram -= mu @ mu.swapaxes(1, 2)
    inverse = np.linalg.pinv(gram[:, :-1, :-1], rcond=1e-12, hermitian=True)
    beta = (inverse @ gram[:, :-1, -1:])[:, :, 0]
    mu += shift
    offset = mu[:, -1] - np.einsum("bk,bkd->bd", beta, mu[:, :-1])
    return offset, beta


def _apply_component(fit, values):
    offset, beta = fit
    return offset[:, None, :] + np.einsum("bk,nkd->bnd", beta, values)


def _apply_profile(fits, x):
    return sum(_apply_component(f, a) for f, a in zip(fits, _components(x)))


def _profile_predictions(x, y, w, future_x):
    """Fit on source people only. No target labels or target-group estimates as inputs."""
    target_n = len(future_x)
    shape = (len(w), target_n, len(TRAITS))
    pred = {"source": np.broadcast_to((w @ y)[:, None], shape),
            "raw": np.broadcast_to(future_x.mean(axis=1), shape)}
    dependent = _components(y)
    coefficients = {}
    for mode, transform in (("mean", lambda a: a.mean(1, keepdims=True)),
                            ("sorted", lambda a: np.sort(a, axis=1)),
                            ("ordered", lambda a: a)):
        train = _components(transform(x))
        fits = [_fit_component(u, v, w) for u, v in zip(train, dependent)]
        coefficients[mode] = np.stack([f[1] for f in fits], axis=1)
        inputs = transform(future_x)
        pred[mode] = _apply_profile(fits, inputs)
        if mode == "mean":
            level = _apply_component(fits[0], _components(inputs)[0])
            pred["level"] = level + (w @ dependent[1])[:, None, :]
        if mode == "ordered":
            pred["reversed"] = _apply_profile(fits, inputs[:, ::-1])
            # Keep all coordinates from a given day together in each alternative order.
            alternatives = [_apply_profile(fits, inputs[:, p]) for p in permutations(range(3))]
    return pred, alternatives, coefficients


def _swap_gain(x, y, w):
    """MSE increase for another person's raw early mean, conditional on different people."""
    different = 1 - (w*w).sum(axis=1)
    if np.any(different <= 0):
        raise ValueError("swaps require two distinct people")
    cov = w @ (x*y) - (w @ x)*(w @ y)
    return 2*cov.mean(axis=1)/different


def _profile_batch(train, test, w, v, *, details=False):
    tx, ty = test[:, :3], test[:, 3:].mean(axis=1)
    pred, others, coefs = _profile_predictions(train[:, :3], train[:, 3:].mean(axis=1), w, tx)

    def loss(a):
        return np.mean((ty[None]-a)**2, axis=2)

    errors = {key: loss(val) for key, val in pred.items()}
    errors["permuted"] = sum(loss(p) for p in others)/len(others)
    diffs = {k: errors[a]-errors[b] for k, (a, b) in _COMPARISONS.items()}
    values = {k: np.sum(v*delta, axis=1) for k, delta in diffs.items()}
    for k, a, b in zip(("swap_level", "swap_profile"), _components(tx.mean(axis=1)),
                       _components(ty)):
        values[k] = _swap_gain(a, b, v)
    if not details:
        return values

    def avg(x):
        return float(np.mean(x))

    # Only used with one row of uniform weights for each sample.
    bounded = {k: loss(np.clip(a, -3, 3)) for k, a in pred.items()}
    bounded["permuted"] = sum(loss(np.clip(a, -3, 3)) for a in others)/len(others)
    return dict(train_people=len(train), test_people=len(test),
                beta={k: a[0].tolist() for k, a in coefs.items()},
                mse={k: avg(e) for k, e in errors.items()},
                clipped_mse={k: avg(e) for k, e in bounded.items()},
                outside={k: int(np.sum(np.abs(p) > 3+1e-12)) for k, p in pred.items()},
                gain={k: float(value[0]) for k, value in values.items()},
                improved={k: int(np.sum(delta > 1e-12)) for k, delta in diffs.items()})


def profile_transfer(kritzler, chung, draws=4999):
    """Cross-sample forecasts. Each independent sample serves once as the training set."""
    k, c = _complete(kritzler)-4, _complete(chung)
    if min(len(k), len(c)) < 20:
        return dict(reason="fewer than 20 complete participants")
    if any(a.shape[1:] != (6, 5) or not np.all(np.abs(a) <= 3) for a in (k, c)):
        raise ValueError("expected the original five-domain ranges and complete days")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("at least two bootstrap draws are required")
    pairs = ((0, 1, "to_chung"), (1, 0, "to_kritzler"))
    samples = (k, c)
    weights = [np.full((1, len(a)), 1/len(a)) for a in samples]
    out = {name: _profile_batch(samples[i], samples[j], weights[i], weights[j], details=True)
           for i, j, name in pairs}
    rng = np.random.default_rng(62274)
    boot = {name: defaultdict(list) for _, _, name in pairs}
    for start in range(0, draws, 64):
        batch = min(64, draws-start)
        w = [rng.multinomial(len(a), np.full(len(a), 1/len(a)), size=batch)/len(a)
             for a in samples]
        for i, j, name in pairs:
            values = _profile_batch(samples[i], samples[j], w[i], w[j])
            for key, vec in values.items():
                boot[name][key].append(vec)
    delta = []
    for _, _, name in pairs:
        sim = {k: np.concatenate(v) for k, v in boot[name].items()}
        out[name]["ci95"] = {k: _ci(v) for k, v in sim.items()}
        delta.extend(sim[k]-out[name]["gain"][k] for k in _ORDER_CLAIM)
    radius = float(np.quantile(np.max(np.abs(delta), axis=0), .95))
    passed = all(out[name]["gain"][k] > radius for k in _ORDER_CLAIM for _, _, name in pairs)
    return dict(draws=draws, seed=62274, order_radius95=radius, order_pass=passed, **out)



def study(kritzler, chung, draws=4999):
    pre, averages, k, kc = kritzler
    c, cc = chung
    return dict(traits=TRAITS, kritzler=kc, chung=cc,
                convergence=convergence(pre, averages, draws),
                retest_kritzler=retest(k, 62272, draws), retest_chung=retest(c, 62273, draws),
                profiles=profile_transfer(k, c, draws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing the four OSF files")
    parser.add_argument("--bootstrap", type=int, default=4999)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be >= 2")
    try:
        result = study(read_kritzler(args.folder), read_chung(args.folder), args.bootstrap)
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
