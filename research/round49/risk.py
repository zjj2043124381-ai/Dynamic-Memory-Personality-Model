"""Paired R49 block bootstrap. Rows retain equal weight within each resample."""
import numpy as np


METRICS = ("mean", "tail", "paired", "incidence")


def _tail(order, block, weights, sizes):
    """Top 5% after repeating each block. Fractions are in twentieths of a row."""
    values, ids = order
    # A small leading slice usually suffices. Expand even to the full panel
    # if all early accounts belong to absent or under-represented blocks.
    stop = min(len(ids), max(16, len(ids)//10))
    while True:
        w = weights[:, block[ids[:stop]]]
        mass = np.cumsum(w, axis=1, dtype=np.int64) * 20
        if (mass[:, -1] >= sizes).all():
            break
        if stop == len(ids):
            raise ValueError("insufficient block mass")
        stop = min(2*stop, len(ids))
    np.minimum(mass, sizes[:, None], out=mass)
    mass[:, 1:] -= mass[:, :-1]
    return np.einsum("ij,j->i", mass, values[:stop]) / sizes


def _sorted(v):
    ids = np.argsort(-v, kind="stable")
    return v[ids], ids


def _resamples(count, draws, seed):
    yield np.ones((1, count), dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, draws, 48):
        size = min(48, draws-start)
        picks = rng.integers(count, size=(size, count))
        picks += np.arange(size)[:, None]*count
        yield np.bincount(picks.ravel(), minlength=size*count).reshape(size, count)


def assess(scores, blocks, banks, contrasts, draws=2000, seed=49001, *, shared_days=False):
    """Return candidate-minus-reference effects and simultaneous upper bounds.

    Block IDs sort numerically. Each draw reuses the same complete blocks across
    all arms and metrics. R51 opts into shared day IDs across A/B so both
    banks resample together. Banks describe point means only. Basic upper limits
    use the 95th percentile of max((estimate - replicate)/sd), with sample SD.
    Degenerate contrasts get the support ceiling 1, never a certificate of safety.
    """
    groups, sides = np.asarray(blocks), np.asarray(banks)
    if (groups.ndim != 1 or groups.dtype.kind not in "iu" or sides.shape != groups.shape
            or set(sides) != {"A", "B"} or type(draws) is not int or draws < 2
            or type(shared_days) is not bool or type(seed) is not int or seed < 0
            or not isinstance(scores, dict)
            or not isinstance(contrasts, (list, tuple)) or not contrasts):
        raise ValueError("expected two banks, integer blocks, contrasts and valid randomization")
    _, block, size = np.unique(groups, return_inverse=True, return_counts=True)
    count_a = np.bincount(block, weights=sides == "A")
    if len(size) < 2 or (not shared_days and ((count_a > 0) & (count_a < size)).any()):
        raise ValueError("need distinct IDs for blocks from different banks")
    cols = {}
    for k, v in scores.items():
        x = np.asarray(v)
        if (type(k) is not str or not k or x.shape != groups.shape or x.dtype.kind not in "fiu"
                or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any()):
            raise ValueError("expected aligned, bounded numeric Brier columns")
        cols[k] = x.astype(float, copy=False)
    pairs = {}
    for pair in contrasts:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not all(isinstance(k, str) and k in cols for k in pair) or pair[0] == pair[1]):
            raise ValueError("expected distinct candidate and reference columns")
        key = "-".join(pair)
        if key in pairs:
            raise ValueError("duplicate contrast key")
        pairs[key] = tuple(pair)
    delta = [cols[a]-cols[b] for a, b in pairs.values()]
    linear = np.asarray([[np.bincount(block, weights=v) for v in (d, d > 1e-14)] for d in delta])
    levels = {k: _sorted(cols[k]) for k in dict.fromkeys(k for pair in pairs.values() for k in pair)}
    gaps = [_sorted(d) for d in delta]
    stats = np.empty((draws+1, len(delta), 4))
    start = 0
    for weights in _resamples(len(size), draws, seed):
        total = weights @ size
        out = stats[start:start+len(weights)]
        start += len(weights)
        out[:, :, (0, 3)] = np.einsum("db,pmb->dpm", weights, linear) / total[:, None, None]
        tails = {k: _tail(order, block, weights, total) for k, order in levels.items()}
        for j, (a, b) in enumerate(pairs.values()):
            out[:, j, 1] = tails[a]-tails[b]
            out[:, j, 2] = _tail(gaps[j], block, weights, total)
    point, boot = stats[0], stats[1:]
    sd = boot.std(axis=0, ddof=1)
    active = sd > 1e-14
    z = (point-boot)/np.where(active, sd, np.inf)
    critical = max(0., float(np.quantile(z.max(axis=(1, 2)), .95, method="higher")))
    upper = np.where(active, np.minimum(1., point+critical*sd), 1.)
    report = {}
    for j, name in enumerate(pairs):
        row = {m: dict(estimate=float(point[j, k]), upper=float(upper[j, k]))
               for k, m in enumerate(METRICS)}
        row["bank_means"] = {b: float(delta[j][sides == b].mean()) for b in "AB"}
        report[name] = row
    return report
