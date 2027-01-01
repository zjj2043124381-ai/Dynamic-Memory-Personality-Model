"""Recheck R55 simultaneous bounds by explicitly copying whole schools.

The frozen forecasters are shared. Estimation, fractional tails and resampling
do not import the R49 weighted implementation. No individual data are saved.
"""
from statistics import fmean

import numpy as np

from dmpm import virtual_memory as m


def _tail(x):
    # Each column is one person, including physically repeated copies.
    n = x.shape[1]
    k, remainder = divmod(n, 20)
    largest = -np.partition(-x, k, axis=1)
    return (20*largest[:, :k].sum(axis=1)+remainder*largest[:, k])/n


def _metrics(x):
    gaps = x[0]-x[1:]
    levels = _tail(x)
    return np.column_stack((gaps.mean(axis=1), levels[0]-levels[1:],
                            _tail(gaps), (gaps > 1e-14).mean(axis=1)))


def resample(scores, schools, seed, draws=2000):
    """Arms by people, virtual first. One common draw for all comparisons."""
    x = np.asarray(scores, dtype=float)
    keys = np.asarray(schools)
    if (x.ndim != 2 or len(x) < 2 or keys.shape != (x.shape[1],)
            or not np.isfinite(x).all() or draws < 2):
        raise ValueError('invalid school panel')
    ids = [np.flatnonzero(keys == s) for s in np.unique(keys)]
    if len(ids) < 2:
        raise ValueError('need at least two schools')
    point = _metrics(x)
    rng = np.random.Generator(np.random.PCG64(seed))
    picks = rng.integers(len(ids), size=(draws, len(ids)))
    boot = np.stack([_metrics(x[:, np.concatenate([ids[i] for i in row])]) for row in picks])
    sd = boot.std(axis=0, ddof=1)
    active = sd > 1e-14
    z = (point-boot)/np.where(active, sd, np.inf)
    critical = max(0., float(np.quantile(z.max(axis=(1, 2)), .95, method='higher')))
    upper = np.where(active, np.minimum(1., point+critical*sd), 1.)
    return point, upper, critical


def verify(rows, model, report):
    """Check all 20 point estimates and upper bounds per panel."""
    panels = {'all': [], 'long': []}
    for school, events in rows:
        losses = [[step[0]+step[1] for step in m.run(events, model, k, trace=True)]
                  for k in m.ARMS]
        # Forecast index 0 predicts observation two. Index 8 predicts ten.
        for key, start in [('all', 0), ('long', 8)]:
            if len(events) >= start+2:
                panels[key].append((school, [fmean(x[start:]) for x in losses]))
    out = {}
    for key, seed in [('all', 55001), ('long', 55002)]:
        panel = report[key]
        schools, scores = zip(*panels[key])
        if (panel['people'], panel['schools'], panel['seed']) != (len(scores), len(set(schools)), seed):
            raise ValueError('panel membership or seed mismatch')
        point, upper, critical = resample(np.asarray(scores).T, schools, seed)
        tables = [panel['comparisons'][k]['bounds'] for k in m.ARMS[1:]]
        errors = []
        for measure, values in [('estimate', point), ('upper', upper)]:
            posted = np.asarray([[t[k][measure] for k in ('mean', 'tail', 'paired', 'incidence')]
                                 for t in tables])
            error = float(np.abs(posted-values).max())
            if not error <= 1e-11:
                raise ValueError(f'{key} simultaneous {measure} mismatch')
            errors.append(error)
        out[key] = dict(critical=critical, max_abs_error=max(errors))
    return out
