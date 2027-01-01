"""Post hoc rank sensitivity. From the repository root run

    python -B -m research.round54.rerank ../star.csv

The frozen comparison holds ranks fixed. Here the identical system draws
also re-form the observed reference populations, including the baseline.
This changes the prediction problem. Percentiles here are descriptive,
not simultaneous confidence bounds, and do not enter the primary gates.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from research.round49.risk import _resamples
from . import independent

_HERE = Path(__file__).parent
_REFS = ('reset', 'persist', 'base', 'half', 'logit')
_SEED = 54001
_DRAWS = 2000


class _Wave:
    """Store a system-by-tie histogram. Original midranks retain all order and ties."""

    def __init__(self, values, system):
        self.present = np.isfinite(values)
        if not self.present.any():
            raise ValueError("empty wave")
        self.high = values[self.present] >= .5
        _, self.keys = np.unique(values[self.present], return_inverse=True)
        self.counts = np.zeros((system.max()+1, self.keys.max()+1), dtype=np.int64)
        np.add.at(self.counts, (system[self.present], self.keys), 1)

    def weighted(self, weights, row_weights):
        counts = weights @ self.counts
        total = counts.sum(axis=1)
        if np.any(total <= 0):
            raise ValueError('empty wave in system draw')
        half = (counts.cumsum(axis=1)-.5*counts)/total[:, None]
        values = np.full(row_weights.shape, np.nan)
        values[:, self.present] = half[:, self.keys]
        flip = (values[:, self.present] >= .5) != self.high
        return values, (flip*row_weights[:, self.present]).sum(axis=1)/total


def _prob(coef, *xs):
    z = np.full_like(xs[0], coef[0])
    for a, v in zip(coef[1:], xs, strict=True):
        z += a*v
    return 1/(1+np.exp(-np.clip(z, -12., 12.)))


def _paths(waves, model):
    """Per-pupil candidate-minus-control charged differences for a batch."""
    heads = np.asarray(model['heads'])
    pay = heads[:, :, 0]-heads[:, :, 1]-25e-6
    shape = waves[0].shape
    latest, prior, numerator, denominator, count, total, labels = (
        np.zeros(shape) for _ in range(7))
    gaps = np.zeros((len(_REFS), *shape))
    for t, (current, future) in enumerate(zip(waves[:-1], waves[1:], strict=True)):
        seen = np.isfinite(current)
        value = np.where(seen, current-.5, 0.)
        prior = np.where(seen, latest, prior) if t else value
        latest = np.where(seen, value, latest)
        total += value
        count += seen
        avg = total/count
        numerator = .5*numerator+value
        denominator = .5*denominator+seen
        fast, slow = _prob(model['recent'], latest), _prob(model['slow'], avg)
        b = .65*fast+.35*slow
        h = .5*(fast+slow)
        logit = _prob(model['logit'], latest, avg, numerator/denominator,
                      .5*(latest+prior), ~seen, latest**3, latest*(~seen))
        cell = np.minimum(4, (5*b).astype(int))*3+1+np.sign(
            np.where(abs(latest-avg) > .06, latest-avg, 0.)).astype(int)
        lower = 1.-np.sqrt((1.-np.maximum(b, h))**2+.008-.000025-1e-14)
        upper = np.sqrt(np.minimum(b, h)**2+.008-.000025-1e-14)

        def allowed(sign):
            p = b+.004*sign
            return (p >= 0) & (p <= 1) & (p > lower) & (p < upper) & seen

        down = np.where(allowed(-1), pay[cell, 0], -np.inf)
        up = np.where(allowed(1), pay[cell, 1], -np.inf)
        offer = np.where((up > 0) & (up >= down), 1, np.where(down > 0, -1, 0))
        if t == 0:
            active = persist = offer
        else:
            active = np.where(active == offer, active, 0)
            persist = np.where(allowed(persist), persist, 0)
        p = b+.004*active
        obs = np.isfinite(future)
        labels += obs
        reset = active if t == 0 else 0
        controls = ((b+.004*reset, reset), (b+.004*persist, persist), (b, 0), (h, 0), (logit, 0))
        for k, (q, act) in enumerate(controls):
            # Price every action, including those on an unobserved future.
            gaps[k] += obs*(p-q)*(p+q-2*(future >= .5))+25e-6*(abs(active)-abs(act))
    return np.where(labels > 0, gaps/np.maximum(labels, 1.), 0.)


def _summary(v):
    lo, hi = np.quantile(v, [.025, .975], method='linear')
    return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)),
                p025=float(lo), p975=float(hi))


def _report(rows, model, registered, draws=_DRAWS):
    groups, ranks = zip(*rows)
    system = np.asarray(groups)
    score = np.asarray(ranks, dtype=float).T
    observed = np.any(np.isfinite(score[1:]), axis=0)
    waves = [_Wave(s, system) for s in score]
    stats = np.empty((1+draws, 2*len(_REFS)+len(waves)))
    start = 0
    for weights in _resamples(system.max()+1, draws, _SEED):
        w = weights[:, system]
        recomputed, cross = zip(*(wave.weighted(weights, w) for wave in waves))
        changes = _paths(recomputed, model)
        if start == 0:
            if not np.array_equal(np.asarray(recomputed)[:, 0], score, equal_nan=True):
                raise ValueError('unweighted midrank drift')
            original = changes[:, 0].copy()
        denominator = w[:, observed].sum(axis=1)
        if np.any(denominator == 0):
            raise ValueError('no outcomes in draw')
        end = start+len(weights)
        k = len(_REFS)
        stats[start:end, :k] = np.einsum('bq,kq->bk', w, original)/denominator[:, None]
        stats[start:end, k:2*k] = np.einsum('bq,kbq->bk', w, changes)/denominator[:, None]
        stats[start:end, 2*k:] = np.transpose(cross)
        start = end
    if start != draws+1 or not np.isfinite(stats).all():
        raise ValueError('draw integrity')
    point, sample = stats[0], stats[1:]
    refs = {}
    for j, name in enumerate(_REFS):
        target = registered['versus'][name]['bounds']['mean']['estimate']
        if max(abs(point[j]-target), abs(point[k+j]-target)) > 2e-12:
            raise ValueError('unweighted forecast drift '+name)
        fixed, new = sample[:, j], sample[:, k+j]
        refs[name] = dict(original=target, fixed=_summary(fixed), reranked=_summary(new),
                          rerank_minus_fixed=_summary(new-fixed),
                          sign_changes=int(np.count_nonzero((fixed < 0) != (new < 0))))
    return dict(status='PARTIAL', release='BLOCKED', post_hoc=True,
                draws=draws, seed=_SEED, unit='charged Brier per scored person',
                method='paired whole baseline systems, percentile sensitivity only',
                comparisons=refs, threshold_flip_fractions={
                    label: _summary(sample[:, 2*k+i])
                    for i, label in enumerate(('baseline', 'grade1', 'grade2', 'grade3'))})


def run(path, create=False):
    meta, rows = independent._load(path)
    lock = json.loads((_HERE/'lock.json').read_bytes())
    ref = json.loads((_HERE/'results.json').read_bytes())
    independent._check(meta, ref['roster'], 'roster')
    measured = _report(rows, lock['models']['1'], ref)
    target = _HERE/'rerank.json'
    if create:
        with target.open('xb') as f:
            f.write(independent._json(measured)+b'\n')
    else:
        independent._check(measured, json.loads(target.read_bytes()), 'rank replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('star')
    parser.add_argument('--create', action='store_true', help='write once, never replace')
    args = parser.parse_args()
    run(args.star, args.create)
    print('R54 rank sensitivity verified. PARTIAL / BLOCKED.')
