"""Test the incremental predictive value of retaining a person's coefficients.

No state is shared between visits. Day two outcomes are never used to select
the transfer fraction, comparator, cost, temporal split or target population.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import t as student

from . import reversal as r

COST = 0.001
MODELS = ("linked", "Q", "window")
DRAWS = 9999
SEED = 282128


def fit_profiles(x, y):
    """Return a shared model and a half-shrunk model for every past visitor."""
    if x.ndim != 3 or x.shape[:2] != y.shape or not (y != 0).any(axis=1).all():
        raise ValueError("incomplete history")
    common = r.ridge(x, y, np.zeros(x.shape[-1]), 3.)
    own = np.stack([r.ridge(a, b, common, 10.) for a, b in zip(x, y)])
    return common, (common + own) / 2


def replay(x, y, common, profiles, warm=False):
    """Loss by recipient, trial and donor, with common prior in the last column."""
    n = len(x)
    if (x.ndim != 3 or y.shape != x.shape[:2] or profiles.shape != (n, x.shape[-1])
            or common.shape != (x.shape[-1],) or x.shape[1] != 2*r.CUT):
        raise ValueError("dimensions")
    priors = np.vstack((profiles, common))
    logits = []
    for a, b in zip(x, y):
        if warm:
            params = np.stack([r.ridge(a[:r.CUT], b[:r.CUT], prior, 5.) for prior in priors])
            logits.append(a[r.CUT:] @ params.T)
        else:
            logits.append(a[:r.CUT] @ priors.T)
    choices = y[:, r.CUT:] if warm else y[:, :r.CUT]
    return r.nll(choices[..., None], np.stack(logits)), choices != 0


def reduce_trials(loss, mask):
    if loss.shape[:2] != mask.shape or not mask.any(axis=1).all():
        raise ValueError("empty or misaligned segment")
    return np.where(mask[..., None], loss, 0.).sum(axis=1) / mask.sum(1)[:, None]


def contrasts(matrix, cost=COST):
    n = len(matrix)
    if n < 2 or matrix.shape != (n, n+1) or not np.isfinite(matrix).all():
        raise ValueError("recipient x (donors + common) matrix required")
    own = np.diag(matrix)
    other = (matrix[:, :-1].sum(axis=1) - own) / (n-1)
    return matrix[:, -1] - own - cost, other - own


def report(matrix):
    net, paired = contrasts(matrix)
    n = len(net)
    tail = max(1, n//4)
    return dict(shared=float(matrix[:, -1].mean()), own=float(np.diag(matrix).mean()),
                gross=float(net.mean()+COST), net=float(net.mean()), improved=int((net > 0).sum()),
                worst=float(net.min()), bottom_quarter=float(np.sort(net)[:tail].mean()),
                matched=float(paired.mean()))


def diagnostics(matrix):
    net, matched = contrasts(matrix)
    n = len(matrix)
    if n < 4:
        raise ValueError("need at least four visitors")
    width = float(student.ppf(1 - .05/4, n-1)) / np.sqrt(n)

    def interval(values):
        half = width * values.std(ddof=1)
        return [float(values.mean()-half), float(values.mean()+half)]

    rng = np.random.Generator(np.random.PCG64(SEED))
    rows = np.arange(n)
    true = np.diag(matrix).sum()
    hits = sum(matrix[rows, rng.permutation(n)].sum() <= true for _ in range(DRAWS))
    return dict(net_interval=interval(net), matched_interval=interval(matched),
                net_drop_two_min=float(np.sort(net)[:-2].mean()),
                matched_drop_two_min=float(np.sort(matched)[:-2].mean()),
                permutation_hits=int(hits), p=float((1+hits)/(1+DRAWS)))


def evaluate(first, second):
    if first.shape != second.shape or first.shape[1:] != (160, 3) or len(first) < 4:
        raise ValueError("paired 160-slot visits required")
    cues, history = r.design(first)
    now, states = r.design(second)
    y = second[..., 0]
    out = dict(n=len(y), cost=COST, valid=[int(np.count_nonzero(z)) for z in np.split(y, 2, axis=1)])
    for model in MODELS:
        tx = np.concatenate((cues, history[model]), axis=-1)
        ex = np.concatenate((now, states[model]), axis=-1)
        common, own = fit_profiles(tx, first[..., 0])
        masks = dict(all=np.ones_like(common), cues=np.arange(len(common)) < cues.shape[-1],
                     memory=np.arange(len(common)) >= cues.shape[-1])
        for part, keep in masks.items():
            profile = np.where(keep, own, common)
            for warm in (False, True):
                loss, valid = replay(ex, y, common, profile, warm)
                scores = reduce_trials(loss, valid)
                key = model + "_" + part + ("_warm" if warm else "_cold")
                out[key] = report(scores)
                if key == "linked_all_cold":
                    out["primary"] = diagnostics(scores)
                    for i, span in enumerate((slice(0, 40), slice(40, 80))):
                        out["half_"+str(i+1)] = report(reduce_trials(loss[:, span], valid[:, span]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    first = r.load_panel(args.archive)
    second = r.load_panel(args.archive, revisit=True)
    print(json.dumps(evaluate(first, second), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
