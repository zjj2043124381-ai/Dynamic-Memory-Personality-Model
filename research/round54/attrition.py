"""Post hoc R54 missing-label sensitivity on the whole entry roster.

Each pupil contributes three waves. Freeze observed ranks and policy paths,
then complete missing binary labels identically within each comparison.
These extrema are neither the primary observed-person test nor confidence
limits. No hypothetical label changes a subsequent forecast.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import fsum
from pathlib import Path
from statistics import fmean

from . import independent as replay


def trajectory(model, row):
    """Derive the virtual readout from the independently replayed corrections."""
    path = []
    active = True
    steps = replay._trajectory(model, row, Counter(), defaultdict(list),
                               defaultdict(list), {-1: set(), 1: set()}, 0)
    for t, (p, moves, y) in enumerate(steps):
        p['shadow'] = p['dynamic'] if t and active else p['base']
        path.append((p, y))
        active = (active and bool(moves['dynamic']) and y is not None and
                  (p['base']-y)**2 - (p['dynamic']-y)**2 > replay._FEE)
    return path


def gaps(path, arm, ref):
    """Enumerate all shared-label completions for one pupil, at most eight."""
    if len(path) != 3:
        raise ValueError('expected three waves')
    options = []
    for p, y in path:
        fee = replay._FEE if p[arm] != p['base'] else 0.
        options.append([(p[arm]-z)**2 - (p[ref]-z)**2 + fee
                        for z in ((0, 1) if y is None else (y,))])
    totals = [fsum(v)/3 for v in product(*options)]
    return min(totals), max(totals)


def analyze(paths):
    pairs = list(product(('dynamic', 'shadow'), ('half', 'logit')))
    tails = {k: [] for k in pairs}
    low, high = [], []
    up = down = 0
    for path in paths:
        for key in pairs:
            tails[key].append(gaps(path, *key)[0])
        lo, hi = gaps(path, 'shadow', 'base')
        low.append(lo)
        high.append(hi)
        for p, y in path:
            if y is None:
                up += p['shadow'] > p['base']
                down += p['shadow'] < p['base']
    # In the shadow/base pair, each adverse rather than favorable completion
    # adds exactly two doses to the numerator, regardless of its direction.
    step = 2*replay._STEP/(3*len(low))
    best = fmean(low)
    if abs(best+(up+down)*step-fmean(high)) > 1e-14:
        raise ValueError('dose drift')
    flip = next((k for k in range(up+down+1) if best+k*step > 1e-14), None)
    # Componentwise minima give the smallest possible paired upper-tail mean.
    # Each reference may require a different best-case label assignment.
    return dict(roster=len(low), missing_up=up, missing_down=down,
                shadow_minus_base=dict(low=best, high=fmean(high)),
                harmed=[sum(x > 1e-14 for x in v) for v in (low, high)],
                improved=[sum(x < -1e-14 for x in v) for v in (high, low)],
                first_adverse_count_losing=flip,
                paired_cvar05_min={a+'-'+b: replay._tail(v) for (a, b), v in tails.items()})


def run(star):
    raw = Path(__file__).with_name('lock.json').read_bytes()
    replay._check(sha256(raw).hexdigest(), replay._LOCK, 'lock')
    model = json.loads(raw)['models']['1']
    _, rows = replay._load(star)
    study = analyze(trajectory(model, row) for _, row in rows)
    expected = dict(roster=5871, missing_up=104, missing_down=3,
                    shadow_minus_base=dict(low=-12.164882640377902e-6, high=36.43558292482967e-6),
                    harmed=[89, 196], improved=[476, 583], first_adverse_count_losing=27,
                    paired_cvar05_min={'dynamic-half': .01889033507655887,
                                       'dynamic-logit': .022006392920369638,
                                       'shadow-half': .019285983586340028,
                                       'shadow-logit': .0219464521346133})
    replay._check(study, expected, 'fixed-path sensitivity')
    print(json.dumps(dict(status='PARTIAL', release='BLOCKED', post_hoc=True,
                          scope='all three waves, fixed ranks and paths, sensitivity only',
                          **study), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('star')
    run(parser.parse_args().star)
