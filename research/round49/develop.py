"""Fit a global endpoint and a selective policy on earlier entrants only."""
import json
from math import fsum, sqrt
from pathlib import Path
import sys

from dmpm.dual_envelope import project
from dmpm.guarded_exit import endpoint
from dmpm.matched_memory import frames, lookup, members, priors, stratum, warm
from .source import validate


def optimum(rows):
    """Each response or its complement is fitted against sqrt(x+w*d)."""
    terms = []
    for i, a, strong, _, y, _, weight in rows:
        if a == i:
            continue
        if (a > i) != strong:
            i, a, y = 1-i, 1-a, 1-y
        terms.append((i*i, a*a-i*i, y, weight))
    if not terms:
        return 0.
    def slope(w):
        return fsum(t*d*(1-y/sqrt(x+w*d)) for x, d, y, t in terms)
    if slope(0.) >= 0:
        return 0.
    if slope(1.) < 0:
        return 1.
    lo, hi = 0., 1.
    for _ in range(55):
        mid = (lo+hi)/2
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
    return hi


def learn(rows):
    w = optimum(rows)
    cells = [dict(mass=0., gain=0., harm=0.) for _ in range(8)]
    for i, a, strong, n, y, personal, mass in rows:
        b = endpoint(i, a, w, strong)
        u = endpoint(i, a, personal, strong)
        if u == b:
            continue
        change = (b-y)**2-(project(u, b)-y)**2
        cell = cells[stratum(u, b, n)]
        cell['mass'] += mass
        cell['gain'] += mass*max(0., change)
        cell['harm'] += mass*max(0., -change)
    for cell in cells:
        for key in ('gain', 'harm'):
            cell[key] /= 20 + cell['mass']
    return dict(constant=w, cells=cells)


def train(root):
    meta = validate(root, 'dev')
    root = Path(root)
    fit = lookup(priors(json.loads((root/'counts').read_bytes())))
    rows = []
    with (root/'blocks').open('rb') as f:
        for line in f:
            bank, group = json.loads(line)
            if bank != 'P':
                raise ValueError('sealed bank')
            for history, _ in members(group, 'own'):
                w = warm(history)
                days = sum(bool(t) for t, _ in history)
                for frame, targets in frames(history, fit):
                    for k, y in targets:
                        rows.append((*frame[k], y, w, 1/(days*len(targets))))
    if not rows or len(rows) != meta['targets']:
        raise ValueError('incomplete pilot')
    return dict(status='PARTIAL', release='BLOCKED', development=meta, policy=learn(rows))


if __name__ == '__main__':
    print(json.dumps(train(sys.argv[1]), indent=2, sort_keys=True))
